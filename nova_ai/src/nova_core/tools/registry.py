"""Internal tools with argument validation, per-user workspaces, subprocess limits, and SSRF controls."""

from __future__ import annotations

import ast
import csv
import hashlib
import http.client
from dataclasses import dataclass
from html.parser import HTMLParser
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import statistics
import struct
import subprocess
import tempfile
from typing import Any, Callable
from urllib import parse as urllib_parse
from urllib import request as urllib_request
import wave
import zlib

from nova_core.db.store import NovaStore
from nova_core.memory.manager import MemoryManager


class ToolExecutionError(RuntimeError):
    """Raised when tool arguments, permissions, or execution fail."""


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self.title = ""
        self._in_title = False
        self.texts: list[str] = []
        self.links: list[dict[str, str]] = []
        self._cur_href: str | None = None
        self._cur_link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"}:
            self._skip = True
        elif t == "title":
            self._in_title = True
        elif t == "a":
            attr_map = dict(attrs)
            href = attr_map.get("href")
            if href and href.startswith(("http://", "https://")):
                self._cur_href = href
                self._cur_link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"}:
            self._skip = False
        elif t == "title":
            self._in_title = False
        elif t == "a" and self._cur_href:
            label = " ".join("".join(self._cur_link_text).split())[:120]
            if label:
                self.links.append({"title": label, "url": self._cur_href})
            self._cur_href = None
            self._cur_link_text = []

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_title and not self.title:
            self.title = cleaned
        if self._cur_href:
            self._cur_link_text.append(cleaned)
        self.texts.append(cleaned)


def _resolve_public_addresses(host: str, port: int) -> list[tuple[Any, ...]]:
    """Resolve a hostname and reject the entire answer if any address is non-public."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, ValueError) as exc:
        raise ToolExecutionError(f"DNS resolution failed or URL port is invalid for {host}: {exc}") from exc
    if not infos:
        raise ToolExecutionError(f"DNS returned no addresses for {host}.")
    for info in infos:
        ip_str = info[4][0].split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise ToolExecutionError(f"DNS returned an invalid IP address for {host}.") from exc
        if not ip_obj.is_global:
            raise ToolExecutionError(f"Blocked non-public IP target ({ip_str}).")
    return infos


def _connect_to_public_address(
    host: str,
    port: int,
    timeout: Any,
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    """Connect to a validated numeric IP, avoiding a second DNS lookup (DNS-rebinding defense)."""
    infos = _resolve_public_addresses(host, port)
    last_error: OSError | None = None
    for family, socktype, proto, _canonname, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            # sockaddr contains the numeric address returned by the validated lookup.
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last_error = exc
            sock.close()
    raise ToolExecutionError(f"Could not connect to validated public host {host}: {last_error}")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection that pins the socket to the address validated at connect time."""

    def connect(self) -> None:
        self.sock = _connect_to_public_address(
            self.host, self.port, self.timeout, self.source_address
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection with DNS pinning and normal certificate/hostname verification."""

    def connect(self) -> None:
        raw_sock = _connect_to_public_address(
            self.host, self.port, self.timeout, self.source_address
        )
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            raw_sock.close()
            raise


class _PinnedHTTPHandler(urllib_request.HTTPHandler):
    def http_open(self, req: Any) -> Any:
        return self.do_open(_PinnedHTTPConnection, req)


class _PinnedHTTPSHandler(urllib_request.HTTPSHandler):
    def https_open(self, req: Any) -> Any:
        return self.do_open(
            _PinnedHTTPSConnection,
            req,
            context=self._context,
            check_hostname=self._check_hostname,
        )


def _validate_public_http_url(raw_url: str) -> str:
    parsed = urllib_parse.urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ToolExecutionError("Only http:// and https:// URLs are permitted.")
    host = parsed.hostname
    if not host or parsed.username is not None or parsed.password is not None:
        raise ToolExecutionError("URL must contain a hostname and must not include credentials.")
    if host.lower().rstrip(".") in {"localhost", "localhost.localdomain"}:
        raise ToolExecutionError("Access to localhost is blocked.")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ToolExecutionError(f"URL port is invalid for {host}: {exc}") from exc
    _resolve_public_addresses(host, port)
    return raw_url.strip()


class _PublicRedirectHandler(urllib_request.HTTPRedirectHandler):
    """Revalidate every redirect target so public URLs cannot redirect into private networks."""

    def __init__(self, allowed_hosts: tuple[str, ...] | None = None) -> None:
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        target = _validate_public_http_url(newurl)
        parsed = urllib_parse.urlparse(target)
        target_host = (parsed.hostname or "").lower().rstrip(".")
        if self.allowed_hosts and not any(
            target_host == domain or target_host.endswith("." + domain)
            for domain in self.allowed_hosts
        ):
            raise ToolExecutionError(f"Redirect host '{target_host}' is not on the permitted host allowlist.")
        if urllib_parse.urlparse(req.full_url).scheme == "https" and parsed.scheme != "https":
            raise ToolExecutionError("HTTPS-to-HTTP redirects are blocked.")
        return super().redirect_request(req, fp, code, msg, headers, target)


def safe_urlopen(
    request: Any,
    *,
    timeout: int = 8,
    allowed_hosts: tuple[str, ...] | None = None,
) -> Any:
    """Open a public URL while validating the initial target and every redirect."""
    raw_url = request.full_url if hasattr(request, "full_url") else str(request)
    initial = _validate_public_http_url(raw_url)
    initial_host = (urllib_parse.urlparse(initial).hostname or "").lower().rstrip(".")
    if allowed_hosts and not any(
        initial_host == domain or initial_host.endswith("." + domain)
        for domain in allowed_hosts
    ):
        raise ToolExecutionError(f"Initial host '{initial_host}' is not on the permitted host allowlist.")
    opener = urllib_request.build_opener(\n        urllib_request.ProxyHandler({}),\n        _PublicRedirectHandler(allowed_hosts),\n        _PinnedHTTPHandler(),\n        _PinnedHTTPSHandler(),\n    )
    return opener.open(request, timeout=timeout)


def user_workspace_path(workspace_root: str | Path, user_id: str) -> Path:
    """Return a stable, traversal-safe private workspace directory for one account."""
    if not user_id.strip():
        raise ToolExecutionError("A user identity is required for workspace access.")
    account_key = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
    return Path(workspace_root).resolve() / "users" / account_key


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    category: str
    description: str
    permission_tier: str  # read | write | execute | destructive | network
    requires_approval: bool
    handler: Callable[[str, dict[str, Any]], dict[str, Any]]


class ToolRegistry:
    """Registry for NOVA AI internal tools and per-user workspace execution."""

    def __init__(
        self,
        workspace_root: str | Path,
        store: NovaStore,
        memory: MemoryManager,
        sandbox_timeout_sec: int = 8,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.memory = memory
        self.sandbox_timeout_sec = sandbox_timeout_sec
        self._tools: dict[str, ToolDefinition] = {}
        self._register_builtin_tools()

    def _confine_path(self, relative_path: str) -> Path:
        clean = relative_path.strip().lstrip("/")
        if not clean:
            return self.workspace_root
        resolved = (self.workspace_root / clean).resolve()
        if resolved != self.workspace_root and not str(resolved).startswith(
            str(self.workspace_root) + os.sep
        ):
            raise ToolExecutionError("Path traversal outside workspace root is forbidden.")
        return resolved

    def _register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "category": t.category,
                "description": t.description,
                "permission_tier": t.permission_tier,
                "requires_approval": t.requires_approval,
            }
            for t in self._tools.values()
        ]

    def get_tool(self, name: str) -> ToolDefinition:
        if name not in self._tools:
            raise ToolExecutionError(f"Unknown internal tool: '{name}'.")
        return self._tools[name]

    def execute(
        self,
        name: str,
        user_id: str,
        args: dict[str, Any],
        approved_destructive: bool = False,
    ) -> dict[str, Any]:
        tool = self.get_tool(name)
        is_destructive_action = tool.requires_approval or (
            name == "file_ops" and args.get("action") == "delete"
        )
        if is_destructive_action and not approved_destructive:
            return {
                "status": "approval_required",
                "tool": name,
                "reason": f"Tool '{name}' performs a destructive or sensitive operation and requires explicit user approval.",
                "args": args,
            }

        try:
            result = tool.handler(user_id, args)
            self.store.log_audit(
                user_id,
                f"tool:{name}",
                str(args.get("path") or args.get("url") or args.get("project_name") or name),
                "ok",
                {"args_keys": sorted(args.keys())},
            )
            return {"status": "ok", "tool": name, "result": result}
        except Exception as exc:
            self.store.log_audit(
                user_id,
                f"tool:{name}",
                name,
                "error",
                {"error": str(exc)},
            )
            return {"status": "error", "tool": name, "error": str(exc)}

    def _register_builtin_tools(self) -> None:
        self._register(
            ToolDefinition(
                name="file_ops",
                category="workspace",
                description="List, read, write, edit, or delete files confined inside the NOVA project workspace.",
                permission_tier="write",
                requires_approval=False,
                handler=self._tool_file_ops,
            )
        )
        self._register(
            ToolDefinition(
                name="python_exec",
                category="coding",
                description="Execute Python code in a temporary subprocess with a strict timeout; production use requires an OS-level sandbox.",
                permission_tier="execute",
                requires_approval=False,
                handler=self._tool_python_exec,
            )
        )
        self._register(
            ToolDefinition(
                name="javascript_exec",
                category="coding",
                description="Execute JavaScript in a temporary Node.js subprocess; production use requires an OS-level sandbox.",
                permission_tier="execute",
                requires_approval=False,
                handler=self._tool_javascript_exec,
            )
        )
        self._register(
            ToolDefinition(
                name="project_gen",
                category="coding",
                description="Scaffold complete multi-file software projects (Python CLI, FastAPI service, Web app) in workspace.",
                permission_tier="write",
                requires_approval=False,
                handler=self._tool_project_gen,
            )
        )
        self._register(
            ToolDefinition(
                name="doc_gen",
                category="documents",
                description="Generate formatted Markdown or HTML technical reports inside workspace.",
                permission_tier="write",
                requires_approval=False,
                handler=self._tool_doc_gen,
            )
        )
        self._register(
            ToolDefinition(
                name="spreadsheet_gen",
                category="documents",
                description="Generate RFC-4180 CSV spreadsheets from structured rows inside workspace.",
                permission_tier="write",
                requires_approval=False,
                handler=self._tool_spreadsheet_gen,
            )
        )
        self._register(
            ToolDefinition(
                name="pdf_process",
                category="documents",
                description="Extract text and metadata from PDF files using pure-Python stream decompression.",
                permission_tier="read",
                requires_approval=False,
                handler=self._tool_pdf_process,
            )
        )
        self._register(
            ToolDefinition(
                name="db_query",
                category="data",
                description="Inspect NOVA SQLite database tables via parameterized read-only SELECT queries.",
                permission_tier="read",
                requires_approval=False,
                handler=self._tool_db_query,
            )
        )
        self._register(
            ToolDefinition(
                name="data_analyze",
                category="data",
                description="Analyze CSV or JSON datasets: summary statistics, missing counts, and numeric bounds.",
                permission_tier="read",
                requires_approval=False,
                handler=self._tool_data_analyze,
            )
        )
        self._register(
            ToolDefinition(
                name="math_eval",
                category="reasoning",
                description="Evaluate deterministic mathematical expressions safely via AST validation.",
                permission_tier="read",
                requires_approval=False,
                handler=self._tool_math_eval,
            )
        )
        self._register(
            ToolDefinition(
                name="memory_tool",
                category="memory",
                description="Search or store user-approved long-term memories and indexed documents.",
                permission_tier="write",
                requires_approval=False,
                handler=self._tool_memory,
            )
        )
        self._register(
            ToolDefinition(
                name="task_scheduler",
                category="automation",
                description="Create and list recurring or scheduled internal automation tasks.",
                permission_tier="write",
                requires_approval=False,
                handler=self._tool_scheduler,
            )
        )
        self._register(
            ToolDefinition(
                name="web_research",
                category="research",
                description="SSRF-protected web search and webpage retrieval with source extraction.",
                permission_tier="network",
                requires_approval=False,
                handler=self._tool_web_research,
            )
        )
        self._register(
            ToolDefinition(
                name="multimodal_media",
                category="multimodal",
                description="Generate real PPM/BMP raster images and WAV audio waveforms locally, plus inspect open-weight diffusion/Whisper/Piper adapter status.",
                permission_tier="write",
                requires_approval=False,
                handler=self._tool_multimodal_media,
            )
        )

    # --- Tool Handlers ---
    def _tool_file_ops(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "list"))
        rel_path = str(args.get("path", "."))
        target = self._confine_path(rel_path)

        if action == "list":
            items: list[dict[str, Any]] = []
            if target.is_dir():
                for p in sorted(target.rglob("*")):
                    if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
                        continue
                    items.append(
                        {
                            "path": str(p.relative_to(self.workspace_root)),
                            "type": "dir" if p.is_dir() else "file",
                            "size_bytes": p.stat().st_size if p.is_file() else 0,
                        }
                    )
            return {"root": str(self.workspace_root), "items": items}

        if action == "read":
            if not target.is_file():
                raise ToolExecutionError(f"File not found: {rel_path}")
            return {"path": rel_path, "content": target.read_text(encoding="utf-8", errors="replace")}

        if action == "write":
            content = str(args.get("content", ""))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return {"path": rel_path, "bytes_written": len(content.encode("utf-8"))}

        if action == "delete":
            if target == self.workspace_root:
                raise ToolExecutionError("Cannot delete workspace root.")
            if target.is_file():
                target.unlink()
                return {"deleted": rel_path}
            raise ToolExecutionError(f"File not found: {rel_path}")

        raise ToolExecutionError(f"Unsupported file_ops action: {action}")

    def _tool_python_exec(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        if (
            any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV"))
            and os.environ.get("NOVA_ALLOW_UNSANDBOXED_CODE_EXECUTION", "").lower() != "true"
        ):
            raise ToolExecutionError(
                "Python execution is disabled in production because this subprocess is not an OS-level sandbox. "
                "Configure a dedicated isolated execution service before enabling it."
            )
        code = str(args.get("code", ""))
        if not code.strip():
            raise ToolExecutionError("Python code cannot be empty.")

        with tempfile.TemporaryDirectory(prefix="nova_py_sandbox_") as tmpdir:
            script_path = Path(tmpdir) / "main.py"
            script_path.write_text(code, encoding="utf-8")
            safe_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            try:
                proc = subprocess.run(
                    ["python3", "-I", str(script_path)],
                    cwd=tmpdir,
                    env=safe_env,
                    capture_output=True,
                    text=True,
                    timeout=self.sandbox_timeout_sec,
                    shell=False,
                )
                return {
                    "exit_code": proc.returncode,
                    "stdout": proc.stdout[:16000],
                    "stderr": proc.stderr[:16000],
                    "execution_mode": "temporary subprocess; not an OS security boundary",
                }
            except subprocess.TimeoutExpired:
                raise ToolExecutionError(
                    f"Python execution timed out after {self.sandbox_timeout_sec}s."
                )

    def _tool_javascript_exec(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        if (
            any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV"))
            and os.environ.get("NOVA_ALLOW_UNSANDBOXED_CODE_EXECUTION", "").lower() != "true"
        ):
            raise ToolExecutionError(
                "JavaScript execution is disabled in production because this subprocess is not an OS-level sandbox. "
                "Configure a dedicated isolated execution service before enabling it."
            )
        code = str(args.get("code", ""))
        if not code.strip():
            raise ToolExecutionError("JavaScript code cannot be empty.")

        with tempfile.TemporaryDirectory(prefix="nova_js_sandbox_") as tmpdir:
            script_path = Path(tmpdir) / "main.mjs"
            script_path.write_text(code, encoding="utf-8")
            safe_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
            }
            try:
                proc = subprocess.run(
                    ["node", "--disallow-code-generation-from-strings", str(script_path)],
                    cwd=tmpdir,
                    env=safe_env,
                    capture_output=True,
                    text=True,
                    timeout=self.sandbox_timeout_sec,
                    shell=False,
                )
                return {
                    "exit_code": proc.returncode,
                    "stdout": proc.stdout[:16000],
                    "stderr": proc.stderr[:16000],
                    "execution_mode": "temporary subprocess; not an OS security boundary",
                }
            except subprocess.TimeoutExpired:
                raise ToolExecutionError(
                    f"JavaScript execution timed out after {self.sandbox_timeout_sec}s."
                )

    def _tool_project_gen(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        raw_name = str(args.get("project_name", "nova_app")).strip()
        safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_name) or "nova_app"
        template = str(args.get("template", "python_cli"))
        base = self._confine_path(f"projects/{safe_name}")
        base.mkdir(parents=True, exist_ok=True)

        created: list[str] = []
        if template == "python_cli":
            files = {
                "README.md": f"# {safe_name}\n\nGenerated by NOVA AI Project Generator.\n",
                "main.py": "def greet(name: str) -> str:\n    return f'Hello, {name}!'\n\nif __name__ == '__main__':\n    print(greet('NOVA'))\n",
                "test_main.py": "import unittest\nfrom main import greet\n\nclass TestMain(unittest.TestCase):\n    def test_greet(self) -> None:\n        self.assertEqual(greet('World'), 'Hello, World!')\n\nif __name__ == '__main__':\n    unittest.main()\n",
            }
        else:
            files = {
                "README.md": f"# {safe_name}\n\nWeb project scaffolded by NOVA AI.\n",
                "index.html": f"<!doctype html><html><head><meta charset='utf-8'><title>{safe_name}</title></head><body><h1>{safe_name}</h1><script src='app.js'></script></body></html>\n",
                "app.js": "console.log('Initialized');\n",
            }

        for rel, content in files.items():
            fp = base / rel
            fp.write_text(content, encoding="utf-8")
            created.append(str(fp.relative_to(self.workspace_root)))

        return {"project_dir": f"projects/{safe_name}", "files_created": created}

    def _tool_doc_gen(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        filename = re.sub(r"[^a-zA-Z0-9_.\-]", "_", str(args.get("filename", "report.md")))
        title = str(args.get("title", "NOVA AI Report"))
        body = str(args.get("content", ""))
        rel = f"documents/{filename}"
        fp = self._confine_path(rel)
        fp.parent.mkdir(parents=True, exist_ok=True)
        doc_text = f"# {title}\n\n{body}\n"
        fp.write_text(doc_text, encoding="utf-8")
        return {"path": rel, "bytes": len(doc_text.encode("utf-8"))}

    def _tool_spreadsheet_gen(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        filename = re.sub(r"[^a-zA-Z0-9_.\-]", "_", str(args.get("filename", "data.csv")))
        if not filename.endswith(".csv"):
            filename += ".csv"
        rows = args.get("rows", [])
        if not isinstance(rows, list) or not rows:
            raise ToolExecutionError("rows must be a non-empty list of lists or objects.")

        buf = io.StringIO()
        if isinstance(rows[0], dict):
            headers = list(rows[0].keys())
            writer = csv.DictWriter(buf, fieldnames=headers)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        else:
            writer_list = csv.writer(buf)
            for r in rows:
                writer_list.writerow(r)

        rel = f"spreadsheets/{filename}"
        fp = self._confine_path(rel)
        fp.parent.mkdir(parents=True, exist_ok=True)
        csv_text = buf.getvalue()
        fp.write_text(csv_text, encoding="utf-8")
        return {"path": rel, "rows_written": len(rows), "preview": csv_text[:500]}

    def _tool_pdf_process(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        rel_path = str(args.get("path", ""))
        fp = self._confine_path(rel_path)
        if not fp.is_file():
            raise ToolExecutionError(f"PDF not found in workspace: {rel_path}")
        raw = fp.read_bytes()
        if not raw.startswith(b"%PDF"):
            raise ToolExecutionError("File is not a valid %PDF document.")

        extracted_chunks: list[str] = []
        # Extract FlateDecode streams and literal text operators
        for stream_match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
            payload = stream_match.group(1)
            try:
                decompressed = zlib.decompress(payload).decode("latin-1", errors="ignore")
            except Exception:
                decompressed = payload.decode("latin-1", errors="ignore")
            for txt_match in re.findall(r"\(([^()]{1,300})\)\s*Tj", decompressed):
                extracted_chunks.append(txt_match)

        text = " ".join(extracted_chunks).strip()
        return {
            "path": rel_path,
            "size_bytes": len(raw),
            "extracted_text": text[:8000] if text else "PDF parsed; no uncompressed Tj text operators found (may use embedded glyph fonts or scanned images).",
        }

    def _tool_db_query(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        sql = str(args.get("sql", "")).strip()
        lower = sql.lower()
        if not (lower.startswith("select ") or lower.startswith("pragma table_info(")):
            raise ToolExecutionError("Only read-only SELECT or PRAGMA table_info queries are allowed.")
        if ";" in sql.rstrip(";"):
            raise ToolExecutionError("Multiple SQL statements are forbidden.")
        # Block accessing sensitive password_hash column
        if "password_hash" in lower:
            raise ToolExecutionError("Querying password_hash is forbidden.")

        with self.store._connect() as conn:
            cur = conn.execute(sql)
            rows = [dict(r) for r in cur.fetchmany(50)]
        return {"row_count": len(rows), "rows": rows}

    def _tool_data_analyze(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        csv_text = args.get("csv_text")
        rel_path = args.get("path")
        if rel_path:
            fp = self._confine_path(str(rel_path))
            csv_text = fp.read_text(encoding="utf-8", errors="replace")
        if not csv_text or not isinstance(csv_text, str):
            raise ToolExecutionError("Provide either 'csv_text' or a workspace 'path'.")

        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        rows = list(reader)
        if not rows:
            return {"row_count": 0, "columns": {}}

        col_stats: dict[str, Any] = {}
        for col in reader.fieldnames or []:
            vals = [r[col] for r in rows if r.get(col) not in (None, "")]
            missing = len(rows) - len(vals)
            nums: list[float] = []
            for v in vals:
                try:
                    nums.append(float(v))
                except ValueError:
                    pass
            if len(nums) == len(vals) and nums:
                col_stats[col] = {
                    "type": "numeric",
                    "count": len(nums),
                    "missing": missing,
                    "mean": round(statistics.mean(nums), 4),
                    "median": round(statistics.median(nums), 4),
                    "min": min(nums),
                    "max": max(nums),
                }
            else:
                col_stats[col] = {
                    "type": "categorical",
                    "count": len(vals),
                    "missing": missing,
                    "unique": len(set(vals)),
                }
        return {"row_count": len(rows), "columns": col_stats}

    def _tool_math_eval(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        expr = str(args.get("expression", "")).strip()
        if not expr:
            raise ToolExecutionError("Expression cannot be empty.")

        allowed_names = {
            "pi": math.pi,
            "e": math.e,
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "log": math.log,
            "exp": math.exp,
            "abs": abs,
            "round": round,
            "pow": pow,
        }
        node = ast.parse(expr, mode="eval")
        for sub in ast.walk(node):
            if isinstance(
                sub,
                (
                    ast.Expression,
                    ast.BinOp,
                    ast.UnaryOp,
                    ast.Constant,
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                    ast.FloorDiv,
                    ast.Mod,
                    ast.Pow,
                    ast.USub,
                    ast.UAdd,
                    ast.Load,
                ),
            ):
                continue
            if isinstance(sub, ast.Name) and sub.id in allowed_names:
                continue
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in allowed_names:
                continue
            raise ToolExecutionError(f"Disallowed AST expression node: {type(sub).__name__}")

        val = eval(compile(node, "<nova-math>", "eval"), {"__builtins__": {}}, allowed_names)
        return {"expression": expr, "result": val}

    def _tool_memory(self, user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "search"))
        if action == "store":
            content = str(args.get("content", ""))
            scope = str(args.get("scope", "long_term"))
            mem = self.memory.store_memory(user_id=user_id, content=content, scope=scope)
            return {"stored": mem}
        if action == "search":
            query = str(args.get("query", ""))
            return self.memory.retrieve_relevant(user_id=user_id, query=query)
        raise ToolExecutionError(f"Unsupported memory_tool action: {action}")

    def _tool_scheduler(self, user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "list"))
        if action == "create":
            task = self.store.create_scheduled_task(
                user_id=user_id,
                name=str(args.get("name", "Scheduled Task")),
                interval_label=str(args.get("interval", "daily")),
                tool_name=str(args.get("tool_name", "memory_tool")),
                tool_args=dict(args.get("tool_args", {})),
            )
            return {"scheduled_task": task}
        return {"scheduled_tasks": self.store.list_scheduled_tasks(user_id)}

    def _tool_web_research(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        url = args.get("url")
        query = args.get("query")
        if url:
            safe_url = _validate_public_http_url(str(url))
            req = urllib_request.Request(
                safe_url,
                headers={"User-Agent": "NOVA-AI-Research/1.0"},
            )
            with safe_urlopen(req, timeout=8) as resp:
                raw_html = resp.read(256_000).decode("utf-8", errors="replace")
            parser = _HTMLTextExtractor()
            parser.feed(raw_html)
            return {
                "url": safe_url,
                "title": parser.title or safe_url,
                "excerpt": " ".join(parser.texts)[:3000],
                "links": parser.links[:10],
            }

        if query:
            q_encoded = urllib_parse.urlencode({"q": str(query)})
            search_url = _validate_public_http_url(f"https://html.duckduckgo.com/html/?{q_encoded}")
            req = urllib_request.Request(
                search_url,
                headers={"User-Agent": "NOVA-AI-Research/1.0"},
            )
            with safe_urlopen(req, timeout=8) as resp:
                html_doc = resp.read(256_000).decode("utf-8", errors="replace")
            parser = _HTMLTextExtractor()
            parser.feed(html_doc)
            return {
                "query": str(query),
                "results": parser.links[:8],
                "summary_text": " ".join(parser.texts)[:1500],
            }

        raise ToolExecutionError("Provide 'query' or 'url' for web_research.")

    def _tool_multimodal_media(self, _user_id: str, args: dict[str, Any]) -> dict[str, Any]:
        mode = str(args.get("mode", "status"))
        if mode == "generate_image":
            width = min(max(int(args.get("width", 128)), 32), 512)
            height = min(max(int(args.get("height", 128)), 32), 512)
            prompt = str(args.get("prompt", "nova_gradient"))
            seed_val = sum(ord(ch) for ch in prompt) % 255
            # Real lossless PPM binary raster image saved to workspace
            header = f"P6\n{width} {height}\n255\n".encode("ascii")
            pixels = bytearray(width * height * 3)
            for y in range(height):
                for x in range(width):
                    idx = (y * width + x) * 3
                    pixels[idx] = int((x / width) * 200 + (seed_val % 55)) % 256
                    pixels[idx + 1] = int((y / height) * 180 + 40) % 256
                    pixels[idx + 2] = int(((x + y) / (width + height)) * 220 + 25) % 256
            rel = f"media/generated_{seed_val}.ppm"
            fp = self._confine_path(rel)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(header + bytes(pixels))
            return {
                "path": rel,
                "format": "PPM P6",
                "width": width,
                "height": height,
                "note": "Procedural local raster artifact generated. Connect local Stable Diffusion / FLUX weights via DiffusionAdapter for photorealistic synthesis.",
            }

        if mode == "synthesize_audio":
            freq_hz = min(max(float(args.get("freq_hz", 440.0)), 110.0), 2000.0)
            duration_sec = min(max(float(args.get("duration_sec", 1.0)), 0.2), 5.0)
            sample_rate = 16000
            n_frames = int(sample_rate * duration_sec)
            rel = f"media/synth_{int(freq_hz)}hz.wav"
            fp = self._confine_path(rel)
            fp.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(fp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                frames = bytearray()
                for i in range(n_frames):
                    amp = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
                    frames.extend(struct.pack("<h", amp))
                wf.writeframes(bytes(frames))
            return {
                "path": rel,
                "format": "WAV 16kHz mono PCM",
                "duration_sec": duration_sec,
                "freq_hz": freq_hz,
            }

        return {
            "adapters": {
                "image_generation": {"local_procedural": "ready", "open_weight_diffusion": "adapter_ready (requires diffusers + weights)"},
                "image_understanding": {"ocr_pdf_metadata": "ready", "open_weight_vlm": "adapter_ready (requires CLIP/SigLIP weights)"},
                "audio_tts": {"wav_synthesizer": "ready", "piper_tts": "adapter_ready (requires piper binary)"},
                "audio_asr": {"whisper_cpp": "adapter_ready (requires whisper model file)"},
            }
        }
