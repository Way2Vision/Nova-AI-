"""NOVA AI pure-Python basic & advanced mathematics engine (arithmetic, algebra, calculus, matrices, combinatorics, stats, geometry)."""

from __future__ import annotations

import ast
import json
import math
import re
import statistics
from typing import Any

from nova_core.tools.registry import ToolRegistry


def _fmt_num(val: float | int) -> str:
    if isinstance(val, int):
        return str(val)
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6g}"


def _parse_poly(expr: str) -> dict[int, float] | None:
    """Parse a polynomial in x such as '3x^3 - 5x^2 + 4x - 7' into {power: coeff}."""
    s = expr.replace(" ", "").replace("−", "-").replace("**", "^").replace("*", "")
    s = re.sub(r"^\((.*)\)$", r"\1", s)
    if not s:
        return None
    if not re.fullmatch(r"[0-9a-zA-Z+\-.\^]+", s):
        return None
    # Only allow variable x (case-insensitive)
    if re.search(r"[a-wyzA-WYZ]", s):
        return None
    s = s.replace("X", "x")
    if s[0] not in "+-":
        s = "+" + s
    terms = re.findall(r"[+-][^+-]+", s)
    if not terms or "".join(terms) != s:
        return None

    poly: dict[int, float] = {}
    for term in terms:
        sign = -1.0 if term[0] == "-" else 1.0
        body = term[1:]
        if "x" not in body:
            try:
                coeff = sign * float(body)
            except ValueError:
                return None
            poly[0] = poly.get(0, 0.0) + coeff
        else:
            parts = body.split("x")
            if len(parts) != 2:
                return None
            c_part, p_part = parts
            try:
                coeff = sign * (1.0 if c_part == "" else float(c_part))
            except ValueError:
                return None
            if p_part == "":
                power = 1
            elif p_part.startswith("^"):
                try:
                    power = int(p_part[1:])
                except ValueError:
                    return None
            else:
                return None
            poly[power] = poly.get(power, 0.0) + coeff
    return {p: c for p, c in poly.items() if abs(c) > 1e-12}


def _format_poly(poly: dict[int, float], constant_c: bool = False) -> str:
    if not poly:
        return "C" if constant_c else "0"
    parts: list[str] = []
    for power in sorted(poly.keys(), reverse=True):
        c = poly[power]
        if abs(c) < 1e-12:
            continue
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        mag_str = "" if (power > 0 and abs(mag - 1.0) < 1e-9) else _fmt_num(mag)
        if power == 0:
            term = _fmt_num(mag)
        elif power == 1:
            term = f"{mag_str}x"
        else:
            term = f"{mag_str}x^{power}"
        if not parts:
            parts.append(f"-{term}" if sign == "-" else term)
        else:
            parts.append(f" {sign} {term}")
    res = "".join(parts) if parts else "0"
    if constant_c:
        return f"{res} + C" if res != "0" else "C"
    return res


def _eval_poly(poly: dict[int, float], x: float) -> float:
    return sum(c * (x ** p) for p, c in poly.items())


def _try_calculus(text: str) -> str | None:
    low = text.strip().lower()

    # Elementary non-polynomial derivative/integral patterns
    elem_deriv = [
        (r"\bsin\s*\(\s*x\s*\)", "cos(x)"),
        (r"\bcos\s*\(\s*x\s*\)", "-sin(x)"),
        (r"\btan\s*\(\s*x\s*\)", "sec^2(x)"),
        (r"\b(?:ln|log)\s*\(\s*x\s*\)", "1 / x  (for x > 0)"),
        (r"\be\s*\^\s*x\b", "e^x"),
    ]
    if any(k in low for k in ("derivative of", "differentiate", "d/dx")):
        at_match = re.search(r"\bat\s+x\s*=\s*([+-]?\d+(?:\.\d+)?)", low)
        expr_part = re.sub(
            r"^(?:what\s+is\s+the\s+|find\s+the\s+)?(?:derivative\s+of|differentiate|d/dx)\s*",
            "",
            low,
        )
        expr_part = re.sub(r"\bat\s+x\s*=.*$", "", expr_part).strip(" ?!.:=")
        expr_part = re.sub(r"^f\s*\(\s*x\s*\)\s*=\s*", "", expr_part)
        for pat, ans in elem_deriv:
            if re.fullmatch(pat, expr_part.strip()):
                return f"**Derivative:** `d/dx ({expr_part}) = {ans}`"

        poly = _parse_poly(expr_part)
        if poly is not None:
            deriv = {p - 1: c * p for p, c in poly.items() if p >= 1}
            deriv_str = _format_poly(deriv)
            steps = [
                f"**Derivative:** `f'(x) = {deriv_str}`",
                "",
                f"- Original polynomial: `f(x) = {_format_poly(poly)}`",
                f"- Applying the power rule `d/dx(a·x^n) = a·n·x^(n-1)`: `{deriv_str}`",
            ]
            if at_match:
                xv = float(at_match.group(1))
                val = _eval_poly(deriv, xv)
                steps.append(f"- Evaluated at `x = {_fmt_num(xv)}`: `f'({_fmt_num(xv)}) = {_fmt_num(val)}`")
            return "\n".join(steps)

    # Definite or indefinite integrals
    if any(k in low for k in ("integral of", "integrate", "antiderivative of")):
        bounds_match = re.search(
            r"from\s+(?:x\s*=\s*)?([+-]?\d+(?:\.\d+)?)\s+to\s+(?:x\s*=\s*)?([+-]?\d+(?:\.\d+)?)",
            low,
        )
        expr_part = re.sub(
            r"^(?:what\s+is\s+the\s+|find\s+the\s+|evaluate\s+the\s+)?(?:definite\s+|indefinite\s+)?(?:integral\s+of|integrate|antiderivative\s+of)\s*",
            "",
            low,
        )
        expr_part = re.sub(r"from\s+.*$", "", expr_part)
        expr_part = re.sub(r"\bdx\b", "", expr_part).strip(" ?!.:=")
        if re.fullmatch(r"\bsin\s*\(\s*x\s*\)", expr_part):
            return "**Indefinite Integral:** `-cos(x) + C`"
        if re.fullmatch(r"\bcos\s*\(\s*x\s*\)", expr_part):
            return "**Indefinite Integral:** `sin(x) + C`"
        if re.fullmatch(r"\be\s*\^\s*x\b", expr_part):
            return "**Indefinite Integral:** `e^x + C`"
        if expr_part in {"1/x", "1 / x"}:
            return "**Indefinite Integral:** `ln|x| + C`"

        poly = _parse_poly(expr_part)
        if poly is not None and all(p >= 0 for p in poly):
            integ = {p + 1: c / (p + 1) for p, c in poly.items()}
            integ_str = _format_poly(integ, constant_c=True)
            if bounds_match:
                a = float(bounds_match.group(1))
                b = float(bounds_match.group(2))
                fa = _eval_poly(integ, a)
                fb = _eval_poly(integ, b)
                area = fb - fa
                return (
                    f"**Definite Integral:** `{_fmt_num(area)}`\n\n"
                    f"- Antiderivative: `F(x) = {_format_poly(integ)}`\n"
                    f"- `F({_fmt_num(b)}) - F({_fmt_num(a)}) = {_fmt_num(fb)} - ({_fmt_num(fa)}) = {_fmt_num(area)}`"
                )
            return (
                f"**Indefinite Integral:** `{integ_str}`\n\n"
                f"- Applying power rule `∫ a·x^n dx = a·x^(n+1)/(n+1)`: `{integ_str}`"
            )
    return None


def _try_solve_equations(text: str) -> str | None:
    clean = re.sub(r"^(?:please\s+)?(?:solve|find\s+x\s+(?:for|in))\s+", "", text.strip(), flags=re.I)
    clean = clean.rstrip(" ?.!").replace("−", "-")

    # 1. 2x2 system of linear equations: "2x + y = 5, x - y = 1" or separated by ';' / 'and'
    if "=" in clean and ("y" in clean.lower()) and any(sep in clean for sep in (",", ";", " and ")):
        parts = [p.strip() for p in re.split(r"[,;]|\band\b", clean, flags=re.I) if "=" in p]
        if len(parts) == 2:
            coeffs: list[tuple[float, float, float]] = []
            for eq in parts:
                lhs, rhs = eq.split("=", 1)
                c_rhs = float(rhs.strip())
                s = lhs.replace(" ", "")
                if s and s[0] not in "+-":
                    s = "+" + s
                ax = 0.0
                by = 0.0
                const = 0.0
                for term in re.findall(r"[+-][^+-]+", s):
                    sign = -1.0 if term[0] == "-" else 1.0
                    body = term[1:]
                    if body.endswith("x"):
                        v = body[:-1]
                        ax += sign * (1.0 if v == "" else float(v))
                    elif body.endswith("y"):
                        v = body[:-1]
                        by += sign * (1.0 if v == "" else float(v))
                    else:
                        const += sign * float(body)
                coeffs.append((ax, by, c_rhs - const))
            (a1, b1, c1), (a2, b2, c2) = coeffs
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-12:
                return "**System Result:** Determinant `D = 0` — equations are parallel (no solution) or dependent (infinitely many solutions)."
            x = (c1 * b2 - c2 * b1) / det
            y = (a1 * c2 - a2 * c1) / det
            return (
                f"**Solution:** `x = {_fmt_num(x)}`, `y = {_fmt_num(y)}`\n\n"
                f"Using Cramer's rule:\n"
                f"- Determinant `D = ({_fmt_num(a1)})({_fmt_num(b2)}) - ({_fmt_num(a2)})({_fmt_num(b1)}) = {_fmt_num(det)}`\n"
                f"- `x = ({_fmt_num(c1)}·{_fmt_num(b2)} - {_fmt_num(c2)}·{_fmt_num(b1)}) / {_fmt_num(det)} = {_fmt_num(x)}`\n"
                f"- `y = ({_fmt_num(a1)}·{_fmt_num(c2)} - {_fmt_num(a2)}·{_fmt_num(c1)}) / {_fmt_num(det)} = {_fmt_num(y)}`"
            )

    # 2. General single-variable linear or quadratic equation LHS = RHS
    if "=" in clean and clean.count("=") == 1 and "x" in clean.lower():
        lhs_raw, rhs_raw = clean.split("=", 1)
        # Expand simple k(x + m) forms if no nested parens
        def _expand_simple(expr_s: str) -> str:
            return re.sub(
                r"([+-]?\d*\.?\d*)\(([^()]+)\)",
                lambda m: _mul_paren(m.group(1), m.group(2)),
                expr_s.replace(" ", ""),
            )

        def _mul_paren(k_str: str, inner: str) -> str:
            k = 1.0 if k_str in {"", "+"} else (-1.0 if k_str == "-" else float(k_str))
            p = _parse_poly(inner)
            if p is None:
                return f"{k_str}({inner})"
            scaled = {pw: c * k for pw, c in p.items()}
            formatted = _format_poly(scaled).replace(" ", "")
            return formatted if formatted.startswith(("+", "-")) else f"+{formatted}"

        p_lhs = _parse_poly(_expand_simple(lhs_raw))
        p_rhs = _parse_poly(_expand_simple(rhs_raw))
        if p_lhs is not None and p_rhs is not None:
            combined: dict[int, float] = dict(p_lhs)
            for pw, c in p_rhs.items():
                combined[pw] = combined.get(pw, 0.0) - c
            combined = {pw: c for pw, c in combined.items() if abs(c) > 1e-12}
            max_deg = max(combined.keys(), default=0)

            if max_deg == 1:
                a = combined.get(1, 0.0)
                b = combined.get(0, 0.0)
                if abs(a) > 1e-12:
                    x = -b / a
                    return (
                        f"**Solution:** `x = {_fmt_num(x)}`\n\n"
                        f"1. Standard form: `{_format_poly(combined)} = 0`\n"
                        f"2. Isolate `x`: `{_fmt_num(a)}x = {_fmt_num(-b)}`\n"
                        f"3. Divide by `{_fmt_num(a)}`: `x = {_fmt_num(x)}`"
                    )

            if max_deg == 2:
                a = combined.get(2, 0.0)
                b = combined.get(1, 0.0)
                c = combined.get(0, 0.0)
                disc = b * b - 4 * a * c
                vertex_x = -b / (2 * a)
                vertex_y = a * vertex_x * vertex_x + b * vertex_x + c
                if disc > 1e-12:
                    sq = math.sqrt(disc)
                    r1 = (-b + sq) / (2 * a)
                    r2 = (-b - sq) / (2 * a)
                    return (
                        f"**Roots:** `x₁ = {_fmt_num(r1)}`, `x₂ = {_fmt_num(r2)}`\n\n"
                        f"- Standard form: `{_format_poly(combined)} = 0` (`a={_fmt_num(a)}, b={_fmt_num(b)}, c={_fmt_num(c)}`)\n"
                        f"- Discriminant `Δ = b² - 4ac = {_fmt_num(disc)} > 0` (two real roots)\n"
                        f"- Vertex: `({_fmt_num(vertex_x)}, {_fmt_num(vertex_y)})`"
                    )
                if abs(disc) <= 1e-12:
                    r = -b / (2 * a)
                    return (
                        f"**Repeated Root:** `x = {_fmt_num(r)}`\n\n"
                        f"- Standard form: `{_format_poly(combined)} = 0`\n"
                        f"- Discriminant `Δ = 0` (one double real root)"
                    )
                real_p = -b / (2 * a)
                imag_p = abs(math.sqrt(-disc) / (2 * a))
                return (
                    f"**Complex Roots:** `x = {_fmt_num(real_p)} ± {_fmt_num(imag_p)}i`\n\n"
                    f"- Standard form: `{_format_poly(combined)} = 0`\n"
                    f"- Discriminant `Δ = {_fmt_num(disc)} < 0` (complex conjugate roots)"
                )
    return None


def _try_matrices_and_vectors(text: str) -> str | None:
    low = text.lower()
    # Determinant / Inverse of [[...], [...]]
    mat_match = re.search(r"(\[\[.*\]\])", text)
    if mat_match and any(k in low for k in ("det", "determinant", "inverse", "matrix")):
        try:
            mat = json.loads(mat_match.group(1))
            if isinstance(mat, list) and len(mat) == 2 and all(isinstance(r, list) and len(r) == 2 for r in mat):
                a, b = float(mat[0][0]), float(mat[0][1])
                c, d = float(mat[1][0]), float(mat[1][1])
                det = a * d - b * c
                inv_txt = (
                    "Matrix is singular (`det = 0`), so no inverse exists."
                    if abs(det) < 1e-12
                    else f"`A⁻¹ = [[{_fmt_num(d/det)}, {_fmt_num(-b/det)}], [{_fmt_num(-c/det)}, {_fmt_num(a/det)}]]`"
                )
                return (
                    f"**2×2 Matrix Determinant:** `{_fmt_num(det)}`\n\n"
                    f"- Calculation: `({_fmt_num(a)})({_fmt_num(d)}) - ({_fmt_num(b)})({_fmt_num(c)}) = {_fmt_num(det)}`\n"
                    f"- Inverse: {inv_txt}"
                )
            if isinstance(mat, list) and len(mat) == 3 and all(isinstance(r, list) and len(r) == 3 for r in mat):
                m = [[float(x) for x in r] for r in mat]
                det = (
                    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
                )
                return f"**3×3 Matrix Determinant:** `{_fmt_num(det)}`"
        except Exception:
            pass

    # Dot / Cross product of two vectors [a,b,c] and [d,e,f]
    vecs = re.findall(r"\[([0-9+\-.,\s]+)\]", text)
    if len(vecs) == 2 and any(k in low for k in ("dot", "cross")):
        try:
            v1 = [float(x.strip()) for x in vecs[0].split(",")]
            v2 = [float(x.strip()) for x in vecs[1].split(",")]
            if "dot" in low and len(v1) == len(v2):
                dot = sum(a * b for a, b in zip(v1, v2))
                return f"**Dot Product:** `{_fmt_num(dot)}`"
            if "cross" in low and len(v1) == 3 and len(v2) == 3:
                cx = v1[1] * v2[2] - v1[2] * v2[1]
                cy = v1[2] * v2[0] - v1[0] * v2[2]
                cz = v1[0] * v2[1] - v1[1] * v2[0]
                return f"**Cross Product:** `[{_fmt_num(cx)}, {_fmt_num(cy)}, {_fmt_num(cz)}]`"
        except Exception:
            pass
    return None


def _try_number_theory_stats_geometry(text: str) -> str | None:
    low = text.lower().strip()

    # Prime check
    prime_m = re.search(r"\bis\s+(\d+)\s+(?:a\s+)?prime\b", low)
    if prime_m:
        n = int(prime_m.group(1))
        if n < 2:
            return f"**No**, `{n}` is not prime."
        for d in range(2, int(math.isqrt(n)) + 1):
            if n % d == 0:
                return f"**No**, `{n}` is composite because `{n} = {d} × {n // d}`."
        return f"**Yes**, `{n}` is a prime number."

    # Prime factorization
    pf_m = re.search(r"prime\s+factor(?:s|ization)\s+of\s+(\d+)", low)
    if pf_m:
        n = int(pf_m.group(1))
        if n < 2:
            return f"`{n}` has no prime factors."
        rem = n
        factors: list[str] = []
        d = 2
        while d * d <= rem:
            cnt = 0
            while rem % d == 0:
                rem //= d
                cnt += 1
            if cnt:
                factors.append(f"{d}^{cnt}" if cnt > 1 else str(d))
            d += 1
        if rem > 1:
            factors.append(str(rem))
        return f"**Prime Factorization of `{n}`:** `{' × '.join(factors)}`"

    # GCD / LCM
    gcd_m = re.search(r"\b(gcd|lcm)\s*\(?\s*(\d+)\s*[,\s]\s*(\d+)\s*\)?", low)
    if gcd_m:
        fn, a_s, b_s = gcd_m.group(1), gcd_m.group(2), gcd_m.group(3)
        a, b = int(a_s), int(b_s)
        g = math.gcd(a, b)
        if fn == "gcd":
            return f"**GCD({a}, {b}) = `{g}`**"
        l = abs(a * b) // g if g else 0
        return f"**LCM({a}, {b}) = `{l}`** (since `GCD = {g}`)"

    # nCr / nPr
    comb_m = re.search(r"\b(\d+)\s*([cp])\s*(\d+)\b|\b(nCr|nPr)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", text, re.I)
    if comb_m:
        if comb_m.group(1):
            n, kind, r = int(comb_m.group(1)), comb_m.group(2).upper(), int(comb_m.group(3))
        else:
            kind = comb_m.group(4)[-1].upper()
            n, r = int(comb_m.group(5)), int(comb_m.group(6))
        if 0 <= r <= n <= 500:
            val = math.comb(n, r) if kind == "C" else math.perm(n, r)
            label = "Combinations" if kind == "C" else "Permutations"
            return f"**{label} ({n}{kind}{r}):** `{val}`"

    # Factorial: "factorial of 6" or "6!"
    fact_m = re.fullmatch(r"(?:what\s+is\s+)?(?:factorial(?:\s+of)?\s+(\d+)|(\d+)\s*!)\s*\??", low)
    if fact_m:
        n = int(fact_m.group(1) or fact_m.group(2))
        if n <= 170:
            return f"**`{n}!` = `{math.factorial(n)}`**"

    # Statistics: mean, median, variance, std dev of [...]
    if any(k in low for k in ("mean", "average", "median", "variance", "standard deviation", "std dev")):
        nums_m = re.findall(r"-?\d+(?:\.\d+)?", text)
        if len(nums_m) >= 2:
            vals = [float(x) for x in nums_m]
            mean_v = statistics.mean(vals)
            med_v = statistics.median(vals)
            pvar_v = statistics.pvariance(vals)
            pstd_v = statistics.pstdev(vals)
            return (
                f"**Statistics for `{vals}`:**\n\n"
                f"- **Mean:** `{_fmt_num(mean_v)}`\n"
                f"- **Median:** `{_fmt_num(med_v)}`\n"
                f"- **Population Variance (σ²):** `{_fmt_num(pvar_v)}`\n"
                f"- **Population Std Dev (σ):** `{_fmt_num(pstd_v)}`"
            )

    # Geometry formulas
    cir_m = re.search(r"(area|circumference)\s+of\s+(?:a\s+)?circle.*?radius\s*(?:=|is|of)?\s*(\d+(?:\.\d+)?)", low)
    if cir_m:
        kind, r = cir_m.group(1), float(cir_m.group(2))
        if kind == "area":
            val = math.pi * r * r
            return f"**Area of Circle (r = `{_fmt_num(r)}`):** `πr² = {_fmt_num(r*r)}π ≈ {_fmt_num(val)}`"
        val = 2 * math.pi * r
        return f"**Circumference of Circle (r = `{_fmt_num(r)}`):** `2πr = {_fmt_num(2*r)}π ≈ {_fmt_num(val)}`"

    hyp_m = re.search(r"hypotenuse.*?\b(\d+(?:\.\d+)?)\b.*?\b(?:and|,)\s*(\d+(?:\.\d+)?)\b", low)
    if hyp_m:
        a, b = float(hyp_m.group(1)), float(hyp_m.group(2))
        c = math.hypot(a, b)
        return f"**Hypotenuse:** `√({_fmt_num(a)}² + {_fmt_num(b)}²) = √{_fmt_num(a*a + b*b)} = {_fmt_num(c)}`"

    return None


def solve_math_query(user_message: str, user_id: str, tools: ToolRegistry) -> str | None:
    """Solve arithmetic, percentages, algebra, calculus, matrices, number theory, stats & geometry."""
    text = user_message.strip()
    if not text:
        return None

    # 1. Percentages: "25% of 160", "increase 200 by 15%"
    pct_match = re.search(r"(-?\d+(?:\.\d+)?)\s*%\s*of\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if pct_match:
        pct = float(pct_match.group(1))
        base = float(pct_match.group(2))
        val = (pct / 100.0) * base
        return f"**Result:** `{_fmt_num(val)}`\n\nCalculation: `{_fmt_num(pct)}% of {_fmt_num(base)}` = `({_fmt_num(pct)} / 100) × {_fmt_num(base)}` = **{_fmt_num(val)}**."

    inc_m = re.search(r"(increase|decrease)\s+(\d+(?:\.\d+)?)\s+by\s+(\d+(?:\.\d+)?)\s*%", text, re.I)
    if inc_m:
        op, base, pct = inc_m.group(1).lower(), float(inc_m.group(2)), float(inc_m.group(3))
        delta = base * (pct / 100.0)
        res = base + delta if op == "increase" else base - delta
        return f"**Result:** `{_fmt_num(res)}` (`{_fmt_num(base)} {'+' if op == 'increase' else '-'} {_fmt_num(pct)}% = {_fmt_num(res)}`)"

    # 2. Calculus (derivatives & integrals)
    calc_ans = _try_calculus(text)
    if calc_ans is not None:
        return calc_ans

    # 3. Linear systems, linear equations & quadratic equations
    eq_ans = _try_solve_equations(text)
    if eq_ans is not None:
        return eq_ans

    # 4. Matrices & vectors
    mat_ans = _try_matrices_and_vectors(text)
    if mat_ans is not None:
        return mat_ans

    # 5. Number theory, combinatorics, factorials, stats & geometry
    extra_ans = _try_number_theory_stats_geometry(text)
    if extra_ans is not None:
        return extra_ans

    # 6. Direct scientific arithmetic expression
    cleaned = re.sub(
        r"^(?:what\s+is|calculate|compute|evaluate|solve|find|=)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    ).rstrip(" ?!.")
    cleaned = (
        cleaned.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("^", "**")
    )
    cleaned = re.sub(r"\blog10\s*\(", "log10(", cleaned, flags=re.I)
    cleaned = re.sub(r"\blog2\s*\(", "log2(", cleaned, flags=re.I)
    cleaned = re.sub(r"\bfactorial\s*\(", "factorial(", cleaned, flags=re.I)

    # Support log10, log2, factorial safely via pre-eval AST or extended math_eval
    stripped_funcs = re.sub(
        r"\b(?:sqrt|sin|cos|tan|asin|acos|atan|log10|log2|log|exp|abs|pow|round|floor|ceil|factorial|gcd|lcm|comb|perm|pi|e)\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    has_math_op = any(op in cleaned for op in "+-*/()") or bool(
        re.search(r"\b(?:sqrt|sin|cos|tan|log10|log2|log|exp|factorial|gcd|lcm|comb|perm)\b", cleaned, re.I)
    )
    is_pure_expr = bool(has_math_op and re.fullmatch(r"[0-9+\-*/().\s,]+", stripped_funcs))

    if is_pure_expr:
        # Try extended safe AST eval supporting log10/log2/factorial/comb/perm first if advanced funcs used
        if any(fn in cleaned.lower() for fn in ("log10", "log2", "factorial", "gcd", "lcm", "comb", "perm", "floor", "ceil", "asin", "acos", "atan")):
            allowed: dict[str, Any] = {
                "pi": math.pi,
                "e": math.e,
                "sqrt": math.sqrt,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "asin": math.asin,
                "acos": math.acos,
                "atan": math.atan,
                "log": math.log,
                "log10": math.log10,
                "log2": math.log2,
                "exp": math.exp,
                "abs": abs,
                "round": round,
                "pow": pow,
                "floor": math.floor,
                "ceil": math.ceil,
                "factorial": math.factorial,
                "gcd": math.gcd,
                "lcm": math.lcm,
                "comb": math.comb,
                "perm": math.perm,
            }
            try:
                node = ast.parse(cleaned, mode="eval")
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
                    if isinstance(sub, ast.Name) and sub.id in allowed:
                        continue
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in allowed:
                        continue
                    raise ValueError("Unsupported node")
                val = eval(compile(node, "<nova-adv-math>", "eval"), {"__builtins__": {}}, allowed)
                display_expr = text.rstrip(" ?!")
                return f"**{_fmt_num(val)}**\n\n`{display_expr} = {_fmt_num(val)}`"
            except Exception:
                return None

        res = tools.execute("math_eval", user_id, {"expression": cleaned})
        if res["status"] == "ok":
            val = res["result"]["result"]
            display_expr = text.rstrip(" ?!")
            return f"**{_fmt_num(val)}**\n\n`{display_expr} = {_fmt_num(val)}`"

    return None
