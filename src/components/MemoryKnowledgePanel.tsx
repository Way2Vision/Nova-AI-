import { useCallback, useEffect, useState, type ChangeEvent, type FormEvent } from 'react';
import { Brain, FileText, Globe, Plus, RefreshCw, Search, Trash2, Upload } from 'lucide-react';
import type { KnowledgeDoc, MemoryRecord } from '../types/nova';

interface MemoryKnowledgePanelProps {
  token: string;
}

export function MemoryKnowledgePanel({ token }: MemoryKnowledgePanelProps) {
  const [memories, setMemories] = useState<MemoryRecord[]>([]);
  const [docs, setDocs] = useState<KnowledgeDoc[]>([]);
  const [newMemory, setNewMemory] = useState('');
  const [scope, setScope] = useState<'long_term' | 'project'>('long_term');
  const [docName, setDocName] = useState('nova_notes.md');
  const [docContent, setDocContent] = useState('');
  const [webUrl, setWebUrl] = useState('');
  const [webDocName, setWebDocName] = useState('');
  const [refreshHours, setRefreshHours] = useState(24);
  const [ingestingUrl, setIngestingUrl] = useState(false);
  const [refreshingWeb, setRefreshingWeb] = useState(false);
  const [webStatus, setWebStatus] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState<{
    memories: MemoryRecord[];
    knowledge: {
      document_name: string;
      content: string;
      score: number;
      url?: string;
      reliability?: string;
      fetched_at?: string;
    }[];
  } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    const [mRes, kRes] = await Promise.all([
      fetch('/api/memory', { headers: { Authorization: `Bearer ${token}` } }),
      fetch('/api/knowledge', { headers: { Authorization: `Bearer ${token}` } }),
    ]);
    if (mRes.ok) setMemories((await mRes.json()).memories || []);
    if (kRes.ok) setDocs((await kRes.json()).documents || []);
  }, [token]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  async function handleAddMemory(e: FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    if (!newMemory.trim()) return;
    const res = await fetch('/api/memory', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ content: newMemory.trim(), scope }),
    });
    const data = await res.json();
    if (!res.ok) {
      setErrorMsg(data.error || 'Failed to add memory');
      return;
    }
    setNewMemory('');
    loadAll();
  }

  async function handleDeleteMemory(id: string) {
    await fetch(`/api/memory/${id}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${token}` },
    });
    loadAll();
  }

  async function handleIndexDocument(e: FormEvent) {
    e.preventDefault();
    if (!docName.trim() || !docContent.trim()) return;
    await fetch('/api/knowledge', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ document_name: docName.trim(), content: docContent }),
    });
    setDocContent('');
    loadAll();
  }

  async function handleIngestUrl(e: FormEvent) {
    e.preventDefault();
    if (!webUrl.trim()) return;
    setErrorMsg(null);
    setWebStatus(null);
    setIngestingUrl(true);
    try {
      const res = await fetch('/api/knowledge/ingest-url', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          url: webUrl.trim(),
          document_name: webDocName.trim() || undefined,
          refresh_interval_hours: refreshHours,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setErrorMsg(data.error || 'Failed to ingest URL');
      } else {
        setWebStatus(
          data.status === 'unchanged_refreshed'
            ? `Source unchanged (hash verified): ${data.source?.document_name || webUrl}`
            : `Indexed ${data.chunks_indexed ?? 0} chunks from ${data.source?.domain || webUrl} (${data.source?.reliability || 'user_approved'})`,
        );
        setWebUrl('');
        setWebDocName('');
        await loadAll();
      }
    } finally {
      setIngestingUrl(false);
    }
  }

  async function handleRefreshDueSources() {
    setErrorMsg(null);
    setWebStatus(null);
    setRefreshingWeb(true);
    try {
      const res = await fetch('/api/knowledge/refresh', {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
      });
      const data = await res.json();
      if (!res.ok) {
        setErrorMsg(data.error || 'Refresh failed');
      } else {
        setWebStatus(
          `Checked ${data.checked ?? 0} source(s): ${data.refreshed?.length ?? 0} refreshed, ${data.errors?.length ?? 0} error(s).`,
        );
        await loadAll();
      }
    } finally {
      setRefreshingWeb(false);
    }
  }

  async function handleFileUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setDocName(file.name);
    setDocContent(await file.text());
    e.target.value = '';
  }

  async function handleDeleteDoc(name: string) {
    await fetch(`/api/knowledge/${encodeURIComponent(name)}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${token}` },
    });
    loadAll();
  }

  async function handleSearch(e: FormEvent) {
    e.preventDefault();
    if (!searchQuery.trim()) return;
    const res = await fetch('/api/memory/search', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ query: searchQuery }),
    });
    if (res.ok) {
      setSearchResults(await res.json());
    }
  }

  return (
    <div className="space-y-8">
      {/* Knowledge Search Bar */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Search className="w-4 h-4 text-blue-600" />
          <h1 className="text-lg font-bold">Memory &amp; Knowledge Search</h1>
        </div>
        <form onSubmit={handleSearch} className="flex gap-3">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search approved memories and indexed documents using NOVA's local term-matching retrieval..."
            className="flex-1 px-3 py-2 text-sm rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
          />
          <button
            type="submit"
            className="px-4 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md cursor-pointer"
          >
            Search
          </button>
        </form>

        {searchResults && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs pt-2">
            <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-2">
              <div className="font-semibold">Matched Memories ({searchResults.memories.length})</div>
              {searchResults.memories.map((m) => (
                <div key={m.id} className="p-2 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
                  <div className="font-mono text-slate-500">score {m.score} · {m.scope}</div>
                  <div className="mt-0.5">{m.content}</div>
                </div>
              ))}
            </div>
            <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-2">
              <div className="font-semibold">Matched Knowledge Chunks ({searchResults.knowledge.length})</div>
              {searchResults.knowledge.map((k, idx) => (
                <div key={idx} className="p-2 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
                  <div className="font-mono text-slate-500">
                    score {k.score} · {k.document_name}
                    {k.reliability ? ` · ${k.reliability}` : ''}
                  </div>
                  <div className="mt-0.5">{k.content}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Trusted Live Web Knowledge Acquisition */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Globe className="w-4 h-4 text-blue-600" />
            <div>
              <h2 className="text-base font-semibold">Live Web Knowledge Acquisition (SSRF &amp; Injection Protected)</h2>
              <p className="text-xs text-slate-500">
                Fetch trusted web documentation or articles, parse publication dates, scrub prompt injections, and index for cited RAG without full retraining.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleRefreshDueSources}
            disabled={refreshingWeb}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold border border-slate-300 dark:border-slate-700 rounded hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer disabled:opacity-60"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshingWeb ? 'animate-spin' : ''}`} />
            {refreshingWeb ? 'Refreshing...' : 'Refresh Due Sources'}
          </button>
        </div>

        <form onSubmit={handleIngestUrl} className="grid grid-cols-1 md:grid-cols-12 gap-2 text-xs">
          <input
            type="url"
            value={webUrl}
            onChange={(e) => setWebUrl(e.target.value)}
            placeholder="https://en.wikipedia.org/wiki/Artificial_intelligence"
            className="md:col-span-6 px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
            required
          />
          <input
            type="text"
            value={webDocName}
            onChange={(e) => setWebDocName(e.target.value)}
            placeholder="Optional document label"
            className="md:col-span-3 px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
          />
          <input
            type="number"
            min={1}
            max={720}
            value={refreshHours}
            onChange={(e) => setRefreshHours(Number(e.target.value))}
            title="Refresh interval (hours)"
            className="md:col-span-1 px-2 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono text-center"
          />
          <button
            type="submit"
            disabled={ingestingUrl}
            className="md:col-span-2 px-3 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded font-semibold cursor-pointer disabled:opacity-60"
          >
            {ingestingUrl ? 'Fetching...' : 'Ingest URL'}
          </button>
        </form>
        {webStatus && (
          <div className="p-2.5 rounded bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-xs text-emerald-700 dark:text-emerald-300">
            {webStatus}
          </div>
        )}
        {errorMsg && (
          <div className="p-2.5 rounded bg-rose-50 dark:bg-rose-950 border border-rose-200 dark:border-rose-800 text-xs text-rose-700 dark:text-rose-300">
            {errorMsg}
          </div>
        )}
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Long-term User Memory */}
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Brain className="w-4 h-4 text-blue-600" />
            <h2 className="text-base font-semibold">User-Approved Long-Term Memory</h2>
          </div>

          <form onSubmit={handleAddMemory} className="space-y-2 text-xs">
            <div className="flex gap-2">
              <select
                value={scope}
                onChange={(e) => setScope(e.target.value as 'long_term' | 'project')}
                className="px-2.5 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              >
                <option value="long_term">Long-Term</option>
                <option value="project">Project</option>
              </select>
              <input
                type="text"
                value={newMemory}
                onChange={(e) => setNewMemory(e.target.value)}
                placeholder="e.g. Prefer TypeScript strict mode and Python 3.11"
                className="flex-1 px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1 px-3 py-2 bg-slate-900 dark:bg-blue-600 text-white rounded font-semibold cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                Save
              </button>
            </div>
          </form>

          <div className="divide-y divide-slate-100 dark:divide-slate-800 max-h-80 overflow-y-auto text-xs">
            {memories.length === 0 ? (
              <div className="py-6 text-center text-slate-500">No stored memories yet.</div>
            ) : (
              memories.map((m) => (
                <div key={m.id} className="py-2.5 flex items-start justify-between gap-3">
                  <div>
                    <div className="font-mono text-[11px] text-slate-500">{m.scope}</div>
                    <div className="mt-0.5">{m.content}</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleDeleteMemory(m.id)}
                    aria-label="Delete memory"
                    className="text-rose-500 hover:text-rose-700 cursor-pointer shrink-0"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        </section>

        {/* Knowledge Base Documents */}
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FileText className="w-4 h-4 text-blue-600" />
              <h2 className="text-base font-semibold">Knowledge Base Documents</h2>
            </div>
            <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 cursor-pointer">
              <Upload className="w-3.5 h-3.5" />
              Upload Text/MD
              <input type="file" accept=".txt,.md,.py,.ts,.json,.csv" onChange={handleFileUpload} className="hidden" />
            </label>
          </div>

          <form onSubmit={handleIndexDocument} className="space-y-2 text-xs">
            <input
              type="text"
              value={docName}
              onChange={(e) => setDocName(e.target.value)}
              placeholder="document_name.md"
              className="w-full px-3 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
            />
            <textarea
              rows={4}
              value={docContent}
              onChange={(e) => setDocContent(e.target.value)}
              placeholder="Paste documentation or notes to chunk and index for local chat retrieval..."
              className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
            <button
              type="submit"
              className="px-3 py-2 bg-blue-600 text-white rounded font-semibold cursor-pointer"
            >
              Chunk &amp; Index Document
            </button>
          </form>

          <div className="divide-y divide-slate-100 dark:divide-slate-800 max-h-60 overflow-y-auto text-xs">
            {docs.length === 0 ? (
              <div className="py-4 text-center text-slate-500">No documents indexed yet.</div>
            ) : (
              docs.map((d) => (
                <div key={d.document_name} className="py-2.5 flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="font-mono font-semibold flex flex-wrap items-center gap-2">
                      <span className="truncate">{d.document_name} · {d.chunk_count} chunks</span>
                      {d.reliability && (
                        <span className="px-1.5 py-0.5 text-[10px] rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                          {d.reliability}
                        </span>
                      )}
                    </div>
                    {(d.url || d.published_at || d.fetched_at) && (
                      <div className="text-[11px] text-slate-500 font-mono mt-0.5 truncate">
                        {d.domain || 'local'}
                        {d.published_at ? ` · pub ${d.published_at.slice(0, 10)}` : ''}
                        {d.fetched_at ? ` · fetched ${d.fetched_at.slice(0, 19)}` : ''}
                      </div>
                    )}
                    <div className="text-slate-500 mt-0.5 line-clamp-2">{d.preview}</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleDeleteDoc(d.document_name)}
                    aria-label="Delete document"
                    className="text-rose-500 hover:text-rose-700 cursor-pointer shrink-0"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

