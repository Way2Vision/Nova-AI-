import { useState, type FormEvent } from 'react';
import { Globe, Image, Music, Search } from 'lucide-react';

interface ResearchMediaPanelProps {
  token: string;
}

export function ResearchMediaPanel({ token }: ResearchMediaPanelProps) {
  const [query, setQuery] = useState('');
  const [urlInput, setUrlInput] = useState('');
  const [researchResult, setResearchResult] = useState<Record<string, unknown> | null>(null);
  const [researchError, setResearchError] = useState<string | null>(null);
  const [searching, setSearching] = useState(false);

  const [imagePrompt, setImagePrompt] = useState('nova spectral gradient');
  const [generatedImagePath, setGeneratedImagePath] = useState<string | null>(null);

  const [freqHz, setFreqHz] = useState(440);
  const [audioDuration, setAudioDuration] = useState(1.0);
  const [generatedAudioUrl, setGeneratedAudioUrl] = useState<string | null>(null);
  const [adapterStatus, setAdapterStatus] = useState<Record<string, unknown> | null>(null);

  async function runTool(tool_name: string, args: Record<string, unknown>) {
    const res = await fetch('/api/tools/execute', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ tool_name, args }),
    });
    return res.json();
  }

  async function handleSearch(e: FormEvent) {
    e.preventDefault();
    setSearching(true);
    setResearchError(null);
    setResearchResult(null);
    try {
      const args = urlInput.trim() ? { url: urlInput.trim() } : { query: query.trim() };
      const out = await runTool('web_research', args);
      if (out.status === 'ok') {
        setResearchResult(out.result);
      } else {
        setResearchError(out.error || 'Web research failed');
      }
    } finally {
      setSearching(false);
    }
  }

  async function handleGenerateImage() {
    const out = await runTool('multimodal_media', {
      mode: 'generate_image',
      prompt: imagePrompt,
      width: 192,
      height: 128,
    });
    if (out.status === 'ok') {
      setGeneratedImagePath(out.result.path);
    }
  }

  async function handleSynthesizeAudio() {
    const out = await runTool('multimodal_media', {
      mode: 'synthesize_audio',
      freq_hz: freqHz,
      duration_sec: audioDuration,
    });
    if (out.status === 'ok') {
      const res = await fetch(
        `/api/workspace/artifact?path=${encodeURIComponent(out.result.path)}`,
        { headers: { Authorization: `Bearer ${token}` } },
      );
      if (res.ok) {
        const blob = await res.blob();
        setGeneratedAudioUrl(URL.createObjectURL(blob));
      }
    }
  }

  async function handleCheckAdapters() {
    const out = await runTool('multimodal_media', { mode: 'status' });
    if (out.status === 'ok') setAdapterStatus(out.result);
  }

  return (
    <div className="space-y-8">
      {/* Web Research */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Globe className="w-4 h-4 text-blue-600" />
          <div>
            <h1 className="text-lg font-bold">Web Research &amp; Citation Retrieval</h1>
            <p className="text-xs text-slate-500">
              SSRF-protected public HTTP/HTTPS retrieval separating retrieved sources from model weights.
            </p>
          </div>
        </div>

        <form onSubmit={handleSearch} className="grid grid-cols-1 md:grid-cols-12 gap-3 text-xs">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search query (e.g., PyTorch Grouped Query Attention)..."
            className="md:col-span-5 px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
          />
          <input
            type="url"
            value={urlInput}
            onChange={(e) => setUrlInput(e.target.value)}
            placeholder="Or direct https:// URL to extract..."
            className="md:col-span-5 px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
          />
          <button
            type="submit"
            disabled={searching}
            className="md:col-span-2 inline-flex items-center justify-center gap-1.5 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded font-semibold cursor-pointer"
          >
            <Search className="w-3.5 h-3.5" />
            {searching ? 'Fetching...' : 'Retrieve'}
          </button>
        </form>

        {researchError && (
          <div className="p-3 rounded bg-amber-50 dark:bg-amber-950 border border-amber-200 dark:border-amber-800 text-xs text-amber-900 dark:text-amber-200">
            Network/Retrieval Notice: {researchError}
          </div>
        )}

        {researchResult && (
          <pre className="p-4 rounded bg-slate-950 text-slate-100 text-xs font-mono overflow-auto max-h-64">
            {JSON.stringify(researchResult, null, 2)}
          </pre>
        )}
      </section>

      {/* Multimodal Generators & Adapters */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Image className="w-4 h-4 text-blue-600" />
            <h2 className="text-base font-semibold">Local Image Synthesis &amp; Vision Adapters</h2>
          </div>
          <div className="flex gap-2 text-xs">
            <input
              type="text"
              value={imagePrompt}
              onChange={(e) => setImagePrompt(e.target.value)}
              className="flex-1 px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
            />
            <button
              type="button"
              onClick={handleGenerateImage}
              className="px-3 py-2 bg-slate-900 dark:bg-blue-600 text-white rounded font-semibold cursor-pointer"
            >
              Generate PPM
            </button>
          </div>
          {generatedImagePath && (
            <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs font-mono">
              Saved local raster file: {generatedImagePath}
            </div>
          )}
          <button
            type="button"
            onClick={handleCheckAdapters}
            className="px-3 py-1.5 text-xs font-medium border border-slate-300 dark:border-slate-700 rounded hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
          >
            Inspect Open-Weight Multimodal Adapters
          </button>
          {adapterStatus && (
            <pre className="p-3 rounded bg-slate-950 text-slate-200 text-xs font-mono overflow-auto">
              {JSON.stringify(adapterStatus, null, 2)}
            </pre>
          )}
        </section>

        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Music className="w-4 h-4 text-blue-600" />
            <h2 className="text-base font-semibold">Local WAV Audio Synthesizer</h2>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span>Frequency (Hz)</span>
              <input
                type="number"
                min={110}
                max={2000}
                value={freqHz}
                onChange={(e) => setFreqHz(Number(e.target.value))}
                className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
              />
            </label>
            <label className="space-y-1">
              <span>Duration (sec)</span>
              <input
                type="number"
                step="0.2"
                min={0.2}
                max={5}
                value={audioDuration}
                onChange={(e) => setAudioDuration(Number(e.target.value))}
                className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
              />
            </label>
          </div>
          <button
            type="button"
            onClick={handleSynthesizeAudio}
            className="px-4 py-2 text-xs font-semibold bg-blue-600 text-white rounded cursor-pointer"
          >
            Synthesize 16kHz PCM WAV
          </button>
          {generatedAudioUrl && (
            <audio controls src={generatedAudioUrl} className="w-full mt-2" />
          )}
        </section>
      </div>
    </div>
  );
}
