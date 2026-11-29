import { useState } from 'react';
import { CheckCircle2, Circle, ArrowRightCircle } from 'lucide-react';
import { ROADMAP_PHASES } from '../data/architectureData';

export function RoadmapView() {
  const [filter, setFilter] = useState<'all' | 'core' | 'platform'>('all');

  const filteredPhases = ROADMAP_PHASES.filter((p) => {
    if (filter === 'core') return p.phase <= 9;
    if (filter === 'platform') return p.phase >= 10;
    return true;
  });

  return (
    <div className="space-y-8">
      <section className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            16-Phase Incremental Build &amp; Training Roadmap
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Every phase ends with an objective verification gate before advancing—from
            deterministic environment setup through custom BPE tokenization, from-scratch
            PyTorch training, agent tooling, and private-cloud deployment.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg shrink-0">
          <button
            type="button"
            onClick={() => setFilter('all')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              filter === 'all' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            All 16 Phases
          </button>
          <button
            type="button"
            onClick={() => setFilter('core')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              filter === 'core' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Phases 1–9 (Model)
          </button>
          <button
            type="button"
            onClick={() => setFilter('platform')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              filter === 'platform' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Phases 10–16 (Platform)
          </button>
        </div>
      </section>

      <div className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-200">
        {filteredPhases.map((item) => {
          const isCompleted = item.status === 'completed';
          const isNext = item.status === 'next';
          return (
            <div
              key={item.phase}
              className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start"
            >
              <div className="lg:col-span-4 space-y-1.5">
                <div className="flex items-center gap-2 text-xs font-mono">
                  <span className="font-semibold text-slate-500 tabular-nums">
                    Phase {String(item.phase).padStart(2, '0')}
                  </span>
                  <span aria-hidden="true">·</span>
                  {isCompleted ? (
                    <span className="inline-flex items-center gap-1 font-semibold text-emerald-700">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Completed &amp; Verified
                    </span>
                  ) : isNext ? (
                    <span className="inline-flex items-center gap-1 font-semibold text-blue-700">
                      <ArrowRightCircle className="w-3.5 h-3.5" />
                      Next Milestone
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-slate-500">
                      <Circle className="w-3.5 h-3.5" />
                      Planned
                    </span>
                  )}
                </div>
                <h2 className="text-base font-semibold text-slate-900">{item.title}</h2>
                <p className="text-xs text-slate-600 leading-relaxed">{item.summary}</p>
              </div>

              <div className="lg:col-span-4">
                <div className="text-xs font-semibold text-slate-700 mb-2">
                  Concrete Deliverables
                </div>
                <ul className="space-y-1 text-xs text-slate-600">
                  {item.deliverables.map((d) => (
                    <li key={d} className="flex items-start gap-2">
                      <span className="text-slate-400" aria-hidden="true">
                        –
                      </span>
                      <span>{d}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="lg:col-span-4 bg-slate-50 border border-slate-200 rounded-md p-3.5">
                <div className="text-xs font-semibold text-slate-800 mb-1">
                  Verification Gate
                </div>
                <p className="text-xs font-mono text-slate-600 leading-relaxed">
                  {item.verificationGate}
                </p>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
