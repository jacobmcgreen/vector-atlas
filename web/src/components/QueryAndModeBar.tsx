import React, { useEffect, useState } from 'react';
import type { ExplorerMode, RetrievalMode } from '../types/contracts';
import {
  Check,
  Compass,
  Filter,
  GitBranch,
  Link2,
  Search,
  Sparkles,
  Upload,
  Zap,
} from 'lucide-react';

interface QueryAndModeBarProps {
  mode: ExplorerMode;
  queryExpression: string;
  matchedTokens: string[];
  unknownTokens?: string[];
  retrievalMode?: RetrievalMode;
  onChangeMode: (mode: ExplorerMode) => void;
  onChangeRetrievalMode?: (mode: RetrievalMode) => void;
  onSubmitExpression: (expr: string) => void;
  onCopyShareLink: () => Promise<boolean> | boolean;
}

const MODE_TABS: {
  id: ExplorerMode;
  label: string;
  shortLabel: string;
  icon: React.FC<{ className?: string }>;
}[] = [
  { id: 'explore', label: 'Live Search', shortLabel: 'Search', icon: Compass },
  { id: 'race', label: 'Engine Race', shortLabel: 'Race', icon: Zap },
  { id: 'filter_lab', label: 'Permission Filters', shortLabel: 'Filters', icon: Filter },
  { id: 'build_lab', label: 'Graph Build X-Ray', shortLabel: 'Build', icon: GitBranch },
  { id: 'byo', label: 'Upload Vectors', shortLabel: 'Upload', icon: Upload },
];

const RETRIEVAL_MODES: {
  id: RetrievalMode;
  label: string;
  shortLabel: string;
  hint: string;
}[] = [
  {
    id: 'hybrid',
    label: 'Hybrid (BM25 + Vector)',
    shortLabel: 'Hybrid',
    hint: 'Reciprocal Rank Fusion combining keyword BM25 and dense vector search',
  },
  {
    id: 'dense',
    label: 'Vector Only',
    shortLabel: 'Vector',
    hint: 'Pure semantic nearest-neighbor graph traversal',
  },
  {
    id: 'bm25',
    label: 'Keyword BM25',
    shortLabel: 'BM25',
    hint: 'Exact lexical inverted-index scoring without dense vectors',
  },
];

export const ARXIV_PRESET_QUERIES = [
  'FlashAttention GPU memory bandwidth',
  'Sparse Mixture of Experts routing',
  'Diffusion robotic manipulation',
  'Adversarial prompt security attacks',
  'Distributed database consensus',
];

export const QueryAndModeBar: React.FC<QueryAndModeBarProps> = ({
  mode,
  queryExpression,
  matchedTokens,
  unknownTokens = [],
  retrievalMode = 'hybrid',
  onChangeMode,
  onChangeRetrievalMode,
  onSubmitExpression,
  onCopyShareLink,
}) => {
  const [draft, setDraft] = useState(queryExpression);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setDraft(queryExpression);
  }, [queryExpression]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (trimmed) {
      onSubmitExpression(trimmed);
    }
  };

  const handleCopy = async () => {
    const ok = await onCopyShareLink();
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <div className="border-b border-slate-800/80 bg-[#0A0D14]/95 px-3 py-3 sm:px-6 lg:px-8">
      <div className="mx-auto flex max-w-7xl flex-col gap-2.5">
        {/* Top row: 5-mode segmented tabs + Retrieval Mode + Copy Link */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            role="tablist"
            aria-label="Vector Atlas Laboratory Modes"
            className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-800/90 bg-[#07090E] p-1"
          >
            {MODE_TABS.map((tab) => {
              const Icon = tab.icon;
              const active = mode === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => onChangeMode(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 font-mono text-[11px] font-medium transition ${
                    active
                      ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/50'
                      : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span className="hidden sm:inline">{tab.label}</span>
                  <span className="sm:hidden">{tab.shortLabel}</span>
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {onChangeRetrievalMode && (mode === 'explore' || mode === 'filter_lab') && (
              <div
                role="radiogroup"
                aria-label="Retrieval Mode"
                className="flex items-center gap-1 rounded-xl border border-slate-800/90 bg-[#07090E] p-1"
              >
                {RETRIEVAL_MODES.map((rm) => {
                  const active = retrievalMode === rm.id;
                  return (
                    <button
                      key={rm.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      title={rm.hint}
                      onClick={() => onChangeRetrievalMode(rm.id)}
                      className={`rounded-lg px-2.5 py-1 font-mono text-[11px] font-medium transition ${
                        active
                          ? rm.id === 'hybrid'
                            ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50'
                            : rm.id === 'dense'
                            ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/50'
                            : 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/50'
                          : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                      }`}
                    >
                      <span className="hidden md:inline">{rm.label}</span>
                      <span className="md:hidden">{rm.shortLabel}</span>
                    </button>
                  );
                })}
              </div>
            )}

            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/70 bg-[#07090E] px-2.5 py-1.5 font-mono text-[11px] text-slate-200 transition hover:border-cyan-400/50 hover:text-cyan-200"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  <span className="text-emerald-300">Link Copied</span>
                </>
              ) : (
                <>
                  <Link2 className="h-3.5 w-3.5 text-cyan-400" />
                  <span>Share Link</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Bottom row: Natural-Language ArXiv Query Bar + Presets */}
        <div className="flex flex-col gap-2">
          <form onSubmit={handleSubmit} className="flex flex-1 items-center gap-2">
            <div className="flex flex-1 items-center gap-2 rounded-lg border border-slate-700/70 bg-[#07090E] px-3 py-2 focus-within:border-cyan-400/70">
              <Search className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <input
                type="text"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder='Search ArXiv AI/ML papers (e.g. "FlashAttention GPU memory bandwidth" or "Sparse Mixture of Experts routing")'
                aria-label="Search ArXiv research papers or vector query"
                className="w-full bg-transparent font-mono text-xs text-slate-100 outline-none placeholder:text-slate-500"
              />
              {(matchedTokens.length > 0 || unknownTokens.length > 0) && (
                <div className="hidden items-center gap-1 sm:flex">
                  {matchedTokens.slice(0, 3).map((tok, i) => (
                    <span
                      key={`m-${tok}-${i}`}
                      className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300"
                    >
                      {tok}
                    </span>
                  ))}
                  {unknownTokens.slice(0, 1).map((tok, i) => (
                    <span
                      key={`u-${tok}-${i}`}
                      title="Term not in GloVe 12k vocab; matched lexically via BM25"
                      className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300"
                    >
                      {tok} (BM25)
                    </span>
                  ))}
                </div>
              )}
            </div>
            <button
              type="submit"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/20 px-3.5 py-2 font-mono text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/30"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Search Papers
            </button>
          </form>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
              Try a query:
            </span>
            {ARXIV_PRESET_QUERIES.map((preset) => {
              const isActive = queryExpression.toLowerCase() === preset.toLowerCase();
              return (
                <button
                  key={preset}
                  type="button"
                  onClick={() => {
                    setDraft(preset);
                    onSubmitExpression(preset);
                  }}
                  className={`rounded-md border px-2 py-1 font-mono text-[10px] transition ${
                    isActive
                      ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                      : 'border-slate-800 bg-[#07090E] text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  {preset}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
