import React, { useEffect, useState } from 'react';
import type { ExplorerMode } from '../types/contracts';
import {
  Compass,
  Filter,
  GitBranch,
  Link2,
  Check,
  Search,
  Sparkles,
  Upload,
  Zap,
} from 'lucide-react';

interface QueryAndModeBarProps {
  mode: ExplorerMode;
  queryExpression: string;
  matchedTokens: string[];
  onChangeMode: (mode: ExplorerMode) => void;
  onSubmitExpression: (expr: string) => void;
  onCopyShareLink: () => Promise<boolean> | boolean;
}

const MODE_TABS: {
  id: ExplorerMode;
  label: string;
  shortLabel: string;
  icon: React.FC<{ className?: string }>;
}[] = [
  { id: 'explore', label: 'Explore 6 Indexes', shortLabel: 'Explore', icon: Compass },
  { id: 'race', label: 'Algorithm Race', shortLabel: 'Race', icon: Zap },
  { id: 'filter_lab', label: 'Filter Lab', shortLabel: 'Filter', icon: Filter },
  { id: 'build_lab', label: 'Build Lab', shortLabel: 'Build', icon: GitBranch },
  { id: 'byo', label: 'BYO Vectors', shortLabel: 'BYO', icon: Upload },
];

const PRESET_QUERIES = [
  'king - man + woman',
  'paris - france + japan',
  'quantum physics black hole',
  'tokyo sushi ramen',
];

export const QueryAndModeBar: React.FC<QueryAndModeBarProps> = ({
  mode,
  queryExpression,
  matchedTokens,
  onChangeMode,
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
    <div className="border-b border-slate-800/80 bg-[#0B0E16]/95 px-3 py-2.5 sm:px-6 lg:px-8">
      <div className="mx-auto flex max-w-7xl flex-col gap-2.5">
        {/* Top row: 5-mode segmented tabs + Copy Link */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            role="tablist"
            aria-label="Vector Atlas Explorer Modes"
            className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-800 bg-[#090B10] p-1"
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

          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/70 bg-slate-900/90 px-2.5 py-1.5 font-mono text-[11px] text-slate-200 transition hover:border-cyan-400/50 hover:text-cyan-200"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-400" />
                <span className="text-emerald-300">Copied!</span>
              </>
            ) : (
              <>
                <Link2 className="h-3.5 w-3.5 text-cyan-400" />
                <span>Copy Link</span>
              </>
            )}
          </button>
        </div>

        {/* Bottom row: Free-Text & Vector Arithmetic Query Bar + Presets */}
        <div className="flex flex-col gap-2 lg:flex-row lg:items-center lg:justify-between">
          <form onSubmit={handleSubmit} className="flex flex-1 items-center gap-2">
            <div className="flex flex-1 items-center gap-2 rounded-lg border border-slate-700/70 bg-[#090B10] px-3 py-1.5 focus-within:border-cyan-400/70">
              <Search className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <input
                type="text"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder='Phrase or vector arithmetic: "king - man + woman"'
                aria-label="Free-text or vector arithmetic query"
                className="w-full bg-transparent font-mono text-xs text-slate-100 outline-none placeholder:text-slate-500"
              />
              {matchedTokens.length > 0 && (
                <div className="hidden items-center gap-1 sm:flex">
                  {matchedTokens.slice(0, 3).map((tok, i) => (
                    <span
                      key={`${tok}-${i}`}
                      className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300"
                    >
                      {tok}
                    </span>
                  ))}
                </div>
              )}
            </div>
            <button
              type="submit"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/20 px-3 py-1.5 font-mono text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/30"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Search
            </button>
          </form>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
              Presets:
            </span>
            {PRESET_QUERIES.map((preset) => {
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
                      : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200'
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
