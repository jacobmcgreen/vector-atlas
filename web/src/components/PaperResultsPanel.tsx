import React from 'react';
import {
  ARXIV_CATEGORY_META,
  type ArxivPaper,
  type HybridSearchHit,
  type RetrievalMode,
} from '../types/contracts';
import { BookOpen, Crosshair, ExternalLink, Sparkles } from 'lucide-react';

export interface PaperResultsPanelProps {
  papers?: ArxivPaper[];
  hits: HybridSearchHit[];
  labels: string[];
  clusters: number[];
  retrievalMode: RetrievalMode;
  selectedNodeId: number | null;
  matchedTokens?: string[];
  onSelectPaper: (nodeId: number) => void;
  onFocusPaper?: (nodeId: number) => void;
}

const FALLBACK_CLUSTER_COLORS = [
  '#22D3EE',
  '#38BDF8',
  '#34D399',
  '#818CF8',
  '#F59E0B',
  '#A78BFA',
  '#FB7185',
  '#2DD4BF',
];

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function renderHighlightedExcerpt(text: string, terms: string[]): React.ReactNode {
  const cleanTerms = Array.from(
    new Set(
      terms
        .map((t) => t.trim().toLowerCase())
        .filter((t) => t.length >= 2)
    )
  ).sort((a, b) => b.length - a.length);

  if (cleanTerms.length === 0) return text;

  const pattern = new RegExp(`(${cleanTerms.map(escapeRegExp).join('|')})`, 'gi');
  const parts = text.split(pattern);

  return parts.map((part, idx) => {
    const isMatch = cleanTerms.includes(part.toLowerCase());
    if (!isMatch) {
      return <React.Fragment key={idx}>{part}</React.Fragment>;
    }
    return (
      <mark
        key={idx}
        className="rounded bg-cyan-400/20 px-1 py-0.5 font-medium text-cyan-200 ring-1 ring-cyan-400/30"
      >
        {part}
      </mark>
    );
  });
}

function getCategoryStyle(category: string, clusterId: number): { label: string; color: string } {
  const meta = ARXIV_CATEGORY_META[category];
  if (meta) {
    return { label: category, color: meta.color };
  }
  const color =
    FALLBACK_CLUSTER_COLORS[Math.abs(clusterId) % FALLBACK_CLUSTER_COLORS.length] ?? '#22D3EE';
  return { label: category || `C${clusterId + 1}`, color };
}

export const PaperResultsPanel: React.FC<PaperResultsPanelProps> = ({
  papers,
  hits,
  labels,
  clusters,
  retrievalMode,
  selectedNodeId,
  matchedTokens = [],
  onSelectPaper,
  onFocusPaper,
}) => {
  const modeLabel =
    retrievalMode === 'hybrid'
      ? 'Hybrid RRF (BM25 + Vector)'
      : retrievalMode === 'dense'
      ? 'Vector Semantic Only'
      : 'Keyword BM25 Only';

  return (
    <section
      aria-label="Retrieved ArXiv Research Papers"
      className="rounded-xl border border-slate-800/80 bg-[#0C1018]/95 p-4 sm:p-5"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
            <BookOpen className="h-3.5 w-3.5" />
          </div>
          <div>
            <h3 className="text-sm font-semibold tracking-tight text-slate-100">
              Retrieved Research Papers
            </h3>
            <p className="text-xs text-slate-400">
              Click any card to focus its node in the 3D manifold, or open the paper on arXiv.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700/80 bg-[#07090E] px-2.5 py-1 font-mono text-[11px] text-slate-300">
            <Sparkles className="h-3 w-3 text-cyan-400" />
            {modeLabel}
          </span>
          <span className="rounded-full border border-slate-800 bg-[#07090E] px-2.5 py-1 font-mono text-[11px] text-slate-400 tabular-nums">
            {hits.length} {hits.length === 1 ? 'hit' : 'hits'}
          </span>
        </div>
      </div>

      {hits.length === 0 ? (
        <div className="rounded-lg border border-slate-800/80 bg-[#07090E] px-4 py-8 text-center">
          <p className="text-sm font-medium text-slate-200">
            No matching papers found for this filter and retrieval mode.
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Try switching from Keyword BM25 to Hybrid (BM25 + Vector) or relaxing the active topic filter.
          </p>
        </div>
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          {hits.map((hit, idx) => {
            const paper = papers?.[hit.id];
            const clusterId = clusters[hit.id] ?? 0;
            const title = paper?.title ?? labels[hit.id] ?? `Document #${hit.id}`;
            const authors = paper?.authors ?? [];
            const authorSummary =
              authors.length > 0
                ? authors.slice(0, 3).join(', ') + (authors.length > 3 ? ' et al.' : '')
                : 'Dataset Vector';
            const year = paper?.year;
            const arxivId = paper?.arxiv_id;
            const url = paper?.url;
            const cat = getCategoryStyle(paper?.category ?? '', clusterId);
            const isSelected = selectedNodeId === hit.id;
            const excerpt = hit.snippet || paper?.abstract_text || '';
            const highlightTerms =
              hit.matched_terms.length > 0 ? hit.matched_terms : matchedTokens;

            return (
              <article
                key={`${hit.id}-${idx}`}
                onClick={() => {
                  onSelectPaper(hit.id);
                  onFocusPaper?.(hit.id);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectPaper(hit.id);
                    onFocusPaper?.(hit.id);
                  }
                }}
                tabIndex={0}
                role="button"
                aria-pressed={isSelected}
                className={`group flex cursor-pointer flex-col justify-between rounded-xl border p-4 text-left transition ${
                  isSelected
                    ? 'border-cyan-400/60 bg-cyan-500/[0.06] ring-1 ring-cyan-400/25'
                    : 'border-slate-800/90 bg-[#07090E]/90 hover:border-slate-700 hover:bg-[#0B0F18]'
                }`}
              >
                <div>
                  {/* Card Top Meta Row */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-mono text-xs font-semibold text-slate-400 tabular-nums">
                        #{idx + 1}
                      </span>
                      <span
                        className="rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-medium"
                        style={{
                          borderColor: `${cat.color}44`,
                          backgroundColor: `${cat.color}16`,
                          color: cat.color,
                        }}
                      >
                        {cat.label}
                      </span>
                      {year && (
                        <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                          {year}
                        </span>
                      )}
                      {arxivId && (
                        <span className="font-mono text-[10px] text-slate-500">
                          arXiv:{arxivId}
                        </span>
                      )}
                    </div>

                    {/* Rank Pills */}
                    <div className="flex flex-wrap items-center gap-1 font-mono text-[10px] tabular-nums">
                      {hit.dense_rank !== null && (
                        <span className="rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 text-cyan-300">
                          Dense #{hit.dense_rank}
                        </span>
                      )}
                      {hit.bm25_rank !== null && (
                        <span className="rounded border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 text-amber-300">
                          BM25 #{hit.bm25_rank}
                        </span>
                      )}
                      <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300">
                        {retrievalMode === 'hybrid'
                          ? `RRF ${hit.rrf_score.toFixed(4)}`
                          : retrievalMode === 'bm25' && hit.bm25_score !== null
                          ? `Score ${hit.bm25_score.toFixed(2)}`
                          : hit.dense_distance !== null
                          ? `Dist ${hit.dense_distance.toFixed(3)}`
                          : `RRF ${hit.rrf_score.toFixed(4)}`}
                      </span>
                    </div>
                  </div>

                  {/* Clickable Paper Title */}
                  <div className="mt-2.5 flex items-start justify-between gap-2">
                    {url ? (
                      <a
                        href={url}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-start gap-1.5 text-sm font-semibold leading-snug text-slate-100 transition hover:text-cyan-300"
                      >
                        <span>{title}</span>
                        <ExternalLink className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500 transition group-hover:text-cyan-400" />
                      </a>
                    ) : (
                      <h4 className="text-sm font-semibold leading-snug text-slate-100">
                        {title}
                      </h4>
                    )}
                  </div>

                  {/* Authors */}
                  <div className="mt-1 text-xs text-slate-400">{authorSummary}</div>

                  {/* Highlighted Grounded Abstract Excerpt */}
                  {excerpt && (
                    <p className="mt-2.5 text-xs leading-relaxed text-slate-300">
                      {renderHighlightedExcerpt(excerpt, highlightTerms)}
                    </p>
                  )}
                </div>

                {/* Card Footer */}
                <div className="mt-3 flex items-center justify-between border-t border-slate-800/70 pt-2 font-mono text-[10px] text-slate-500">
                  <span>
                    {paper?.category_name ?? `Node #${hit.id}`}
                  </span>
                  <span className="inline-flex items-center gap-1 text-slate-400 group-hover:text-cyan-300">
                    <Crosshair className="h-3 w-3" />
                    Focus in 3D
                  </span>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
};
