import React from 'react';
import type { ArxivPaper, HybridSearchHit } from '../types/contracts';

export interface PaperResultsPanelProps {
  papers?: ArxivPaper[];
  hits: HybridSearchHit[];
  labels: string[];
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function renderHighlightedExcerpt(text: string, terms: string[]): React.ReactNode {
  const cleanTerms = Array.from(
    new Set(terms.map((t) => t.trim().toLowerCase()).filter((t) => t.length >= 2))
  ).sort((a, b) => b.length - a.length);

  if (cleanTerms.length === 0) return text;

  const pattern = new RegExp(`(${cleanTerms.map(escapeRegExp).join('|')})`, 'gi');
  const parts = text.split(pattern);

  return parts.map((part, idx) =>
    cleanTerms.includes(part.toLowerCase()) ? (
      <mark key={idx} className="rounded-sm bg-sky-400/15 px-1 text-sky-200">
        {part}
      </mark>
    ) : (
      <React.Fragment key={idx}>{part}</React.Fragment>
    )
  );
}

export const PaperResultsPanel: React.FC<PaperResultsPanelProps> = ({
  papers,
  hits,
  labels,
}) => {
  if (hits.length === 0) {
    return (
      <div className="border-t border-zinc-800/80 py-12 text-center">
        <p className="text-sm text-zinc-300">
          No matching papers returned for this query and filter.
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          Switch from Post-filter to Inline filter, or try Hybrid mode.
        </p>
      </div>
    );
  }

  return (
    <ol className="divide-y divide-zinc-800/70 border-t border-zinc-800/80">
      {hits.map((hit, idx) => {
        const paper = papers?.[hit.id];
        const title = paper?.title ?? labels[hit.id] ?? `Document #${hit.id}`;
        const authors = paper?.authors ?? [];
        const authorLine =
          authors.length > 0
            ? authors.slice(0, 3).join(', ') + (authors.length > 3 ? ' et al.' : '')
            : 'Dataset Vector';

        return (
          <li key={hit.id} className="py-5 first:pt-5">
            <div className="flex items-start justify-between gap-4">
              <div className="flex min-w-0 items-baseline gap-3">
                <span className="shrink-0 font-mono text-xs text-zinc-500 tabular-nums">
                  {String(idx + 1).padStart(2, '0')}
                </span>
                <div className="min-w-0">
                  {paper?.url ? (
                    <a
                      href={paper.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-[15px] font-medium leading-snug text-zinc-100 transition-colors hover:text-sky-300"
                    >
                      {title}
                    </a>
                  ) : (
                    <span className="text-[15px] font-medium leading-snug text-zinc-100">
                      {title}
                    </span>
                  )}

                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-zinc-500">
                    <span>{authorLine}</span>
                    {paper?.year && (
                      <>
                        <span>·</span>
                        <span className="font-mono tabular-nums">{paper.year}</span>
                      </>
                    )}
                    {paper?.category && (
                      <>
                        <span>·</span>
                        <span className="font-mono text-zinc-400">{paper.category}</span>
                      </>
                    )}
                  </div>
                </div>
              </div>

              <div className="hidden shrink-0 items-center gap-2.5 pt-0.5 font-mono text-[11px] text-zinc-500 tabular-nums sm:flex">
                {hit.dense_rank !== null && <span>Dense #{hit.dense_rank}</span>}
                {hit.bm25_rank !== null && <span>BM25 #{hit.bm25_rank}</span>}
                {hit.dense_rank === null && hit.bm25_rank === null && (
                  <span>RRF {hit.rrf_score.toFixed(4)}</span>
                )}
              </div>
            </div>

            {hit.snippet && (
              <p className="mt-2 pl-7 text-[13px] leading-relaxed text-zinc-400 line-clamp-2">
                {renderHighlightedExcerpt(hit.snippet, hit.matched_terms)}
              </p>
            )}
          </li>
        );
      })}
    </ol>
  );
};
