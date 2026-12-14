import React from 'react';
import { ExternalLink } from 'lucide-react';
import type { ArxivPaper, HybridSearchHit } from '../types/contracts';

export interface PaperResultsPanelProps {
  papers?: ArxivPaper[];
  hits: HybridSearchHit[];
  labels: string[];
  selectedDocId?: number | null;
  onSelectPaper?: (hit: HybridSearchHit) => void;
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
  selectedDocId,
  onSelectPaper,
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
        const isSelected = selectedDocId === hit.id;

        return (
          <li key={hit.id}>
            <div
              role={onSelectPaper ? 'button' : undefined}
              tabIndex={onSelectPaper ? 0 : undefined}
              onClick={() => onSelectPaper?.(hit)}
              onKeyDown={(e) => {
                if (!onSelectPaper) return;
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectPaper(hit);
                }
              }}
              className={`group -mx-2 rounded-md px-2 py-5 transition-colors ${
                onSelectPaper
                  ? 'cursor-pointer hover:bg-zinc-900/50 focus:bg-zinc-900/50 focus:outline-none'
                  : ''
              } ${isSelected ? 'bg-zinc-900/70' : ''}`}
            >
              <div className="flex items-start justify-between gap-4">
                <div className="flex min-w-0 items-baseline gap-3">
                  <span className="shrink-0 font-mono text-xs text-zinc-500 tabular-nums">
                    {String(idx + 1).padStart(2, '0')}
                  </span>
                  <div className="min-w-0">
                    <div className="flex items-baseline gap-2">
                      <span className="text-[15px] font-medium leading-snug text-zinc-100 transition-colors group-hover:text-sky-300">
                        {title}
                      </span>
                      {paper?.url && (
                        <a
                          href={paper.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          onClick={(e) => e.stopPropagation()}
                          aria-label={`Open ${title} on arXiv`}
                          title="Open on arXiv"
                          className="inline-flex shrink-0 items-center text-zinc-500 transition-colors hover:text-sky-300"
                        >
                          <ExternalLink className="h-3.5 w-3.5" />
                        </a>
                      )}
                    </div>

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
            </div>
          </li>
        );
      })}
    </ol>
  );
};
