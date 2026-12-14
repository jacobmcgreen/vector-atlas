import React, { useEffect, useMemo, useState } from 'react';
import { Check, Copy, ExternalLink, FileText, X } from 'lucide-react';
import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type ArxivPaper,
  type Bm25TermBreakdown,
  type Dataset3D,
  type HybridSearchHit,
  type RetrievalMode,
  type SimilarPapersResult,
} from '../types/contracts';

export interface PaperInspectorDrawerProps {
  docId: number | null;
  dataset: Dataset3D;
  hit: HybridSearchHit | null;
  queryText: string;
  retrievalMode: RetrievalMode;
  algorithm: AlgorithmId;
  explainBm25: (queryText: string, docId: number) => Bm25TermBreakdown[];
  findSimilar: (
    docId: number,
    algorithm: AlgorithmId,
    param?: number,
    k?: number
  ) => SimilarPapersResult;
  onSelectDoc: (docId: number) => void;
  onClose: () => void;
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function renderHighlightedText(text: string, terms: string[]): React.ReactNode {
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

function buildBibtex(paper: ArxivPaper | undefined, title: string, docId: number): string {
  const authorsList = paper?.authors ?? [];
  const firstSurname =
    (authorsList[0] ?? 'author')
      .split(/\s+/)
      .pop()
      ?.toLowerCase()
      .replace(/[^a-z0-9]/g, '') || 'doc';
  const year = paper?.year || new Date().getFullYear();
  const rawId = paper?.arxiv_id || `doc${docId}`;
  const citeKey = `${firstSurname}${year}_${rawId.replace(/[^a-zA-Z0-9]/g, '')}`;
  const authorField = authorsList.length > 0 ? authorsList.join(' and ') : 'Unknown';
  const category = paper?.category || 'cs.AI';
  const cleanTitle = (paper?.title ?? title).replace(/[{}]/g, '');

  if (paper?.arxiv_id && !paper.arxiv_id.startsWith('custom-')) {
    return `@article{${citeKey},\n  title={${cleanTitle}},\n  author={${authorField}},\n  year={${year}},\n  eprint={${paper.arxiv_id}},\n  archivePrefix={arXiv},\n  primaryClass={${category}}\n}`;
  }

  return `@misc{${citeKey},\n  title={${cleanTitle}},\n  author={${authorField}},\n  year={${year}}\n}`;
}

export const PaperInspectorDrawer: React.FC<PaperInspectorDrawerProps> = ({
  docId,
  dataset,
  hit,
  queryText,
  retrievalMode,
  algorithm,
  explainBm25,
  findSimilar,
  onSelectDoc,
  onClose,
}) => {
  const [copiedBibtex, setCopiedBibtex] = useState(false);

  useEffect(() => {
    setCopiedBibtex(false);
  }, [docId]);

  useEffect(() => {
    if (docId === null) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [docId, onClose]);

  const bm25Terms = useMemo(() => {
    if (docId === null) return [];
    return explainBm25(queryText, docId);
  }, [docId, queryText, explainBm25]);

  const similarResult = useMemo(() => {
    if (docId === null) return null;
    return findSimilar(docId, algorithm, undefined, 6);
  }, [docId, algorithm, findSimilar]);

  if (docId === null) return null;

  const paper = dataset.papers?.[docId];
  const title = paper?.title ?? dataset.labels[docId] ?? `Document #${docId}`;
  const authors = paper?.authors ?? [];
  const abstractText = paper?.abstract_text ?? '';
  const hasArxivUrl = Boolean(paper?.url);
  const pdfUrl =
    paper?.url && paper.url.includes('arxiv.org/abs/')
      ? paper.url.replace('/abs/', '/pdf/')
      : paper?.arxiv_id && !paper.arxiv_id.startsWith('custom-')
        ? `https://arxiv.org/pdf/${paper.arxiv_id}`
        : '';

  const highlightTerms = Array.from(
    new Set([
      ...(hit?.matched_terms ?? []),
      ...bm25Terms.map((t) => t.term),
    ])
  );

  const maxTermScore = bm25Terms.reduce((max, t) => Math.max(max, t.score), 0);
  const totalBm25Score = bm25Terms.reduce((sum, t) => sum + t.score, 0);

  const handleCopyBibtex = async () => {
    const bib = buildBibtex(paper, title, docId);
    try {
      await navigator.clipboard.writeText(bib);
      setCopiedBibtex(true);
      window.setTimeout(() => setCopiedBibtex(false), 2000);
    } catch {
      setCopiedBibtex(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-label={`Paper inspector: ${title}`}
    >
      <div
        className="fixed inset-0 bg-black/60 backdrop-blur-[1px]"
        onClick={onClose}
        aria-hidden="true"
      />

      <aside className="relative z-10 flex h-full w-full max-w-lg flex-col border-l border-zinc-800 bg-[#111114] text-zinc-100 shadow-2xl">
        <div className="flex items-start justify-between gap-4 border-b border-zinc-800/80 px-5 py-4">
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-zinc-400">
              {paper?.category && (
                <span className="rounded border border-zinc-800 bg-zinc-900/80 px-1.5 py-0.5 text-zinc-300">
                  {paper.category}
                </span>
              )}
              {paper?.year && <span className="tabular-nums">{paper.year}</span>}
              {paper?.arxiv_id && !paper.arxiv_id.startsWith('custom-') && (
                <span className="text-zinc-500">arXiv:{paper.arxiv_id}</span>
              )}
            </div>
            <h2 className="text-base font-medium leading-snug text-zinc-50">{title}</h2>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close paper inspector"
            className="shrink-0 rounded-md border border-zinc-800 bg-zinc-900/60 p-1.5 text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto px-5 py-5">
          <section className="space-y-3">
            {authors.length > 0 && (
              <p className="text-xs leading-relaxed text-zinc-400">{authors.join(', ')}</p>
            )}

            <div className="flex flex-wrap items-center gap-2">
              {hasArxivUrl && (
                <a
                  href={paper!.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-[#09090B] px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:border-zinc-700 hover:text-sky-300"
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                  Open on arXiv
                </a>
              )}
              {pdfUrl && (
                <a
                  href={pdfUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-[#09090B] px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:border-zinc-700 hover:text-sky-300"
                >
                  <FileText className="h-3.5 w-3.5" />
                  PDF
                </a>
              )}
              <button
                type="button"
                onClick={handleCopyBibtex}
                className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-[#09090B] px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:border-zinc-700 hover:text-zinc-50"
              >
                {copiedBibtex ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-sky-400" />
                    <span className="text-sky-300">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5 text-zinc-400" />
                    <span>Copy BibTeX</span>
                  </>
                )}
              </button>
            </div>
          </section>

          <section className="space-y-2 border-t border-zinc-800/80 pt-5">
            <h3 className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
              Abstract
            </h3>
            <p className="text-[13px] leading-relaxed text-zinc-300">
              {abstractText
                ? renderHighlightedText(abstractText, highlightTerms)
                : 'No abstract text available for this entry.'}
            </p>
          </section>

          <section className="space-y-3 border-t border-zinc-800/80 pt-5">
            <div className="flex items-center justify-between">
              <h3 className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
                Ranking Breakdown
              </h3>
              <span className="font-mono text-[11px] text-zinc-500">
                Mode: {retrievalMode.toUpperCase()}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-md border border-zinc-800/80 bg-[#09090B] px-3 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  Dense
                </div>
                <div className="mt-0.5 font-mono text-xs text-zinc-100 tabular-nums">
                  {hit?.dense_rank !== null && hit?.dense_rank !== undefined
                    ? `#${hit.dense_rank}`
                    : '—'}
                </div>
                <div className="font-mono text-[11px] text-zinc-500 tabular-nums">
                  {hit?.dense_distance !== null && hit?.dense_distance !== undefined
                    ? `dist ${hit.dense_distance.toFixed(4)}`
                    : 'unranked'}
                </div>
              </div>

              <div className="rounded-md border border-zinc-800/80 bg-[#09090B] px-3 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  BM25
                </div>
                <div className="mt-0.5 font-mono text-xs text-zinc-100 tabular-nums">
                  {hit?.bm25_rank !== null && hit?.bm25_rank !== undefined
                    ? `#${hit.bm25_rank}`
                    : '—'}
                </div>
                <div className="font-mono text-[11px] text-zinc-500 tabular-nums">
                  {hit?.bm25_score !== null && hit?.bm25_score !== undefined
                    ? `score ${hit.bm25_score.toFixed(2)}`
                    : totalBm25Score > 0
                      ? `score ${totalBm25Score.toFixed(2)}`
                      : 'unranked'}
                </div>
              </div>

              <div className="rounded-md border border-zinc-800/80 bg-[#09090B] px-3 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  RRF Fusion
                </div>
                <div className="mt-0.5 font-mono text-xs text-sky-300 tabular-nums">
                  {hit ? hit.rrf_score.toFixed(4) : '—'}
                </div>
                <div className="font-mono text-[11px] text-zinc-500">k = 60</div>
              </div>
            </div>

            {bm25Terms.length > 0 ? (
              <div className="overflow-hidden rounded-md border border-zinc-800/80 bg-[#09090B]">
                <table className="w-full border-collapse text-left font-mono text-[11px]">
                  <thead>
                    <tr className="border-b border-zinc-800/80 text-zinc-500">
                      <th className="px-3 py-2 font-medium">Term</th>
                      <th className="px-2 py-2 text-right font-medium">TF</th>
                      <th className="px-2 py-2 text-right font-medium">IDF</th>
                      <th className="px-3 py-2 text-right font-medium">BM25</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/60">
                    {bm25Terms.map((row) => {
                      const pct = maxTermScore > 0 ? (row.score / maxTermScore) * 100 : 0;
                      return (
                        <tr key={row.term} className="text-zinc-300">
                          <td className="px-3 py-1.5 text-zinc-100">{row.term}</td>
                          <td className="px-2 py-1.5 text-right tabular-nums text-zinc-400">
                            {row.tf}
                          </td>
                          <td className="px-2 py-1.5 text-right tabular-nums text-zinc-400">
                            {row.idf.toFixed(2)}
                          </td>
                          <td className="px-3 py-1.5 text-right tabular-nums">
                            <div className="flex items-center justify-end gap-2">
                              <div className="h-1.5 w-16 overflow-hidden rounded-full bg-zinc-800">
                                <div
                                  className="h-full rounded-full bg-sky-400/80"
                                  style={{ width: `${Math.max(4, Math.min(100, pct))}%` }}
                                />
                              </div>
                              <span className="w-10 text-right text-zinc-200">
                                {row.score.toFixed(2)}
                              </span>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-zinc-500">
                No overlapping lexical query tokens in this document (matched via dense semantics).
              </p>
            )}
          </section>

          <section className="space-y-3 border-t border-zinc-800/80 pt-5">
            <div className="flex items-center justify-between">
              <h3 className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
                Similar Papers (100D Vector Search)
              </h3>
              <span className="font-mono text-[11px] text-zinc-500">
                {ALGORITHM_CONFIGS[algorithm].shortLabel}
              </span>
            </div>

            {similarResult && similarResult.hits.length > 0 ? (
              <ol className="divide-y divide-zinc-800/70 rounded-md border border-zinc-800/80 bg-[#09090B]">
                {similarResult.hits.slice(0, 6).map((neighbor) => {
                  const nPaper = dataset.papers?.[neighbor.id];
                  const nTitle =
                    nPaper?.title ?? dataset.labels[neighbor.id] ?? `Document #${neighbor.id}`;
                  return (
                    <li key={neighbor.id}>
                      <button
                        type="button"
                        onClick={() => onSelectDoc(neighbor.id)}
                        className="flex w-full items-start justify-between gap-3 px-3 py-2.5 text-left transition-colors hover:bg-zinc-900/70"
                      >
                        <div className="flex min-w-0 items-baseline gap-2.5">
                          <span className="shrink-0 font-mono text-[11px] text-zinc-500 tabular-nums">
                            {String(neighbor.rank).padStart(2, '0')}
                          </span>
                          <div className="min-w-0">
                            <div className="truncate text-xs font-medium text-zinc-200">
                              {nTitle}
                            </div>
                            <div className="mt-0.5 flex items-center gap-2 font-mono text-[11px] text-zinc-500">
                              {nPaper?.category && <span>{nPaper.category}</span>}
                              {nPaper?.year && <span>· {nPaper.year}</span>}
                            </div>
                          </div>
                        </div>
                        <span className="shrink-0 font-mono text-[11px] text-sky-400/90 tabular-nums">
                          {neighbor.distance.toFixed(4)}
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ol>
            ) : (
              <p className="text-xs text-zinc-500">No nearest neighbors returned.</p>
            )}
          </section>
        </div>
      </aside>
    </div>
  );
};
