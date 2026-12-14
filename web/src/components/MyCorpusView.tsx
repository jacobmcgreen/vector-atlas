import React, { useMemo, useRef, useState } from 'react';
import { ArrowRight, Download, FileText, RotateCcw, Upload } from 'lucide-react';
import { ALGORITHM_CONFIGS, type AlgorithmId } from '../types/contracts';
import {
  parseCorpusFile,
  SAMPLE_CORPORA,
  type CorpusDocumentInput,
} from '../utils/corpusParser';
import { formatBytes } from '../utils/pareto';

export interface CustomCorpusStats {
  name: string;
  docCount: number;
  buildTimeMs: number;
  isCustom: boolean;
  memorySummary: { algorithm: string; memoryBytes: number }[];
}

export interface MyCorpusViewProps {
  stats: CustomCorpusStats;
  onIndexCorpus: (name: string, docs: CorpusDocumentInput[]) => Promise<void>;
  onResetToArxiv: () => Promise<void>;
  onExportVbin: () => void;
  onGoToSearch: () => void;
}

type PasteFormat = 'auto' | 'md' | 'txt' | 'json' | 'csv';

function formatBuildTime(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '<1 ms';
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

function stripExtension(filename: string): string {
  return filename.replace(/\.[^/.]+$/, '') || filename;
}

function inferPasteFilename(format: PasteFormat, content: string): string {
  if (format !== 'auto') return `pasted.${format}`;
  const trimmed = content.trim();
  if (trimmed.startsWith('[') || trimmed.startsWith('{')) return 'pasted.json';
  if (/^#{1,3}\s+\S/m.test(trimmed)) return 'pasted.md';
  return 'pasted.txt';
}

function resolveAlgorithmMeta(algorithm: string): { label: string; color: string } {
  const cfg = ALGORITHM_CONFIGS[algorithm as AlgorithmId];
  if (cfg) {
    return { label: cfg.label, color: cfg.color };
  }
  return { label: algorithm, color: '#94A3B8' };
}

export const MyCorpusView: React.FC<MyCorpusViewProps> = ({
  stats,
  onIndexCorpus,
  onResetToArxiv,
  onExportVbin,
  onGoToSearch,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dragDepthRef = useRef(0);

  const [isDragging, setIsDragging] = useState(false);
  const [pasteName, setPasteName] = useState('');
  const [pasteText, setPasteText] = useState('');
  const [pasteFormat, setPasteFormat] = useState<PasteFormat>('auto');
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const totalMemoryBytes = useMemo(
    () => stats.memorySummary.reduce((sum, item) => sum + item.memoryBytes, 0),
    [stats.memorySummary]
  );

  const runIndex = async (name: string, docs: CorpusDocumentInput[], label: string) => {
    if (docs.length === 0) {
      setErrorMsg('No indexable text chunks were found in that input.');
      setStatusMsg(null);
      return;
    }

    setBusyAction(label);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      await onIndexCorpus(name, docs);
      setStatusMsg(`Indexed ${docs.length.toLocaleString()} chunks into "${name}".`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to index corpus.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);

    setBusyAction('files');
    setErrorMsg(null);
    setStatusMsg(null);

    try {
      const parsedLists = await Promise.all(
        files.map(async (file) => {
          const text = await file.text();
          return parseCorpusFile(file.name, text);
        })
      );
      const combined = parsedLists.flat();
      if (combined.length === 0) {
        setErrorMsg('Selected files produced 0 non-empty document chunks.');
        setBusyAction(null);
        return;
      }

      const corpusName =
        files.length === 1
          ? stripExtension(files[0].name)
          : `${stripExtension(files[0].name)} + ${files.length - 1} more`;

      await onIndexCorpus(corpusName, combined);
      setStatusMsg(
        `Indexed ${combined.length.toLocaleString()} chunks from ${files.length} ${
          files.length === 1 ? 'file' : 'files'
        }.`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to parse uploaded files.');
    } finally {
      setBusyAction(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handlePasteSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pasteText.trim()) return;

    try {
      const virtualFilename = inferPasteFilename(pasteFormat, pasteText);
      const docs = parseCorpusFile(virtualFilename, pasteText);
      const name = pasteName.trim() || 'Pasted Notes';
      await runIndex(name, docs, 'paste');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to parse pasted notes.');
      setStatusMsg(null);
    }
  };

  const handleReset = async () => {
    setBusyAction('reset');
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      await onResetToArxiv();
      setStatusMsg('Restored default 1,600 ArXiv papers corpus.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to restore ArXiv corpus.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleDragEnter = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current += 1;
    setIsDragging(true);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDragging(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current = 0;
    setIsDragging(false);
    void handleFiles(e.dataTransfer.files);
  };

  const isBusy = busyAction !== null;

  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <h1 className="text-2xl font-medium tracking-tight text-zinc-100">My Corpus</h1>
        <p className="max-w-2xl text-sm leading-relaxed text-zinc-400">
          Index your own notes locally in WebAssembly — 100% private, nothing leaves your browser.
        </p>
      </header>

      {(errorMsg || statusMsg) && (
        <div
          role={errorMsg ? 'alert' : 'status'}
          className={`rounded-lg border px-4 py-3 text-xs ${
            errorMsg
              ? 'border-rose-500/30 bg-rose-950/20 text-rose-300'
              : 'border-sky-400/25 bg-sky-400/5 text-sky-200'
          }`}
        >
          {errorMsg ?? statusMsg}
        </div>
      )}

      <section
        aria-label="Active index status"
        className="rounded-lg border border-zinc-800/80 bg-[#111114] p-5 sm:p-6"
      >
        <div className="flex flex-col justify-between gap-4 border-b border-zinc-800/80 pb-5 sm:flex-row sm:items-start">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2.5">
              <span className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
                Active Index
              </span>
              <span
                className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                  stats.isCustom
                    ? 'border-sky-400/30 bg-sky-400/10 text-sky-300'
                    : 'border-zinc-800 bg-zinc-900/70 text-zinc-400'
                }`}
              >
                {stats.isCustom ? 'Custom local corpus' : 'Default ArXiv corpus'}
              </span>
            </div>
            <h2 className="text-base font-medium text-zinc-100">{stats.name}</h2>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-zinc-400 tabular-nums">
              <span>{stats.docCount.toLocaleString()} chunks</span>
              <span className="text-zinc-700">·</span>
              <span>Built in {formatBuildTime(stats.buildTimeMs)}</span>
              {totalMemoryBytes > 0 && (
                <>
                  <span className="text-zinc-700">·</span>
                  <span>{formatBytes(totalMemoryBytes)} total index RAM</span>
                </>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onGoToSearch}
              disabled={isBusy}
              className="inline-flex items-center gap-1.5 rounded-md bg-zinc-100 px-3 py-1.5 text-xs font-medium text-zinc-950 transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              <span>Search this corpus</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onExportVbin}
              disabled={isBusy}
              className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/60 px-3 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:border-zinc-700 hover:text-zinc-100 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5 text-zinc-400" />
              <span>Export .vbin</span>
            </button>
            {stats.isCustom && (
              <button
                type="button"
                onClick={handleReset}
                disabled={isBusy}
                className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/60 px-3 py-1.5 text-xs font-medium text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <RotateCcw className="h-3.5 w-3.5 text-zinc-400" />
                <span>{busyAction === 'reset' ? 'Restoring...' : 'Restore 1,600 ArXiv papers'}</span>
              </button>
            )}
          </div>
        </div>

        <div className="pt-4">
          <div className="mb-2.5 font-mono text-[11px] uppercase tracking-wider text-zinc-500">
            Per-Index Memory Footprint
          </div>
          {stats.memorySummary.length > 0 ? (
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
              {stats.memorySummary.map((entry) => {
                const meta = resolveAlgorithmMeta(entry.algorithm);
                return (
                  <div
                    key={entry.algorithm}
                    className="flex items-center justify-between rounded-md border border-zinc-800/70 bg-[#09090B]/70 px-3 py-2 text-xs"
                  >
                    <span className="inline-flex items-center gap-2 text-zinc-300">
                      <span
                        className="h-1.5 w-1.5 rounded-full"
                        style={{ backgroundColor: meta.color }}
                      />
                      <span className="truncate">{meta.label}</span>
                    </span>
                    <span className="font-mono text-zinc-400 tabular-nums">
                      {formatBytes(entry.memoryBytes)}
                    </span>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-xs text-zinc-500">
              Memory breakdown becomes available once the WebAssembly index is loaded.
            </p>
          )}
        </div>
      </section>

      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
            1-Click Sample Corpora
          </h2>
          <span className="text-xs text-zinc-500">Test local indexing immediately</span>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          {SAMPLE_CORPORA.map((sample) => {
            const loadingThis = busyAction === sample.id;
            return (
              <button
                key={sample.id}
                type="button"
                disabled={isBusy}
                onClick={() => void runIndex(sample.name, sample.docs, sample.id)}
                className="group flex flex-col justify-between rounded-lg border border-zinc-800/80 bg-[#111114] p-4 text-left transition-colors hover:border-zinc-700 disabled:cursor-not-allowed disabled:opacity-60"
              >
                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-zinc-100 group-hover:text-sky-300 transition-colors">
                      {sample.name}
                    </span>
                    <span className="shrink-0 font-mono text-[11px] text-zinc-500 tabular-nums">
                      {loadingThis ? 'Indexing...' : `${sample.docs.length} chunks`}
                    </span>
                  </div>
                  <p className="text-xs leading-relaxed text-zinc-400">{sample.description}</p>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="space-y-3">
          <h2 className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
            Drop or Upload Files
          </h2>

          <div
            onDragEnter={handleDragEnter}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => !isBusy && fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if ((e.key === 'Enter' || e.key === ' ') && !isBusy) {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            role="button"
            tabIndex={0}
            aria-label="Upload corpus files"
            className={`flex min-h-[248px] cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed p-6 text-center transition-colors ${
              isDragging
                ? 'border-sky-400/70 bg-sky-400/5'
                : 'border-zinc-800 bg-[#111114] hover:border-zinc-700'
            } ${isBusy ? 'cursor-not-allowed opacity-60' : ''}`}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".md,.markdown,.txt,.json,.csv"
              onChange={(e) => void handleFiles(e.target.files)}
              className="hidden"
            />
            <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-md border border-zinc-800 bg-[#09090B]">
              <Upload className="h-4 w-4 text-zinc-400" />
            </div>
            <p className="text-sm font-medium text-zinc-200">
              {busyAction === 'files'
                ? 'Parsing & building local indexes...'
                : 'Drop files here or click to browse'}
            </p>
            <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-zinc-500">
              Supports <span className="font-mono text-zinc-400">.md</span>,{' '}
              <span className="font-mono text-zinc-400">.txt</span>,{' '}
              <span className="font-mono text-zinc-400">.json</span>, and{' '}
              <span className="font-mono text-zinc-400">.csv</span>. Multiple files are combined
              into one local corpus.
            </p>
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
            Paste Notes Directly
          </h2>

          <form
            onSubmit={handlePasteSubmit}
            className="flex min-h-[248px] flex-col justify-between rounded-lg border border-zinc-800/80 bg-[#111114] p-4"
          >
            <div className="space-y-3">
              <div className="flex gap-2">
                <input
                  type="text"
                  value={pasteName}
                  onChange={(e) => setPasteName(e.target.value)}
                  placeholder="Corpus name (default: Pasted Notes)"
                  aria-label="Corpus name"
                  className="min-w-0 flex-1 rounded-md border border-zinc-800 bg-[#09090B] px-3 py-1.5 text-xs text-zinc-100 placeholder-zinc-500 focus:border-zinc-600 focus:outline-none"
                />
                <select
                  aria-label="Paste format"
                  value={pasteFormat}
                  onChange={(e) => setPasteFormat(e.target.value as PasteFormat)}
                  className="rounded-md border border-zinc-800 bg-[#09090B] px-2.5 py-1.5 text-xs text-zinc-300 focus:border-zinc-600 focus:outline-none"
                >
                  <option value="auto">Auto</option>
                  <option value="md">Markdown</option>
                  <option value="txt">Plain text</option>
                  <option value="json">JSON</option>
                  <option value="csv">CSV</option>
                </select>
              </div>

              <textarea
                value={pasteText}
                onChange={(e) => setPasteText(e.target.value)}
                rows={6}
                placeholder="Paste Markdown sections (# Heading), blank-line separated paragraphs, JSON array, or CSV..."
                aria-label="Paste notes text"
                className="w-full resize-y rounded-md border border-zinc-800 bg-[#09090B] p-3 font-mono text-xs leading-relaxed text-zinc-200 placeholder-zinc-600 focus:border-zinc-600 focus:outline-none"
              />
            </div>

            <div className="mt-3 flex items-center justify-between gap-3">
              <span className="inline-flex items-center gap-1.5 text-[11px] text-zinc-500">
                <FileText className="h-3.5 w-3.5" />
                <span>Embedded & indexed on-device</span>
              </span>
              <button
                type="submit"
                disabled={isBusy || !pasteText.trim()}
                className="rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-100 transition-colors hover:border-zinc-500 hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {busyAction === 'paste' ? 'Indexing...' : 'Index pasted notes'}
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
};
