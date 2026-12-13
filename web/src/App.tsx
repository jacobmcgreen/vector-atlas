import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnnEngineAdapter } from './engine/annEngine';
import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type BenchmarkSuite,
  type Dataset3D,
  type EngineMode,
  type ExplorerMode,
  type FilterStrategy,
} from './types/contracts';
import { HnswExplorerCanvas } from './components/HnswExplorerCanvas';
import { QueryAndModeBar } from './components/QueryAndModeBar';
import { ControlDock } from './components/ControlDock';
import { TelemetryStrip } from './components/TelemetryStrip';
import { HopTimeline } from './components/HopTimeline';
import { ParetoChart } from './components/ParetoChart';
import { MemoryAndArchitecture } from './components/MemoryAndArchitecture';
import { prefersReducedMotion } from './utils/physics';
import { buildShareUrl, parseUrlState, syncUrlState } from './utils/urlState';
import {
  buildByoDataset,
  generateSampleManifoldText,
  parseByoVectors,
  type SampleManifoldKind,
} from './utils/byoParser';
import { Cpu, Sliders, Compass } from 'lucide-react';

const SESSION_REVEAL_KEY = 'va_intro_seen';

export function App(): React.ReactElement {
  const engineRef = useRef<AnnEngineAdapter | null>(null);
  if (!engineRef.current) {
    engineRef.current = new AnnEngineAdapter();
  }

  const initialUrlState = useMemo(() => {
    const search = typeof window !== 'undefined' ? window.location.search : '';
    return parseUrlState(search, {
      mode: 'explore',
      algo: 'hnsw',
      q: 'king - man + woman',
      param: ALGORITHM_CONFIGS.hnsw.defaultParam,
    });
  }, []);

  const [dataset, setDataset] = useState<Dataset3D>(() => engineRef.current!.getDataset());
  const [benchmarks, setBenchmarks] = useState<BenchmarkSuite>(() =>
    engineRef.current!.getBenchmarks()
  );
  const [engineMode, setEngineMode] = useState<EngineMode>(() =>
    engineRef.current!.getMode()
  );
  const [vocabCount, setVocabCount] = useState<number>(() =>
    engineRef.current!.getVocabCount()
  );
  const [isCustomByo, setIsCustomByo] = useState(false);
  const [byoError, setByoError] = useState<string | null>(null);

  // Effect #8: Clip-path reveal once per session, skipped under prefers-reduced-motion
  const [shouldRevealIntro] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    if (prefersReducedMotion()) return false;
    try {
      return window.sessionStorage.getItem(SESSION_REVEAL_KEY) !== '1';
    } catch {
      return false;
    }
  });

  useEffect(() => {
    if (!shouldRevealIntro) return;
    const timer = window.setTimeout(() => {
      try {
        window.sessionStorage.setItem(SESSION_REVEAL_KEY, '1');
      } catch {
        // ignore storage errors
      }
    }, 850);
    return () => window.clearTimeout(timer);
  }, [shouldRevealIntro]);

  const hasUserInteractedRef = useRef(false);

  const [mode, setMode] = useState<ExplorerMode>(initialUrlState.mode);
  const [algorithm, setAlgorithm] = useState<AlgorithmId>(initialUrlState.algo);
  const [paramValue, setParamValue] = useState<number>(initialUrlState.param);
  const [queryExpression, setQueryExpression] = useState<string>(initialUrlState.q);
  const [visibleLayers, setVisibleLayers] = useState<boolean[]>([true, true, true, true]);
  const [mobileControlsOpen, setMobileControlsOpen] = useState(
    initialUrlState.mode === 'byo'
  );

  // Filter Lab state
  const [filterClusterId, setFilterClusterId] = useState<number>(3);
  const [filterStrategy, setFilterStrategy] = useState<FilterStrategy>('inline_acorn');
  const [filterEf, setFilterEf] = useState<number>(36);

  // Build Lab state
  const [buildLabKind, setBuildLabKind] = useState<'vamana' | 'hnsw'>('vamana');
  const [vamanaPass, setVamanaPass] = useState<1 | 2>(2);
  const [hnswBuildStageIndex, setHnswBuildStageIndex] = useState<number>(5);

  // Hydrate /data/dataset-3d.json, /data/benchmarks.json, and WASM module if present
  useEffect(() => {
    let active = true;
    engineRef.current!.init().then((res) => {
      if (!active) return;
      const loadedDs = engineRef.current!.getDataset();
      setDataset(loadedDs);
      setBenchmarks(engineRef.current!.getBenchmarks());
      setEngineMode(res.mode);
      setVocabCount(engineRef.current!.getVocabCount());
    });
    return () => {
      active = false;
    };
  }, []);

  // Keep shareable URL deep-link in sync
  useEffect(() => {
    syncUrlState({
      mode,
      algo: algorithm,
      q: queryExpression,
      param: paramValue,
    });
  }, [mode, algorithm, queryExpression, paramValue]);

  const clusterNames = useMemo(
    () => engineRef.current!.getClusterNames(),
    [dataset, engineMode]
  );

  const voronoiCentroids = useMemo(
    () => engineRef.current!.getVoronoiCentroids(),
    [dataset, engineMode]
  );

  const vamanaPruneDiff = useMemo(
    () => engineRef.current!.getVamanaPruneDiff(),
    [dataset, engineMode]
  );

  const hnswBuildStages = useMemo(
    () => engineRef.current!.getHnswBuildStages(),
    [dataset, engineMode]
  );

  const activeTopology = useMemo(() => {
    return engineRef.current!.getTopologyForAlgorithm(algorithm);
  }, [dataset, engineMode, algorithm]);

  const queryId = useMemo(() => {
    const idx = dataset.labels.findIndex(
      (lbl) => lbl.toLowerCase() === queryExpression.trim().toLowerCase()
    );
    return idx >= 0 ? idx : null;
  }, [dataset.labels, queryExpression]);

  const semanticResult = useMemo(() => {
    return engineRef.current!.searchExpression(queryExpression, algorithm, paramValue, 10);
  }, [dataset, engineMode, queryExpression, algorithm, paramValue]);

  const raceData = useMemo(() => {
    if (mode !== 'race') return null;
    return engineRef.current!.runRace(queryId ?? queryExpression, undefined, 10);
  }, [mode, dataset, engineMode, queryId, queryExpression]);

  const filterData = useMemo(() => {
    if (mode !== 'filter_lab') return null;
    const clampedCluster = Math.max(0, Math.min(Math.max(0, clusterNames.length - 1), filterClusterId));
    return engineRef.current!.runFilterComparison(
      queryId ?? queryExpression,
      clampedCluster,
      filterEf,
      10
    );
  }, [mode, dataset, engineMode, queryId, queryExpression, filterClusterId, filterEf, clusterNames.length]);

  const activeTrace = useMemo(() => {
    if (mode === 'filter_lab' && filterData) {
      return filterStrategy === 'naive_post_filter'
        ? filterData.comparison.naive.trace
        : filterData.comparison.inline.trace;
    }
    if (mode === 'race' && raceData) {
      return raceData.race.hnsw;
    }
    return semanticResult.trace;
  }, [mode, filterData, filterStrategy, raceData, semanticResult]);

  const activeQueryCoord = useMemo<[number, number, number]>(() => {
    if (mode === 'race' && raceData) return raceData.queryCoord;
    if (mode === 'filter_lab' && filterData) return filterData.queryCoord;
    return semanticResult.query_coord3d;
  }, [mode, raceData, filterData, semanticResult.query_coord3d]);

  const maxActiveSteps = useMemo(() => {
    if (mode === 'race' && raceData) {
      return Math.max(
        1,
        raceData.race.hnsw.steps.length,
        raceData.race.vamana.steps.length,
        raceData.race.ivf_pq.steps.length
      );
    }
    return Math.max(1, activeTrace.steps.length);
  }, [mode, raceData, activeTrace.steps.length]);

  const [currentStep, setCurrentStep] = useState<number>(() =>
    Math.max(0, maxActiveSteps - 1)
  );
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [focusTrigger, setFocusTrigger] = useState<{ id: number; seq: number } | null>(
    null
  );

  useEffect(() => {
    const maxIdx = Math.max(0, maxActiveSteps - 1);
    if (!hasUserInteractedRef.current) {
      setCurrentStep(maxIdx);
    } else {
      setCurrentStep((prev) => Math.min(prev, maxIdx));
    }
  }, [maxActiveSteps]);

  // Single-run playback timer (stops cleanly at end)
  useEffect(() => {
    if (!isPlaying) return;
    if (prefersReducedMotion()) {
      setCurrentStep(Math.max(0, maxActiveSteps - 1));
      setIsPlaying(false);
      return;
    }

    const maxIdx = Math.max(0, maxActiveSteps - 1);
    if (currentStep >= maxIdx) {
      setIsPlaying(false);
      return;
    }

    const stepStride = Math.max(1, Math.ceil(maxActiveSteps / 75));
    const intervalMs = Math.max(
      32,
      Math.min(220, Math.round(2500 / Math.max(1, maxActiveSteps / stepStride)))
    );
    const id = window.setTimeout(() => {
      setCurrentStep((s) => {
        const next = Math.min(maxIdx, s + stepStride);
        if (next >= maxIdx) setIsPlaying(false);
        return next;
      });
    }, intervalMs);

    return () => window.clearTimeout(id);
  }, [isPlaying, currentStep, maxActiveSteps]);

  const triggerSingleTraceRun = useCallback(() => {
    if (prefersReducedMotion()) {
      setIsPlaying(false);
      return;
    }
    setCurrentStep(0);
    setIsPlaying(true);
  }, []);

  const handleChangeMode = useCallback(
    (nextMode: ExplorerMode) => {
      hasUserInteractedRef.current = true;
      setMode(nextMode);
      if (nextMode === 'byo') {
        setMobileControlsOpen(true);
      }
      if (nextMode === 'race' || nextMode === 'filter_lab') {
        triggerSingleTraceRun();
      } else {
        setIsPlaying(false);
      }
    },
    [triggerSingleTraceRun]
  );

  const handleSubmitExpression = useCallback(
    (expr: string) => {
      hasUserInteractedRef.current = true;
      setQueryExpression(expr);
      triggerSingleTraceRun();
    },
    [triggerSingleTraceRun]
  );

  const handleSelectQueryNode = useCallback(
    (nodeId: number) => {
      hasUserInteractedRef.current = true;
      const lbl = dataset.labels[nodeId];
      if (lbl) setQueryExpression(lbl);
      setFocusTrigger((prev) => ({ id: nodeId, seq: (prev?.seq ?? 0) + 1 }));
      triggerSingleTraceRun();
    },
    [dataset.labels, triggerSingleTraceRun]
  );

  const handleChangeAlgorithm = useCallback(
    (alg: AlgorithmId) => {
      hasUserInteractedRef.current = true;
      setAlgorithm(alg);
      setParamValue(ALGORITHM_CONFIGS[alg].defaultParam);
      triggerSingleTraceRun();
    },
    [triggerSingleTraceRun]
  );

  const handleChangeParam = useCallback((val: number) => {
    hasUserInteractedRef.current = true;
    setParamValue(val);
    setIsPlaying(false);
  }, []);

  const handleToggleLayer = useCallback((layer: number) => {
    hasUserInteractedRef.current = true;
    setVisibleLayers((prev) => {
      const next = [...prev];
      next[layer] = !next[layer];
      return next;
    });
  }, []);

  const handleStepChange = useCallback((step: number) => {
    hasUserInteractedRef.current = true;
    setIsPlaying(false);
    setCurrentStep(step);
  }, []);

  const handleTogglePlay = useCallback(() => {
    hasUserInteractedRef.current = true;
    const maxIdx = Math.max(0, maxActiveSteps - 1);
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    if (currentStep >= maxIdx) {
      setCurrentStep(0);
    }
    setIsPlaying(true);
  }, [isPlaying, currentStep, maxActiveSteps]);

  const handleResetTimeline = useCallback(() => {
    hasUserInteractedRef.current = true;
    setIsPlaying(false);
    setCurrentStep(0);
  }, []);

  const handleFocusNode = useCallback((nodeId: number) => {
    setFocusTrigger((prev) => ({ id: nodeId, seq: (prev?.seq ?? 0) + 1 }));
  }, []);

  const handleLoadByoText = useCallback((rawText: string, name = 'BYO Vectors') => {
    try {
      const parsed = parseByoVectors(rawText, name);
      const customDs = buildByoDataset(parsed, name);
      engineRef.current!.setCustomDataset(customDs);
      setDataset(customDs);
      setIsCustomByo(true);
      setByoError(null);
      setQueryExpression(customDs.labels[0] ?? 'vec_0');
      setFilterClusterId(0);
      setHnswBuildStageIndex(Math.max(0, (customDs.hnsw_build_stages?.length ?? 6) - 1));
      hasUserInteractedRef.current = true;
      setIsPlaying(false);
      setCurrentStep(0);
    } catch (err) {
      setByoError(err instanceof Error ? err.message : 'Failed to parse vector input.');
    }
  }, []);

  const handleLoadSampleManifold = useCallback(
    (kind: SampleManifoldKind) => {
      const sample = generateSampleManifoldText(kind);
      handleLoadByoText(sample.text, sample.title);
    },
    [handleLoadByoText]
  );

  const handleResetBaseDataset = useCallback(() => {
    engineRef.current!.restoreBaseDataset();
    const baseDs = engineRef.current!.getDataset();
    setDataset(baseDs);
    setIsCustomByo(false);
    setByoError(null);
    setQueryExpression('king - man + woman');
    setMode('explore');
  }, []);

  const handleCopyShareLink = useCallback(async () => {
    const shareUrl = buildShareUrl({
      mode,
      algo: algorithm,
      q: queryExpression,
      param: paramValue,
    });
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(shareUrl);
        return true;
      } catch {
        return false;
      }
    }
    return true;
  }, [mode, algorithm, queryExpression, paramValue]);

  return (
    <div
      className={`min-h-screen bg-[#090B10] text-slate-100 ${
        shouldRevealIntro ? 'va-hero-reveal' : ''
      }`}
    >
      {/* Top Instrument Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#090B10]/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-400/40 bg-cyan-500/15 text-cyan-400">
              <Compass className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-slate-100">
                  Vector Atlas
                </span>
                <span className="hidden rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300 sm:inline-block">
                  v2 Lab
                </span>
                <span className="hidden rounded border border-slate-700/70 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 md:inline-block">
                  {dataset.count.toLocaleString()} vecs · {dataset.dim}d · {dataset.metric}
                </span>
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-4 text-xs font-medium text-slate-300">
            <a href="#explorer" className="hidden transition hover:text-cyan-300 sm:inline">
              3D Lab
            </a>
            <a href="#benchmarks" className="transition hover:text-cyan-300">
              Recall vs QPS
            </a>
            <a href="#architecture" className="hidden transition hover:text-cyan-300 sm:inline">
              Architecture
            </a>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[10px] ${
                isCustomByo
                  ? 'border-violet-500/40 bg-violet-500/15 text-violet-300'
                  : engineMode === 'wasm'
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300'
              }`}
            >
              <Cpu className="h-3 w-3" />
              {isCustomByo
                ? 'BYO PCA'
                : engineMode === 'wasm'
                ? 'Rust WASM · SIMD128'
                : 'TS Engine'}
            </span>
            {vocabCount > 0 && !isCustomByo && (
              <span className="hidden rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-1 font-mono text-[10px] text-cyan-300 xl:inline-block">
                {vocabCount.toLocaleString()}-word Vocab
              </span>
            )}
          </nav>
        </div>
      </header>

      <main id="explorer">
        {/* 5-Mode Switcher + Free-Text & Vector Arithmetic Query Bar */}
        <QueryAndModeBar
          mode={mode}
          queryExpression={queryExpression}
          matchedTokens={
            mode === 'race' && raceData ? raceData.matchedTokens : semanticResult.matched_tokens
          }
          onChangeMode={handleChangeMode}
          onSubmitExpression={handleSubmitExpression}
          onCopyShareLink={handleCopyShareLink}
        />

        {/* Hero Section: Full-Bleed 3D Interactive Vector Laboratory */}
        <section className="relative h-[680px] w-full overflow-hidden border-b border-slate-800/80 lg:h-[calc(100vh-158px)] lg:min-h-[640px]">
          <HnswExplorerCanvas
            mode={mode}
            dataset={dataset}
            topology={activeTopology}
            trace={activeTrace}
            algorithm={algorithm}
            queryId={queryId}
            queryCoord={activeQueryCoord}
            currentStep={currentStep}
            visibleLayers={visibleLayers}
            voronoiCentroids={voronoiCentroids}
            raceResult={raceData?.race ?? null}
            raceStep={currentStep}
            filterResult={
              filterData
                ? filterStrategy === 'naive_post_filter'
                  ? filterData.comparison.naive
                  : filterData.comparison.inline
                : null
            }
            buildLabKind={buildLabKind}
            vamanaPass={vamanaPass}
            vamanaPruneDiff={vamanaPruneDiff}
            hnswBuildStage={hnswBuildStages[hnswBuildStageIndex] ?? null}
            onSelectNode={handleSelectQueryNode}
            focusNodeTrigger={focusTrigger}
          />

          {/* Mobile Control Toggle */}
          <button
            type="button"
            onClick={() => setMobileControlsOpen((o) => !o)}
            className="absolute left-3 top-3 z-30 inline-flex items-center gap-1.5 rounded-lg border border-slate-700/70 bg-[#10141E]/90 px-3 py-1.5 font-mono text-xs text-slate-200 backdrop-blur-md lg:hidden"
          >
            <Sliders className="h-3.5 w-3.5 text-cyan-400" />
            {mobileControlsOpen ? 'Hide Controls' : 'Lab Controls'}
          </button>

          {/* Desktop Left Control Dock & Mobile Drawer */}
          <div
            className={`pointer-events-none absolute left-3 top-14 z-20 max-h-[calc(100%-150px)] overflow-y-auto lg:top-4 lg:block ${
              mobileControlsOpen ? 'block w-[calc(100%-24px)] max-w-sm' : 'hidden'
            }`}
          >
            <ControlDock
              mode={mode}
              dataset={dataset}
              algorithm={algorithm}
              paramValue={paramValue}
              queryId={queryId}
              visibleLayers={visibleLayers}
              clusterNames={clusterNames}
              filterClusterId={filterClusterId}
              filterStrategy={filterStrategy}
              filterEf={filterEf}
              buildLabKind={buildLabKind}
              vamanaPass={vamanaPass}
              vamanaPruneDiff={vamanaPruneDiff}
              hnswBuildStageIndex={hnswBuildStageIndex}
              hnswBuildStages={hnswBuildStages}
              isCustomByo={isCustomByo}
              byoError={byoError}
              onChangeAlgorithm={handleChangeAlgorithm}
              onChangeParam={handleChangeParam}
              onSelectQuery={handleSelectQueryNode}
              onToggleLayer={handleToggleLayer}
              onReplayRace={triggerSingleTraceRun}
              onChangeFilterCluster={setFilterClusterId}
              onChangeFilterStrategy={setFilterStrategy}
              onChangeFilterEf={setFilterEf}
              onChangeBuildLabKind={setBuildLabKind}
              onChangeVamanaPass={setVamanaPass}
              onChangeHnswBuildStage={setHnswBuildStageIndex}
              onLoadByoText={handleLoadByoText}
              onLoadSampleManifold={handleLoadSampleManifold}
              onResetBaseDataset={handleResetBaseDataset}
            />
          </div>

          {/* Desktop Right Live Telemetry Strip / Scoreboard / Compare */}
          <div className="pointer-events-none absolute right-3 top-4 z-20 hidden max-h-[calc(100%-135px)] overflow-y-auto lg:block">
            <TelemetryStrip
              mode={mode}
              dataset={dataset}
              algorithm={algorithm}
              trace={activeTrace}
              recallAt10={semanticResult.exact_recall_at_10}
              currentStep={currentStep}
              matchedTokens={semanticResult.matched_tokens}
              raceResult={raceData?.race ?? null}
              filterComparison={filterData?.comparison ?? null}
              filterStrategy={filterStrategy}
              buildLabKind={buildLabKind}
              vamanaPass={vamanaPass}
              vamanaPruneDiff={vamanaPruneDiff}
              hnswBuildStage={hnswBuildStages[hnswBuildStageIndex]}
              onFocusNode={handleFocusNode}
              onSelectQuery={handleSelectQueryNode}
            />
          </div>

          {/* Bottom Hop / Race / Build Timeline Scrubber */}
          <div className="pointer-events-none absolute bottom-3 left-3 right-3 z-20">
            <HopTimeline
              mode={mode}
              dataset={dataset}
              trace={activeTrace}
              currentStep={currentStep}
              isPlaying={isPlaying}
              raceResult={raceData?.race ?? null}
              buildLabKind={buildLabKind}
              vamanaPass={vamanaPass}
              hnswBuildStageIndex={hnswBuildStageIndex}
              hnswBuildStageCount={hnswBuildStages.length}
              onStepChange={handleStepChange}
              onTogglePlay={handleTogglePlay}
              onReset={handleResetTimeline}
              onChangeVamanaPass={setVamanaPass}
              onChangeHnswBuildStage={setHnswBuildStageIndex}
            />
          </div>
        </section>

        {/* Mobile/Tablet Telemetry Strip */}
        <section className="mx-auto max-w-7xl px-4 pt-6 lg:hidden">
          <TelemetryStrip
            mode={mode}
            dataset={dataset}
            algorithm={algorithm}
            trace={activeTrace}
            recallAt10={semanticResult.exact_recall_at_10}
            currentStep={currentStep}
            matchedTokens={semanticResult.matched_tokens}
            raceResult={raceData?.race ?? null}
            filterComparison={filterData?.comparison ?? null}
            filterStrategy={filterStrategy}
            buildLabKind={buildLabKind}
            vamanaPass={vamanaPass}
            vamanaPruneDiff={vamanaPruneDiff}
            hnswBuildStage={hnswBuildStages[hnswBuildStageIndex]}
            onFocusNode={handleFocusNode}
            onSelectQuery={handleSelectQueryNode}
          />
        </section>

        {/* Section 2: Interactive 6-Algorithm Recall@10 vs. QPS Pareto Frontier */}
        <ParetoChart benchmarks={benchmarks} />

        {/* Section 3: Memory Footprint, Build Time & Architecture Breakdown */}
        <MemoryAndArchitecture benchmarks={benchmarks} />
      </main>

      <footer className="border-t border-slate-800/80 bg-[#07090D] py-6">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 font-mono text-xs text-slate-500 sm:flex-row sm:px-6 lg:px-8">
          <span>Vector Atlas v2 · HNSW / Vamana / IVF-PQ / SQ8 / Binary 1-Bit / SIMD Exact</span>
          <span>Dataset: {dataset.name}</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
