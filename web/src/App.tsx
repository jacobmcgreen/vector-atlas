import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnnEngineAdapter } from './engine/annEngine';
import {
  ALGORITHM_CONFIGS,
  type AlgorithmId,
  type BenchmarkSuite,
  type Dataset3D,
  type EngineMode,
} from './types/contracts';
import { HnswExplorerCanvas } from './components/HnswExplorerCanvas';
import { ControlDock } from './components/ControlDock';
import { TelemetryStrip } from './components/TelemetryStrip';
import { HopTimeline } from './components/HopTimeline';
import { ParetoChart } from './components/ParetoChart';
import { MemoryAndArchitecture } from './components/MemoryAndArchitecture';
import { prefersReducedMotion } from './utils/physics';
import { Cpu, Sliders, Compass } from 'lucide-react';

const SESSION_REVEAL_KEY = 'va_intro_seen';

export function App(): React.ReactElement {
  const engineRef = useRef<AnnEngineAdapter | null>(null);
  if (!engineRef.current) {
    engineRef.current = new AnnEngineAdapter();
  }

  const [dataset, setDataset] = useState<Dataset3D>(() => engineRef.current!.getDataset());
  const [benchmarks, setBenchmarks] = useState<BenchmarkSuite>(() =>
    engineRef.current!.getBenchmarks()
  );
  const [engineMode, setEngineMode] = useState<EngineMode>(() =>
    engineRef.current!.getMode()
  );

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
        // ignore storage errors in restricted contexts
      }
    }, 850);
    return () => window.clearTimeout(timer);
  }, [shouldRevealIntro]);

  const hasUserInteractedRef = useRef(false);

  // Hydrate /data/dataset-3d.json, /data/benchmarks.json, and WASM module if present
  useEffect(() => {
    let active = true;
    engineRef.current!.init().then((res) => {
      if (!active) return;
      const loadedDs = engineRef.current!.getDataset();
      setDataset(loadedDs);
      setBenchmarks(engineRef.current!.getBenchmarks());
      setEngineMode(res.mode);
      if (!hasUserInteractedRef.current) {
        const preferredWords = ['science', 'computer', 'galaxy', 'music', 'nebula'];
        for (const word of preferredWords) {
          const idx = loadedDs.labels.indexOf(word);
          if (idx >= 0) {
            setQueryId(idx);
            break;
          }
        }
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const [algorithm, setAlgorithm] = useState<AlgorithmId>('hnsw');
  const [paramValue, setParamValue] = useState<number>(ALGORITHM_CONFIGS.hnsw.defaultParam);
  const [queryId, setQueryId] = useState<number>(() => {
    const idx = engineRef.current!.getDataset().labels.indexOf('nebula');
    return idx >= 0 ? idx : 12;
  });
  const [visibleLayers, setVisibleLayers] = useState<boolean[]>([true, true, true, true]);
  const [mobileControlsOpen, setMobileControlsOpen] = useState(false);

  const activeTopology = useMemo(() => {
    return engineRef.current!.getTopologyForAlgorithm(algorithm);
  }, [dataset, engineMode, algorithm]);

  const trace = useMemo(() => {
    return engineRef.current!.searchWithTrace(algorithm, queryId, paramValue, 10);
  }, [dataset, engineMode, algorithm, queryId, paramValue]);

  const recallAt10 = useMemo(() => {
    return engineRef.current!.computeRecallForQuery(queryId, trace.results, 10);
  }, [dataset, engineMode, queryId, trace.results]);

  // Start at rest showing the full trace; animate once when user triggers a new query or Play
  const [currentStep, setCurrentStep] = useState<number>(() =>
    Math.max(0, trace.steps.length - 1)
  );
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [focusTrigger, setFocusTrigger] = useState<{ id: number; seq: number } | null>(
    null
  );

  // Keep initial view at final step until user interacts, or clamp if trace shrinks
  useEffect(() => {
    const maxIdx = Math.max(0, trace.steps.length - 1);
    if (!hasUserInteractedRef.current) {
      setCurrentStep(maxIdx);
    } else {
      setCurrentStep((prev) => Math.min(prev, maxIdx));
    }
  }, [trace.steps.length]);

  // Single-run playback timer (stops at end — never loops)
  useEffect(() => {
    if (!isPlaying) return;
    if (prefersReducedMotion()) {
      setCurrentStep(Math.max(0, trace.steps.length - 1));
      setIsPlaying(false);
      return;
    }

    const maxIdx = Math.max(0, trace.steps.length - 1);
    if (currentStep >= maxIdx) {
      setIsPlaying(false);
      return;
    }

    const stepStride = Math.max(1, Math.ceil(trace.steps.length / 75));
    const intervalMs = Math.max(
      32,
      Math.min(220, Math.round(2600 / Math.max(1, trace.steps.length / stepStride)))
    );
    const id = window.setTimeout(() => {
      setCurrentStep((s) => {
        const next = Math.min(maxIdx, s + stepStride);
        if (next >= maxIdx) setIsPlaying(false);
        return next;
      });
    }, intervalMs);

    return () => window.clearTimeout(id);
  }, [isPlaying, currentStep, trace.steps.length]);

  const triggerSingleTraceRun = useCallback(() => {
    if (prefersReducedMotion()) {
      setIsPlaying(false);
      return;
    }
    setCurrentStep(0);
    setIsPlaying(true);
  }, []);

  const handleSelectQuery = useCallback(
    (nodeId: number) => {
      hasUserInteractedRef.current = true;
      setQueryId(nodeId);
      setFocusTrigger((prev) => ({ id: nodeId, seq: (prev?.seq ?? 0) + 1 }));
      triggerSingleTraceRun();
    },
    [triggerSingleTraceRun]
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
    const maxIdx = Math.max(0, trace.steps.length - 1);
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    if (currentStep >= maxIdx) {
      setCurrentStep(0);
    }
    setIsPlaying(true);
  }, [isPlaying, currentStep, trace.steps.length]);

  const handleResetTimeline = useCallback(() => {
    hasUserInteractedRef.current = true;
    setIsPlaying(false);
    setCurrentStep(0);
  }, []);

  const handleFocusNode = useCallback((nodeId: number) => {
    setFocusTrigger((prev) => ({ id: nodeId, seq: (prev?.seq ?? 0) + 1 }));
  }, []);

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
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-400/40 bg-sky-500/15 text-sky-400">
              <Compass className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-slate-100">
                  Vector Atlas
                </span>
                <span className="hidden rounded border border-slate-700/70 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 sm:inline-block">
                  {dataset.count.toLocaleString()} vecs · {dataset.dim}d · {dataset.metric}
                </span>
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-4 text-xs font-medium text-slate-300">
            <a href="#explorer" className="hidden transition hover:text-sky-300 sm:inline">
              3D Explorer
            </a>
            <a href="#benchmarks" className="transition hover:text-sky-300">
              Recall vs QPS
            </a>
            <a href="#architecture" className="hidden transition hover:text-sky-300 sm:inline">
              Architecture
            </a>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[10px] ${
                engineMode === 'wasm'
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : 'border-sky-500/35 bg-sky-500/10 text-sky-300'
              }`}
            >
              <Cpu className="h-3 w-3" />
              {engineMode === 'wasm' ? 'Rust WASM' : 'TS Engine'}
            </span>
          </nav>
        </div>
      </header>

      {/* Hero Section: Full-Bleed 3D Hierarchical Graph Explorer */}
      <main id="explorer">
        <section className="relative h-[680px] w-full overflow-hidden border-b border-slate-800/80 lg:h-[calc(100vh-56px)] lg:min-h-[660px]">
          <HnswExplorerCanvas
            dataset={dataset}
            topology={activeTopology}
            trace={trace}
            algorithm={algorithm}
            queryId={queryId}
            currentStep={currentStep}
            visibleLayers={visibleLayers}
            onSelectNode={handleSelectQuery}
            focusNodeTrigger={focusTrigger}
          />

          {/* Mobile Control Toggle */}
          <button
            type="button"
            onClick={() => setMobileControlsOpen((o) => !o)}
            className="absolute left-3 top-3 z-30 inline-flex items-center gap-1.5 rounded-lg border border-slate-700/70 bg-[#10141E]/90 px-3 py-1.5 font-mono text-xs text-slate-200 backdrop-blur-md lg:hidden"
          >
            <Sliders className="h-3.5 w-3.5 text-sky-400" />
            {mobileControlsOpen ? 'Hide Controls' : 'Query & Index'}
          </button>

          {/* Desktop Left Control Dock & Mobile Drawer */}
          <div
            className={`pointer-events-none absolute left-3 top-14 z-20 max-h-[calc(100%-150px)] overflow-y-auto lg:top-4 lg:block ${
              mobileControlsOpen ? 'block w-[calc(100%-24px)] max-w-sm' : 'hidden'
            }`}
          >
            <ControlDock
              dataset={dataset}
              algorithm={algorithm}
              paramValue={paramValue}
              queryId={queryId}
              visibleLayers={visibleLayers}
              onChangeAlgorithm={handleChangeAlgorithm}
              onChangeParam={handleChangeParam}
              onSelectQuery={handleSelectQuery}
              onToggleLayer={handleToggleLayer}
            />
          </div>

          {/* Desktop Right Live Telemetry Strip */}
          <div className="pointer-events-none absolute right-3 top-4 z-20 hidden max-h-[calc(100%-135px)] overflow-y-auto lg:block">
            <TelemetryStrip
              dataset={dataset}
              trace={trace}
              recallAt10={recallAt10}
              currentStep={currentStep}
              onFocusNode={handleFocusNode}
              onSelectQuery={handleSelectQuery}
            />
          </div>

          {/* Bottom Hop Timeline Scrubber */}
          <div className="pointer-events-none absolute bottom-3 left-3 right-3 z-20">
            <HopTimeline
              dataset={dataset}
              trace={trace}
              currentStep={currentStep}
              isPlaying={isPlaying}
              onStepChange={handleStepChange}
              onTogglePlay={handleTogglePlay}
              onReset={handleResetTimeline}
            />
          </div>
        </section>

        {/* Mobile/Tablet Telemetry Strip (stacked cleanly below canvas on narrow screens) */}
        <section className="mx-auto max-w-7xl px-4 pt-6 lg:hidden">
          <TelemetryStrip
            dataset={dataset}
            trace={trace}
            recallAt10={recallAt10}
            currentStep={currentStep}
            onFocusNode={handleFocusNode}
            onSelectQuery={handleSelectQuery}
          />
        </section>

        {/* Section 2: Interactive Recall@10 vs. QPS Pareto Frontier */}
        <ParetoChart benchmarks={benchmarks} />

        {/* Section 3: Memory Footprint, Build Time & Architecture Breakdown */}
        <MemoryAndArchitecture benchmarks={benchmarks} />
      </main>

      <footer className="border-t border-slate-800/80 bg-[#07090D] py-6">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 font-mono text-xs text-slate-500 sm:flex-row sm:px-6 lg:px-8">
          <span>Vector Atlas · HNSW / Vamana / IVF-PQ / SIMD Exact</span>
          <span>Dataset: {dataset.name}</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
