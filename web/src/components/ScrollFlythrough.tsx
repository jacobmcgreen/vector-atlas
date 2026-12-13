import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { BenchmarkSuite, SweepPoint } from '../types/contracts';
import { createSpring1D, prefersReducedMotion, stepSpring1D } from '../utils/physics';

export interface ScrollFlythroughProps {
  benchmarks: BenchmarkSuite;
  onJumpToMode: (mode: 'explore' | 'race' | 'filter_lab' | 'build_lab') => void;
}

export const MAX_ROTATE_X_DEG = 14;
export const PERSPECTIVE_PX = 1400;
const STICKY_HEADER_OFFSET_PX = 56;

export interface ChapterTransform {
  rotateX: number;
  translateZ: number;
  translateY: number;
  scale: number;
  opacity: number;
  isFocused: boolean;
}

export interface FlythroughMetrics {
  vectorCountLabel: string;
  dimLabel: string;
  datasetName: string;
  speedupMultiplier: number;
  speedupLabel: string;
  highRecallPctLabel: string;
  hnswEvalsLabel: string;
  bruteEvalsLabel: string;
  hnswQpsLabel: string;
  memoryCompressionMultiplier: number;
  memoryCompressionLabel: string;
  rawMemoryMbLabel: string;
  compressedMemoryMbLabel: string;
  sq8RecallPctLabel: string;
}

export function clampRotateX(deg: number): number {
  return Math.max(-MAX_ROTATE_X_DEG, Math.min(MAX_ROTATE_X_DEG, deg));
}

export function computeScrollProgress(
  containerTop: number,
  containerHeight: number,
  viewportHeight: number
): number {
  const scrollableDistance = containerHeight - viewportHeight;
  if (scrollableDistance <= 0) return 0;
  const raw = -containerTop / scrollableDistance;
  return Math.min(1, Math.max(0, raw));
}

export function computeChapterTransform(
  chapterIndex: number,
  progress: number,
  velocityTiltDeg = 0
): ChapterTransform {
  const clampedProgress = Math.min(1, Math.max(0, progress));
  const continuousIndex = clampedProgress * 2;
  const offset = chapterIndex - continuousIndex;
  const absOffset = Math.abs(offset);

  // When offset === 0 and velocityTiltDeg === 0, chapter rests completely flat & sharp
  const rawRotate = offset * 11 + velocityTiltDeg;
  const clampedRotate = clampRotateX(rawRotate);
  const rotateX = clampedRotate === 0 ? 0 : clampedRotate;

  const translateZ =
    offset === 0 ? 0 : offset > 0 ? -offset * 420 : offset * 210;
  const translateY = offset === 0 ? 0 : offset * 76;
  const scale = Math.max(0.84, 1 - absOffset * 0.08);
  const opacity = Math.max(0, Math.min(1, 1 - Math.pow(absOffset, 1.35) * 1.08));

  return {
    rotateX,
    translateZ,
    translateY,
    scale,
    opacity,
    isFocused: absOffset < 0.52,
  };
}

function formatMb(bytes: number): string {
  const mb = bytes / 1_000_000;
  return mb < 1 ? `${mb.toFixed(2)} MB` : `${mb.toFixed(1)} MB`;
}

function pickBestPoint(
  points: SweepPoint[],
  predicate: (p: SweepPoint) => boolean,
  score: (p: SweepPoint) => number
): SweepPoint | undefined {
  const matching = points.filter(predicate);
  if (matching.length === 0) return undefined;
  return matching.reduce((best, cur) => (score(cur) > score(best) ? cur : best));
}

export function extractFlythroughMetrics(
  benchmarks: BenchmarkSuite
): FlythroughMetrics {
  const points = benchmarks.points ?? [];
  const brute = points.find((p) => p.algorithm === 'brute_force');
  const hnswPoints = points.filter((p) => p.algorithm === 'hnsw');
  const bqPoints = points.filter((p) => p.algorithm === 'binary_quant');
  const sq8Points = points.filter((p) => p.algorithm === 'sq8');

  const peakHnsw = pickBestPoint(
    hnswPoints,
    () => true,
    (p) => p.qps
  );
  const highRecallHnsw =
    pickBestPoint(
      hnswPoints,
      (p) => p.recall_at_10 >= 0.985,
      (p) => p.qps
    ) ??
    pickBestPoint(
      hnswPoints,
      () => true,
      (p) => p.recall_at_10
    );

  const bestBq = pickBestPoint(
    bqPoints,
    () => true,
    (p) => p.recall_at_10
  );
  const bestSq8 = pickBestPoint(
    sq8Points,
    () => true,
    (p) => p.recall_at_10
  );

  const speedupMultiplier =
    brute && peakHnsw && brute.qps > 0
      ? Math.max(1, Math.round(peakHnsw.qps / brute.qps))
      : 36;

  const highRecallPct = highRecallHnsw
    ? (highRecallHnsw.recall_at_10 * 100).toFixed(1)
    : '99.5';

  const memoryCompressionMultiplier =
    brute && bestBq && bestBq.memory_bytes > 0
      ? Math.max(1, Math.round(brute.memory_bytes / bestBq.memory_bytes))
      : 25;

  return {
    vectorCountLabel: benchmarks.num_vectors.toLocaleString(),
    dimLabel: `${benchmarks.dim}D`,
    datasetName: benchmarks.dataset_name,
    speedupMultiplier,
    speedupLabel: `${speedupMultiplier}×`,
    highRecallPctLabel: `${highRecallPct}%`,
    hnswEvalsLabel: highRecallHnsw
      ? Math.round(highRecallHnsw.avg_distance_evals).toLocaleString()
      : '1,859',
    bruteEvalsLabel: brute
      ? Math.round(brute.avg_distance_evals).toLocaleString()
      : benchmarks.num_vectors.toLocaleString(),
    hnswQpsLabel: highRecallHnsw
      ? Math.round(highRecallHnsw.qps).toLocaleString()
      : '14,507',
    memoryCompressionMultiplier,
    memoryCompressionLabel: `${memoryCompressionMultiplier}×`,
    rawMemoryMbLabel: brute ? formatMb(brute.memory_bytes) : '19.6 MB',
    compressedMemoryMbLabel: bestBq ? formatMb(bestBq.memory_bytes) : '0.78 MB',
    sq8RecallPctLabel: bestSq8
      ? `${(bestSq8.recall_at_10 * 100).toFixed(0)}%`
      : '100%',
  };
}

interface ChapterSpec {
  id: string;
  indexLabel: string;
  eyebrow: string;
  title: string;
  body: string;
  heroMetric: string;
  heroMetricUnit: string;
  accentColor: string;
  accentBorder: string;
  accentGlow: string;
  ctaLabel: string;
  targetMode: 'explore' | 'race' | 'filter_lab' | 'build_lab';
  stats: Array<{ label: string; value: string }>;
}

export function ScrollFlythrough({
  benchmarks,
  onJumpToMode,
}: ScrollFlythroughProps): React.ReactElement {
  const sectionRef = useRef<HTMLElement | null>(null);
  const [reducedMotion, setReducedMotion] = useState<boolean>(() =>
    prefersReducedMotion()
  );

  // Scrubbed progress [0..1] and damped velocity tilt (deg)
  const [renderState, setRenderState] = useState<{
    progress: number;
    velocityTilt: number;
  }>({ progress: 0, velocityTilt: 0 });

  const progressSpringRef = useRef(createSpring1D(0));
  const velocityTiltSpringRef = useRef(createSpring1D(0));
  const lastScrollYRef = useRef<number>(
    typeof window !== 'undefined' ? window.scrollY : 0
  );
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = () => setReducedMotion(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  useEffect(() => {
    if (reducedMotion || typeof window === 'undefined') {
      setRenderState({ progress: 0, velocityTilt: 0 });
      return;
    }

    let lastFrameTime = performance.now();

    const updateTargetFromDom = () => {
      const el = sectionRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const targetProgress = computeScrollProgress(
        rect.top - STICKY_HEADER_OFFSET_PX,
        rect.height,
        window.innerHeight - STICKY_HEADER_OFFSET_PX
      );
      progressSpringRef.current.target = targetProgress;

      const currentScrollY = window.scrollY;
      const dy = currentScrollY - lastScrollYRef.current;
      lastScrollYRef.current = currentScrollY;
      // Only add velocity tilt while inside the active flythrough corridor
      if (targetProgress > 0 && targetProgress < 1) {
        velocityTiltSpringRef.current.target = Math.max(
          -3.5,
          Math.min(3.5, dy * 0.08)
        );
      } else {
        velocityTiltSpringRef.current.target = 0;
      }
    };

    const tick = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameTime) / 1000));
      lastFrameTime = now;

      // Decay velocity tilt target smoothly toward 0 when scroll pauses
      velocityTiltSpringRef.current.target *= Math.exp(-dt * 12);

      const nextProgress = stepSpring1D(
        progressSpringRef.current,
        dt,
        155,
        24
      );
      const nextTilt = stepSpring1D(
        velocityTiltSpringRef.current,
        dt,
        140,
        20
      );

      setRenderState((prev) => {
        if (
          Math.abs(prev.progress - nextProgress) < 0.00025 &&
          Math.abs(prev.velocityTilt - nextTilt) < 0.004 &&
          Math.abs(progressSpringRef.current.velocity) < 0.0005 &&
          Math.abs(velocityTiltSpringRef.current.velocity) < 0.01
        ) {
          return prev;
        }
        return {
          progress: Math.min(1, Math.max(0, nextProgress)),
          velocityTilt: nextTilt,
        };
      });

      const stillMoving =
        Math.abs(progressSpringRef.current.target - progressSpringRef.current.value) >
          0.0003 ||
        Math.abs(progressSpringRef.current.velocity) > 0.0005 ||
        Math.abs(velocityTiltSpringRef.current.target - velocityTiltSpringRef.current.value) >
          0.005 ||
        Math.abs(velocityTiltSpringRef.current.velocity) > 0.01;

      if (stillMoving) {
        rafRef.current = window.requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
      }
    };

    const kickLoop = () => {
      updateTargetFromDom();
      if (rafRef.current === null) {
        lastFrameTime = performance.now();
        rafRef.current = window.requestAnimationFrame(tick);
      }
    };

    // Initialize position immediately on mount
    updateTargetFromDom();
    progressSpringRef.current.value = progressSpringRef.current.target;
    progressSpringRef.current.velocity = 0;
    setRenderState({
      progress: progressSpringRef.current.value,
      velocityTilt: 0,
    });

    window.addEventListener('scroll', kickLoop, { passive: true });
    window.addEventListener('resize', kickLoop, { passive: true });

    return () => {
      window.removeEventListener('scroll', kickLoop);
      window.removeEventListener('resize', kickLoop);
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [reducedMotion]);

  const metrics = useMemo(
    () => extractFlythroughMetrics(benchmarks),
    [benchmarks]
  );

  const chapters: ChapterSpec[] = useMemo(
    () => [
      {
        id: 'highway-maps',
        indexLabel: '01',
        eyebrow: '01 / Highway Maps Over Brute Force',
        title: 'Scanning every document dies at scale.',
        body: 'Brute-force search checks every vector in memory one by one. Hierarchical navigable graphs (HNSW & Vamana) take sparse expressway shortcuts at upper layers, descending straight to the answer in O(log N) hops.',
        heroMetric: metrics.speedupLabel,
        heroMetricUnit: `FASTER AT ${metrics.highRecallPctLabel} RECALL`,
        accentColor: 'text-cyan-300',
        accentBorder: 'border-cyan-400/25',
        accentGlow: 'shadow-[0_0_60px_rgba(34,211,238,0.08)]',
        ctaLabel: 'See it hop in 3D →',
        targetMode: 'explore',
        stats: [
          { label: 'Graph Eval Budget', value: `${metrics.hnswEvalsLabel} ops` },
          { label: 'Brute-Force Scan', value: `${metrics.bruteEvalsLabel} ops` },
          { label: 'Throughput @ 99%', value: `${metrics.hnswQpsLabel} QPS` },
        ],
      },
      {
        id: 'compress-memory',
        indexLabel: '02',
        eyebrow: '02 / Compress Memory 25x',
        title: 'Raw float32 vectors burn cloud RAM.',
        body: 'Keeping 1,536-D float vectors in RAM costs millions in cluster memory. Packing vector signs into 1-bit words for ultra-fast POPCNT Hamming filtering—then rescoring the top candidates—shrinks footprint 25x while keeping precision.',
        heroMetric: metrics.memoryCompressionLabel,
        heroMetricUnit: 'SMALLER MEMORY FOOTPRINT',
        accentColor: 'text-emerald-300',
        accentBorder: 'border-emerald-400/25',
        accentGlow: 'shadow-[0_0_60px_rgba(52,211,153,0.08)]',
        ctaLabel: 'Race the 6 engines →',
        targetMode: 'race',
        stats: [
          { label: 'Raw f32 Index', value: metrics.rawMemoryMbLabel },
          { label: '1-Bit Quantized', value: metrics.compressedMemoryMbLabel },
          { label: 'SQ8 Int8 Recall', value: metrics.sq8RecallPctLabel },
        ],
      },
      {
        id: 'enterprise-filters',
        indexLabel: '03',
        eyebrow: '03 / Why Enterprise Filters Break AI',
        title: 'Security permissions strand standard indexes.',
        body: 'Apply a strict tenant or ACL filter after a graph search and the top candidates get thrown away—collapsing accuracy to 0%. Inline ACORN traversal keeps walking through disallowed bridge nodes to reach valid matches.',
        heroMetric: '0%',
        heroMetricUnit: 'NAIVE POST-FILTER COLLAPSE → INLINE RECOVERY',
        accentColor: 'text-amber-300',
        accentBorder: 'border-amber-400/25',
        accentGlow: 'shadow-[0_0_60px_rgba(245,158,11,0.08)]',
        ctaLabel: 'Trigger the failure live →',
        targetMode: 'filter_lab',
        stats: [
          { label: 'Corpus Scale', value: `${metrics.vectorCountLabel} vecs` },
          { label: 'Vector Width', value: metrics.dimLabel },
          { label: 'Bridge Strategy', value: 'Inline ACORN' },
        ],
      },
    ],
    [metrics]
  );

  const jumpToChapter = useCallback((chapterIndex: number) => {
    const el = sectionRef.current;
    if (!el || typeof window === 'undefined') return;
    const rect = el.getBoundingClientRect();
    const sectionTopDoc = window.scrollY + rect.top;
    const stageHeight = Math.max(240, window.innerHeight - STICKY_HEADER_OFFSET_PX);
    const scrollable = Math.max(0, rect.height - stageHeight);
    const targetY =
      sectionTopDoc - STICKY_HEADER_OFFSET_PX + (chapterIndex / 2) * scrollable;
    window.scrollTo({ top: targetY, behavior: 'smooth' });
  }, []);

  const activeIndex = Math.min(
    2,
    Math.max(0, Math.round(renderState.progress * 2))
  );

  // Reduced-motion fallback: flat, static, fully legible 3-chapter stack
  if (reducedMotion) {
    return (
      <section
        ref={sectionRef}
        aria-label="Vector Atlas Architectural Chapters"
        className="border-b border-slate-800/80 bg-[#080B11] px-6 py-20 sm:px-10 lg:px-14"
      >
        <div className="mx-auto max-w-6xl space-y-10">
          <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-slate-800 pb-4">
            <span className="font-mono text-[11px] tracking-[0.18em] text-slate-400 uppercase">
              ARCHITECTURE BRIEF · {metrics.vectorCountLabel} VECTORS ·{' '}
              {metrics.datasetName}
            </span>
            <span className="font-mono text-[11px] tracking-[0.16em] text-slate-500 uppercase">
              STATIC ACCESSIBLE LAYOUT
            </span>
          </div>

          <div className="grid gap-8">
            {chapters.map((ch) => (
              <article
                key={ch.id}
                className={`rounded-2xl border ${ch.accentBorder} bg-[#0D1119] p-8 sm:p-10`}
              >
                <div className="grid gap-8 lg:grid-cols-[1.35fr_0.9fr] lg:items-center">
                  <div>
                    <p className="font-mono text-xs tracking-[0.16em] text-slate-400 uppercase">
                      {ch.eyebrow}
                    </p>
                    <h2
                      className="mt-3 text-3xl font-semibold tracking-tight text-slate-50 sm:text-4xl"
                      style={{
                        fontFamily:
                          '"Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif',
                      }}
                    >
                      {ch.title}
                    </h2>
                    <p className="mt-4 max-w-2xl text-base leading-relaxed text-slate-300">
                      {ch.body}
                    </p>
                    <div className="mt-7">
                      <button
                        type="button"
                        onClick={() => onJumpToMode(ch.targetMode)}
                        className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-slate-600/60 bg-slate-900/90 px-5 py-2.5 text-sm font-medium text-slate-100 transition hover:border-slate-400 hover:bg-slate-800"
                      >
                        {ch.ctaLabel}
                      </button>
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800/90 bg-[#070A10] p-6">
                    <div
                      className={`font-mono text-5xl font-semibold tracking-tight tabular-nums sm:text-6xl ${ch.accentColor}`}
                    >
                      {ch.heroMetric}
                    </div>
                    <div className="mt-2 font-mono text-[11px] tracking-[0.16em] text-slate-400 uppercase">
                      {ch.heroMetricUnit}
                    </div>
                    <dl className="mt-6 grid grid-cols-3 gap-3 border-t border-slate-800/80 pt-4">
                      {ch.stats.map((st) => (
                        <div key={st.label}>
                          <dt className="font-mono text-[10px] tracking-wider text-slate-500 uppercase">
                            {st.label}
                          </dt>
                          <dd className="mt-1 font-mono text-xs font-medium text-slate-200 tabular-nums">
                            {st.value}
                          </dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                </div>
              </article>
            ))}
          </div>
        </div>
      </section>
    );
  }

  return (
    <section
      ref={sectionRef}
      aria-label="Vector Atlas 3D Scroll Flythrough"
      className="relative h-[270vh] w-full border-b border-slate-800/80 bg-[#07090E]"
    >
      {/* Sticky 3D Perspective Stage */}
      <div
        className="sticky top-[56px] flex h-[calc(100svh-56px)] w-full flex-col justify-between overflow-hidden px-5 py-6 sm:px-10 sm:py-8 lg:px-14"
        style={{
          perspective: `${PERSPECTIVE_PX}px`,
          perspectiveOrigin: '50% 44%',
        }}
      >
        {/* Subtle depth corridor grid rails scrubbed by scroll */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 overflow-hidden"
        >
          <div
            className="absolute inset-x-[8%] top-[18%] bottom-[16%] rounded-3xl border border-slate-700/20"
            style={{
              transform: `translateZ(${-320 + renderState.progress * 260}px) rotateX(${clampRotateX(
                (0.5 - renderState.progress) * 10
              ).toFixed(2)}deg)`,
              boxShadow: 'inset 0 0 120px rgba(34, 211, 238, 0.03)',
            }}
          />
          <div
            className="absolute inset-x-[16%] top-[24%] bottom-[22%] rounded-3xl border border-slate-700/12"
            style={{
              transform: `translateZ(${-580 + renderState.progress * 380}px) rotateX(${clampRotateX(
                (0.5 - renderState.progress) * 10
              ).toFixed(2)}deg)`,
            }}
          />
        </div>

        {/* Top Chapter Navigation & Live Benchmark Provenance */}
        <div className="relative z-20 mx-auto flex w-full max-w-6xl items-center justify-between gap-4 border-b border-slate-800/80 pb-3.5">
          <div className="font-mono text-[11px] tracking-[0.18em] text-slate-400 uppercase">
            ACT II · 3D BENCHMARK FLYTHROUGH · {metrics.vectorCountLabel}{' '}
            VECTORS ({metrics.dimLabel})
          </div>

          <nav
            aria-label="Flythrough Chapters"
            className="flex items-center gap-2 font-mono text-[11px]"
          >
            {chapters.map((ch, idx) => {
              const active = idx === activeIndex;
              return (
                <button
                  key={ch.id}
                  type="button"
                  onClick={() => jumpToChapter(idx)}
                  aria-current={active ? 'step' : undefined}
                  className={`cursor-pointer rounded-full border px-3 py-1 tracking-wider transition ${
                    active
                      ? 'border-cyan-400/50 bg-cyan-400/15 text-cyan-200'
                      : 'border-slate-800 bg-slate-900/50 text-slate-500 hover:border-slate-700 hover:text-slate-300'
                  }`}
                >
                  {ch.indexLabel}
                </button>
              );
            })}
          </nav>
        </div>

        {/* 3D Planes Container */}
        <div
          className="relative z-10 mx-auto flex w-full max-w-6xl flex-1 items-center justify-center"
          style={{ transformStyle: 'preserve-3d' }}
        >
          {chapters.map((ch, idx) => {
            const xform = computeChapterTransform(
              idx,
              renderState.progress,
              renderState.velocityTilt
            );

            return (
              <article
                key={ch.id}
                aria-hidden={!xform.isFocused}
                style={{
                  transform: `translate3d(0, ${xform.translateY.toFixed(
                    2
                  )}px, ${xform.translateZ.toFixed(
                    2
                  )}px) rotateX(${xform.rotateX.toFixed(
                    3
                  )}deg) scale(${xform.scale.toFixed(4)})`,
                  opacity: xform.opacity,
                  pointerEvents: xform.isFocused ? 'auto' : 'none',
                  transformOrigin: '50% 50%',
                  willChange: 'transform, opacity',
                }}
                className={`absolute inset-x-0 mx-auto w-full rounded-2xl border ${ch.accentBorder} bg-[#0B0F18]/92 p-5 backdrop-blur-md sm:p-10 ${ch.accentGlow}`}
              >
                <div className="grid gap-8 lg:grid-cols-[1.35fr_0.92fr] lg:items-center">
                  <div>
                    <p className="font-mono text-xs tracking-[0.18em] text-slate-400 uppercase">
                      {ch.eyebrow}
                    </p>

                    <h2
                      className="mt-3.5 text-[clamp(1.85rem,4vw,3.35rem)] leading-[1.04] font-semibold tracking-[-0.03em] text-slate-50"
                      style={{
                        fontFamily:
                          '"Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif',
                      }}
                    >
                      {ch.title}
                    </h2>

                    <p className="mt-4 max-w-2xl text-sm leading-relaxed text-slate-300/95 sm:text-base sm:leading-relaxed">
                      {ch.body}
                    </p>

                    <div className="mt-7 flex flex-wrap items-center gap-4">
                      <button
                        type="button"
                        tabIndex={xform.isFocused ? 0 : -1}
                        onClick={() => onJumpToMode(ch.targetMode)}
                        className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-slate-300/25 bg-slate-100 px-5 py-2.5 text-sm font-semibold tracking-tight text-slate-950 transition hover:bg-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-300"
                      >
                        {ch.ctaLabel}
                      </button>

                      <span className="font-mono text-[11px] tracking-wider text-slate-500">
                        tilt {xform.rotateX.toFixed(1)}° · z{' '}
                        {Math.round(xform.translateZ)}px
                      </span>
                    </div>
                  </div>

                  {/* Live Tabular Benchmark Callout Panel */}
                  <div className="rounded-xl border border-slate-800/90 bg-[#070A10]/95 p-6 sm:p-7">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="font-mono text-[10px] tracking-[0.18em] text-slate-500 uppercase">
                        LIVE BENCHMARK TELEMETRY
                      </span>
                      <span className="font-mono text-[10px] text-slate-500">
                        {metrics.datasetName}
                      </span>
                    </div>

                    <div
                      className={`mt-4 font-mono text-5xl font-semibold tracking-tight tabular-nums sm:text-6xl lg:text-7xl ${ch.accentColor}`}
                    >
                      {ch.heroMetric}
                    </div>

                    <div className="mt-2 font-mono text-[11px] tracking-[0.15em] text-slate-300/85 uppercase">
                      {ch.heroMetricUnit}
                    </div>

                    <dl className="mt-6 grid grid-cols-3 gap-3 border-t border-slate-800/80 pt-4">
                      {ch.stats.map((st) => (
                        <div key={st.label}>
                          <dt className="font-mono text-[10px] tracking-wider text-slate-500 uppercase">
                            {st.label}
                          </dt>
                          <dd className="mt-1 font-mono text-xs font-medium text-slate-100 tabular-nums sm:text-sm">
                            {st.value}
                          </dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                </div>
              </article>
            );
          })}
        </div>

        {/* Bottom Scrub Progress Bar */}
        <div className="relative z-20 mx-auto flex w-full max-w-6xl items-center justify-between gap-4 border-t border-slate-800/70 pt-3.5">
          <div className="flex items-center gap-3">
            <span className="font-mono text-[10px] tracking-[0.18em] text-slate-500 uppercase">
              FLYTHROUGH DEPTH
            </span>
            <div className="h-1 w-36 overflow-hidden rounded-full bg-slate-800 sm:w-52">
              <div
                className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-emerald-400 to-amber-400"
                style={{
                  width: `${Math.round(renderState.progress * 100)}%`,
                }}
              />
            </div>
          </div>

          <span className="font-mono text-[10px] tracking-[0.16em] text-slate-500 tabular-nums uppercase">
            CHAPTER 0{activeIndex + 1} / 03
          </span>
        </div>
      </div>
    </section>
  );
}
