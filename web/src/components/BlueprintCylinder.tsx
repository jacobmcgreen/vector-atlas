import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ALGORITHM_CONFIGS, type AlgorithmId } from '../types/contracts';
import { BLUEPRINTS, type EnterpriseBlueprint } from '../data/blueprints';
import { formatCompactCount, type EnterpriseWorkload } from '../utils/costModel';
import { prefersReducedMotion } from '../utils/physics';
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Layers,
  Sparkles,
} from 'lucide-react';

export interface BlueprintCylinderProps {
  activeBlueprintId?: string;
  onSelectBlueprint: (blueprint: {
    id: string;
    title: string;
    workload: EnterpriseWorkload;
    sampleQuery: string;
    recommendedMode: 'explore' | 'race' | 'filter_lab' | 'build_lab';
    recommendedAlgo: AlgorithmId;
    filterCategory?: number;
  }) => void;
}

const CARD_COUNT = BLUEPRINTS.length; // 6
const STEP_DEG = 360 / CARD_COUNT; // 60deg

function normalizeAngleDeg(deg: number): number {
  let a = ((deg + 180) % 360 + 360) % 360 - 180;
  if (a === -180) a = 180;
  return a;
}

function indexFromAngle(thetaDeg: number): number {
  const raw = Math.round(-thetaDeg / STEP_DEG);
  return ((raw % CARD_COUNT) + CARD_COUNT) % CARD_COUNT;
}

function shortestTargetForIndex(currentTheta: number, targetIdx: number): number {
  const baseTarget = -targetIdx * STEP_DEG;
  const delta = normalizeAngleDeg(baseTarget - currentTheta);
  return currentTheta + delta;
}

export const BlueprintCylinder: React.FC<BlueprintCylinderProps> = ({
  activeBlueprintId,
  onSelectBlueprint,
}) => {
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => prefersReducedMotion());
  const [isNarrow, setIsNarrow] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 640 : false
  );
  const [stageWidth, setStageWidth] = useState<number>(1024);
  const [frontIndex, setFrontIndex] = useState<number>(() => {
    if (!activeBlueprintId) return 0;
    const found = BLUEPRINTS.findIndex((b) => b.id === activeBlueprintId);
    return found >= 0 ? found : 0;
  });

  const stageRef = useRef<HTMLDivElement | null>(null);
  const rotorRef = useRef<HTMLDivElement | null>(null);
  const cardRefs = useRef<(HTMLDivElement | null)[]>([]);

  // Physics state kept in refs for locked 60fps rAF updates without React re-renders
  const physRef = useRef({
    theta: -frontIndex * STEP_DEG,
    omega: 0, // deg/s
    targetTheta: -frontIndex * STEP_DEG,
    phase: 'idle' as 'idle' | 'drag' | 'inertia' | 'snap',
    rafId: 0,
    lastTime: 0,
    isDragging: false,
    startX: 0,
    lastX: 0,
    lastMoveTime: 0,
    totalDragPx: 0,
    activePointerId: -1,
  });

  // Listen to prefers-reduced-motion and viewport width dynamically
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
    const narrowQuery = window.matchMedia('(max-width: 639px)');

    const updateMotion = () => setReducedMotion(motionQuery.matches);
    const updateNarrow = () => setIsNarrow(narrowQuery.matches);

    updateMotion();
    updateNarrow();

    motionQuery.addEventListener?.('change', updateMotion);
    narrowQuery.addEventListener?.('change', updateNarrow);

    return () => {
      motionQuery.removeEventListener?.('change', updateMotion);
      narrowQuery.removeEventListener?.('change', updateNarrow);
    };
  }, []);

  // Track stage width for responsive 3D cylinder radius
  useEffect(() => {
    const el = stageRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          setStageWidth(entry.contentRect.width);
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const radiusPx = useMemo(
    () => Math.round(Math.max(290, Math.min(430, stageWidth * 0.36))),
    [stageWidth]
  );

  // Imperatively paint 3D transforms & depth cues at 60fps
  const applyTransforms = useCallback(
    (thetaDeg: number) => {
      if (rotorRef.current) {
        rotorRef.current.style.transform = `translateZ(${-radiusPx}px) rotateY(${thetaDeg.toFixed(
          3
        )}deg)`;
      }

      for (let i = 0; i < CARD_COUNT; i++) {
        const card = cardRefs.current[i];
        if (!card) continue;
        const baseAngle = i * STEP_DEG;
        const rel = normalizeAngleDeg(baseAngle + thetaDeg);
        const rad = (rel * Math.PI) / 180;
        const cos = Math.cos(rad); // 1 at front, 0 at ±90°, -1 at back

        const scale = 0.82 + 0.22 * Math.max(0, cos);
        const opacity =
          cos >= 0
            ? 0.42 + 0.58 * Math.pow(cos, 0.75)
            : Math.max(0.12, 0.42 + 0.3 * cos);
        const blurPx = cos < 0.15 ? Math.min(2.2, (0.15 - cos) * 2.2) : 0;
        const zOrder = Math.round((cos + 1) * 50);

        card.style.transform = `rotateY(${baseAngle}deg) translateZ(${radiusPx}px) scale(${scale.toFixed(
          4
        )})`;
        card.style.opacity = opacity.toFixed(3);
        card.style.filter = blurPx > 0.05 ? `blur(${blurPx.toFixed(2)}px)` : 'none';
        card.style.zIndex = String(zOrder);
      }

      const nearest = indexFromAngle(thetaDeg);
      setFrontIndex((prev) => (prev === nearest ? prev : nearest));
    },
    [radiusPx]
  );

  // Sync transforms when radius changes or on mount
  useEffect(() => {
    if (reducedMotion || isNarrow) return;
    applyTransforms(physRef.current.theta);
  }, [applyTransforms, reducedMotion, isNarrow]);

  // Physics animation loop (friction inertia + Hooke's law spring-damped snap)
  const startLoop = useCallback(() => {
    const phys = physRef.current;
    if (phys.rafId) return;
    phys.lastTime = performance.now();

    const tick = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - phys.lastTime) / 1000));
      phys.lastTime = now;

      if (phys.phase === 'inertia') {
        phys.theta += phys.omega * dt;
        // Viscous rotational friction
        phys.omega *= Math.exp(-4.4 * dt);

        if (Math.abs(phys.omega) < 32) {
          // Hand off velocity seamlessly into spring-damped snap to nearest 60° detent
          const nudge = Math.abs(phys.omega) > 10 ? Math.sign(phys.omega) * 8 : 0;
          phys.targetTheta = Math.round((phys.theta + nudge) / STEP_DEG) * STEP_DEG;
          phys.phase = 'snap';
        }
        applyTransforms(phys.theta);
        phys.rafId = window.requestAnimationFrame(tick);
        return;
      }

      if (phys.phase === 'snap') {
        const stiffness = 195;
        const damping = 24;
        const displacement = phys.targetTheta - phys.theta;
        const force = displacement * stiffness;
        const damper = -phys.omega * damping;
        phys.omega += (force + damper) * dt;
        phys.theta += phys.omega * dt;

        applyTransforms(phys.theta);

        if (Math.abs(displacement) < 0.06 && Math.abs(phys.omega) < 0.35) {
          phys.theta = phys.targetTheta;
          phys.omega = 0;
          phys.phase = 'idle';
          phys.rafId = 0;
          applyTransforms(phys.theta);
          return;
        }
        phys.rafId = window.requestAnimationFrame(tick);
        return;
      }

      phys.rafId = 0;
    };

    phys.rafId = window.requestAnimationFrame(tick);
  }, [applyTransforms]);

  useEffect(() => {
    return () => {
      if (physRef.current.rafId) {
        window.cancelAnimationFrame(physRef.current.rafId);
      }
    };
  }, []);

  const snapToIndex = useCallback(
    (idx: number) => {
      const normalized = ((idx % CARD_COUNT) + CARD_COUNT) % CARD_COUNT;
      if (reducedMotion || isNarrow) {
        setFrontIndex(normalized);
        return;
      }
      const phys = physRef.current;
      phys.targetTheta = shortestTargetForIndex(phys.theta, normalized);
      phys.phase = 'snap';
      startLoop();
    },
    [isNarrow, reducedMotion, startLoop]
  );

  const spinBy = useCallback(
    (deltaCards: number) => {
      if (reducedMotion || isNarrow) {
        setFrontIndex((prev) => ((prev + deltaCards) % CARD_COUNT + CARD_COUNT) % CARD_COUNT);
        return;
      }
      const phys = physRef.current;
      const baseTheta =
        phys.phase === 'snap' ? phys.targetTheta : Math.round(phys.theta / STEP_DEG) * STEP_DEG;
      phys.targetTheta = baseTheta - deltaCards * STEP_DEG;
      phys.phase = 'snap';
      startLoop();
    },
    [isNarrow, reducedMotion, startLoop]
  );

  // If external activeBlueprintId changes, rotate smoothly to match it
  useEffect(() => {
    if (!activeBlueprintId) return;
    const idx = BLUEPRINTS.findIndex((b) => b.id === activeBlueprintId);
    if (idx >= 0 && idx !== indexFromAngle(physRef.current.theta)) {
      snapToIndex(idx);
    }
  }, [activeBlueprintId, snapToIndex]);

  const emitSelection = useCallback(
    (bp: EnterpriseBlueprint) => {
      onSelectBlueprint({
        id: bp.id,
        title: bp.title,
        workload: bp.workload,
        sampleQuery: bp.sampleQuery,
        recommendedMode: bp.recommendedMode,
        recommendedAlgo: bp.recommendedAlgo,
        filterCategory: bp.filterCategory,
      });
    },
    [onSelectBlueprint]
  );

  // Pointer/Touch drag handlers
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (reducedMotion || isNarrow) return;
    // Let buttons handle their own clicks cleanly without hijacking
    if ((e.target as HTMLElement).closest('button')) return;

    const phys = physRef.current;
    if (phys.rafId) {
      window.cancelAnimationFrame(phys.rafId);
      phys.rafId = 0;
    }
    phys.isDragging = true;
    phys.phase = 'drag';
    phys.activePointerId = e.pointerId;
    phys.startX = e.clientX;
    phys.lastX = e.clientX;
    phys.lastMoveTime = performance.now();
    phys.totalDragPx = 0;
    phys.omega = 0;
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const phys = physRef.current;
    if (!phys.isDragging || e.pointerId !== phys.activePointerId) return;

    const now = performance.now();
    const dx = e.clientX - phys.lastX;
    const dt = Math.max(0.004, (now - phys.lastMoveTime) / 1000);
    phys.totalDragPx += Math.abs(dx);

    const degPerPx = 0.24;
    const deltaDeg = dx * degPerPx;
    phys.theta += deltaDeg;

    const instOmega = deltaDeg / dt;
    // Exponential moving average for smooth flick velocity
    phys.omega = phys.omega * 0.55 + Math.max(-520, Math.min(520, instOmega)) * 0.45;
    phys.lastX = e.clientX;
    phys.lastMoveTime = now;

    applyTransforms(phys.theta);
  };

  const endDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    const phys = physRef.current;
    if (!phys.isDragging || e.pointerId !== phys.activePointerId) return;
    phys.isDragging = false;
    e.currentTarget.releasePointerCapture?.(e.pointerId);

    const staleMs = performance.now() - phys.lastMoveTime;
    if (staleMs > 90) {
      phys.omega *= 0.2;
    }

    if (Math.abs(phys.omega) > 45 && phys.totalDragPx >= 10) {
      phys.phase = 'inertia';
    } else {
      phys.targetTheta = Math.round(phys.theta / STEP_DEG) * STEP_DEG;
      phys.phase = 'snap';
    }
    startLoop();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      spinBy(1);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      spinBy(-1);
    }
  };

  const activeFrontBlueprint = BLUEPRINTS[frontIndex];
  const useFallbackDeck = reducedMotion || isNarrow;

  return (
    <section
      id="enterprise-blueprints"
      aria-label="Enterprise Vector Architecture Blueprints"
      className="mx-auto max-w-7xl border-t border-slate-800/70 px-4 py-16 sm:px-6 lg:px-8"
    >
      {/* Header */}
      <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <div className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-amber-400">
            <Layers className="h-3.5 w-3.5" />
            Act 5 · Production Architecture Blueprints
          </div>
          <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-100 sm:text-3xl">
            Six Real-World Vector Systems
          </h2>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-400">
            {useFallbackDeck
              ? 'Select a production blueprint to populate the 3D Explorer and Enterprise Cloud Simulator.'
              : 'Drag the 3D cylinder, use arrow keys, or step through blueprints to inspect and load each architecture straight into the live lab.'}
          </p>
        </div>

        {/* Step Controls */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => spinBy(-1)}
            aria-label="Previous blueprint"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900/80 text-slate-200 transition hover:border-slate-500 hover:bg-slate-800"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span className="min-w-[4.5rem] text-center font-mono text-xs text-slate-400 tabular-nums">
            {frontIndex + 1} / {CARD_COUNT}
          </span>
          <button
            type="button"
            onClick={() => spinBy(1)}
            aria-label="Next blueprint"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900/80 text-slate-200 transition hover:border-slate-500 hover:bg-slate-800"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Reduced-motion OR narrow (<640px) horizontal snap/grid fallback */}
      {useFallbackDeck ? (
        <div className="flex snap-x snap-mandatory gap-4 overflow-x-auto pb-4 sm:grid sm:grid-cols-2 sm:overflow-visible sm:pb-0 lg:grid-cols-3">
          {BLUEPRINTS.map((bp, idx) => {
            const algoCfg = ALGORITHM_CONFIGS[bp.recommendedAlgo];
            const isSelected = activeBlueprintId === bp.id;
            const isFocused = idx === frontIndex;
            return (
              <div
                key={bp.id}
                className={`w-[84vw] shrink-0 snap-center rounded-2xl border p-5 transition sm:w-auto ${
                  isSelected || isFocused
                    ? 'border-cyan-500/50 bg-[#101624]'
                    : 'border-slate-800 bg-[#0D111A]'
                }`}
              >
                <BlueprintCardBody
                  bp={bp}
                  algoColor={algoCfg.color}
                  algoLabel={algoCfg.shortLabel}
                  isSelected={isSelected}
                  isFront={true}
                  onAction={() => {
                    setFrontIndex(idx);
                    emitSelection(bp);
                  }}
                />
              </div>
            );
          })}
        </div>
      ) : (
        /* Effect #9: Tilted 3D Cylinder Carousel */
        <div
          ref={stageRef}
          tabIndex={0}
          onKeyDown={handleKeyDown}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          aria-roledescription="3D cylinder carousel"
          className="relative h-[430px] w-full cursor-grab select-none overflow-hidden rounded-2xl border border-slate-800/80 bg-[radial-gradient(ellipse_at_center,_rgba(34,211,238,0.08)_0%,_rgba(9,11,16,0.96)_68%)] outline-none focus-visible:ring-2 focus-visible:ring-cyan-400/60 active:cursor-grabbing"
          style={{
            perspective: '1250px',
            touchAction: 'pan-y',
          }}
        >
          {/* Tilted Cylinder Axis (-6deg X tilt) */}
          <div
            className="relative flex h-full w-full items-center justify-center"
            style={{
              transformStyle: 'preserve-3d',
              transform: 'rotateX(-6deg)',
            }}
          >
            {/* Spinning Cylinder Rotor */}
            <div
              ref={rotorRef}
              className="relative flex items-center justify-center"
              style={{
                width: '332px',
                height: '330px',
                transformStyle: 'preserve-3d',
                willChange: 'transform',
              }}
            >
              {BLUEPRINTS.map((bp, i) => {
                const algoCfg = ALGORITHM_CONFIGS[bp.recommendedAlgo];
                const isFront = i === frontIndex;
                const isSelected = activeBlueprintId === bp.id;
                return (
                  <div
                    key={bp.id}
                    ref={(el) => {
                      cardRefs.current[i] = el;
                    }}
                    onClick={() => {
                      if (physRef.current.totalDragPx >= 8) return;
                      if (!isFront) {
                        snapToIndex(i);
                      } else {
                        emitSelection(bp);
                      }
                    }}
                    className={`absolute inset-0 rounded-2xl border p-5 shadow-2xl ${
                      isFront
                        ? 'border-cyan-400/50 bg-[#0F1522]/95 shadow-cyan-950/40'
                        : 'border-slate-700/60 bg-[#0B0F18]/90 hover:border-slate-600'
                    }`}
                    style={{
                      transformStyle: 'preserve-3d',
                      willChange: 'transform, opacity, filter',
                    }}
                  >
                    <BlueprintCardBody
                      bp={bp}
                      algoColor={algoCfg.color}
                      algoLabel={algoCfg.shortLabel}
                      isSelected={isSelected}
                      isFront={isFront}
                      onAction={() => {
                        if (!isFront) {
                          snapToIndex(i);
                        } else {
                          emitSelection(bp);
                        }
                      }}
                    />
                  </div>
                );
              })}
            </div>
          </div>

          {/* Subtle Side Vignette */}
          <div className="pointer-events-none absolute inset-y-0 left-0 w-16 bg-gradient-to-r from-[#07090E] to-transparent" />
          <div className="pointer-events-none absolute inset-y-0 right-0 w-16 bg-gradient-to-l from-[#07090E] to-transparent" />
        </div>
      )}

      {/* Quick Jump Blueprint Pills + Front Summary Bar */}
      <div className="mt-5 flex flex-col items-start justify-between gap-3 sm:flex-row sm:items-center">
        <div className="flex flex-wrap gap-1.5">
          {BLUEPRINTS.map((bp, i) => {
            const active = i === frontIndex;
            return (
              <button
                key={bp.id}
                type="button"
                onClick={() => snapToIndex(i)}
                className={`rounded-full border px-3 py-1 font-mono text-[11px] transition ${
                  active
                    ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                }`}
              >
                {bp.title}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => emitSelection(activeFrontBlueprint)}
          className="inline-flex shrink-0 items-center gap-2 rounded-xl border border-cyan-400/40 bg-cyan-500/15 px-4 py-2 font-mono text-xs font-medium text-cyan-100 transition hover:border-cyan-300/70 hover:bg-cyan-500/25"
        >
          Load “{activeFrontBlueprint.title}” into Lab
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>
    </section>
  );
};

interface BlueprintCardBodyProps {
  bp: EnterpriseBlueprint;
  algoColor: string;
  algoLabel: string;
  isSelected: boolean;
  isFront: boolean;
  onAction: () => void;
}

const BlueprintCardBody: React.FC<BlueprintCardBodyProps> = ({
  bp,
  algoColor,
  algoLabel,
  isSelected,
  isFront,
  onAction,
}) => {
  return (
    <div className="flex h-full flex-col justify-between">
      <div>
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
            {bp.industry}
          </span>
          {isSelected ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
              <Sparkles className="h-2.5 w-2.5" />
              Active
            </span>
          ) : (
            <span className="rounded-md border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300 tabular-nums">
              {bp.scaleBadge}
            </span>
          )}
        </div>

        <h3 className="mt-2.5 text-lg font-semibold leading-snug text-slate-50">
          {bp.title}
        </h3>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{bp.tagline}</p>

        <div className="mt-3.5 rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
          <div className="flex items-center justify-between font-mono text-[11px]">
            <span className="inline-flex items-center gap-1.5 text-slate-200">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: algoColor }}
              />
              {algoLabel}
            </span>
            <span className="text-emerald-300">{bp.highlightMetric}</span>
          </div>
          <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-slate-400 tabular-nums">
            <span>{formatCompactCount(bp.workload.corpusSize)} vecs</span>
            <span>{bp.workload.targetQps.toLocaleString()} QPS</span>
            <span>{(bp.workload.minRecall * 100).toFixed(0)}% R@10</span>
          </div>
        </div>
      </div>

      <div className="mt-4 flex items-center justify-between border-t border-slate-800/80 pt-3">
        <span className="truncate pr-2 font-mono text-[10px] text-slate-500">
          Query: “{bp.sampleQuery}”
        </span>
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onAction();
          }}
          className={`inline-flex shrink-0 items-center gap-1 rounded-lg px-2.5 py-1 font-mono text-[11px] font-medium transition ${
            isFront
              ? 'bg-cyan-500/20 text-cyan-200 hover:bg-cyan-500/30'
              : 'bg-slate-800/80 text-slate-300 hover:bg-slate-700'
          }`}
        >
          {isFront ? 'Simulate' : 'Focus'}
          <ArrowRight className="h-3 w-3" />
        </button>
      </div>
    </div>
  );
};
