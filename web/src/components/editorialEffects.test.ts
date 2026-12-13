import { describe, expect, it } from 'vitest';
import {
  SIM_RESOLUTION,
  clampFluidVelocity,
  computePointerImpulse,
  decodeByteVelocity,
  encodeByteVelocity,
  selectFluidTextureFormat,
  stepRevealScalar,
} from './LiquidRevealHero';
import {
  MAX_ROTATE_X_DEG,
  PERSPECTIVE_PX,
  computeChapterTransform,
  computeScrollProgress,
  extractFlythroughMetrics,
} from './ScrollFlythrough';
import type { BenchmarkSuite } from '../types/contracts';

describe('LiquidRevealHero fluid physics & fallback math', () => {
  it('uses 192x192 fluid simulation grid resolution', () => {
    expect(SIM_RESOLUTION).toBe(192);
  });

  it('round-trips byte-encoded velocity with zero drift at rest', () => {
    const encodedZero = encodeByteVelocity(0);
    expect(decodeByteVelocity(encodedZero)).toBeCloseTo(0, 6);

    for (const sample of [-0.9, -0.35, 0.25, 0.85]) {
      const enc = encodeByteVelocity(sample);
      expect(enc).toBeGreaterThanOrEqual(0);
      expect(enc).toBeLessThanOrEqual(1);
      expect(decodeByteVelocity(enc)).toBeCloseTo(sample, 4);
    }
  });

  it('clamps fluid velocity vectors to unit circle', () => {
    const [vx, vy] = clampFluidVelocity(3, 4);
    expect(Math.hypot(vx, vy)).toBeCloseTo(1, 6);
    expect(clampFluidVelocity(0.3, -0.4)).toEqual([0.3, -0.4]);
  });

  it('maps pointer deltas to bounded velocity and splat energy', () => {
    const gentle = computePointerImpulse(4, -3, 1280, 800);
    expect(Math.hypot(gentle.vx, gentle.vy)).toBeLessThanOrEqual(1.0001);
    expect(gentle.energy).toBeGreaterThanOrEqual(0.18);
    expect(gentle.energy).toBeLessThanOrEqual(1);

    const fast = computePointerImpulse(450, -320, 1280, 800);
    expect(Math.hypot(fast.vx, fast.vy)).toBeCloseTo(1, 5);
    expect(fast.energy).toBe(1);
  });

  it('decays reveal back to exact 0 over ~2.5s in both float and UNSIGNED_BYTE modes', () => {
    for (const isByteMode of [false, true]) {
      let reveal = stepRevealScalar(0, 1, 1 / 60, isByteMode);
      expect(reveal).toBe(1);

      // Simulate 2.5 seconds at 60fps (150 frames) with no new pointer energy
      for (let frame = 0; frame < 150; frame++) {
        reveal = stepRevealScalar(reveal, 0, 1 / 60, isByteMode);
      }

      // Should have returned cleanly to calm base state (0) with no 1/255 ghosting
      expect(reveal).toBe(0);
    }
  });

  it('selects half-float/float when supported and falls back to UNSIGNED_BYTE on restricted GPUs', () => {
    expect(
      selectFluidTextureFormat({
        isWebGL2: true,
        hasHalfFloatColorBuffer: true,
        hasFloatColorBuffer: true,
        hasHalfFloatLinear: true,
      })
    ).toEqual({ kind: 'half-float', isByteMode: false });

    expect(
      selectFluidTextureFormat({
        isWebGL2: true,
        hasHalfFloatColorBuffer: false,
        hasFloatColorBuffer: true,
        hasHalfFloatLinear: false,
      })
    ).toEqual({ kind: 'float', isByteMode: false });

    // SwiftShader / WebGL2 without EXT_color_buffer_half_float or float
    expect(
      selectFluidTextureFormat({
        isWebGL2: true,
        hasHalfFloatColorBuffer: false,
        hasFloatColorBuffer: false,
        hasHalfFloatLinear: false,
      })
    ).toEqual({ kind: 'unsigned-byte', isByteMode: true });

    // WebGL1 without OES_texture_half_float_linear
    expect(
      selectFluidTextureFormat({
        isWebGL2: false,
        hasHalfFloatColorBuffer: true,
        hasFloatColorBuffer: false,
        hasHalfFloatLinear: false,
      })
    ).toEqual({ kind: 'unsigned-byte', isByteMode: true });
  });
});

describe('ScrollFlythrough 3D transform & benchmark telemetry math', () => {
  it('uses 1400px perspective and caps rotateX at 14deg', () => {
    expect(PERSPECTIVE_PX).toBe(1400);
    expect(MAX_ROTATE_X_DEG).toBe(14);
  });

  it('clamps scroll progress deterministically across container travel', () => {
    expect(computeScrollProgress(200, 2700, 900)).toBe(0);
    expect(computeScrollProgress(0, 2700, 900)).toBe(0);
    expect(computeScrollProgress(-900, 2700, 900)).toBeCloseTo(0.5, 6);
    expect(computeScrollProgress(-1800, 2700, 900)).toBe(1);
    expect(computeScrollProgress(-2400, 2700, 900)).toBe(1);
    // Degenerate height <= viewportHeight returns 0 safely
    expect(computeScrollProgress(-100, 800, 900)).toBe(0);
  });

  it('keeps active chapter flat at rest and caps rotateX <= 14deg across all offsets & velocities', () => {
    const stops = [0, 0.5, 1] as const;
    stops.forEach((progress, chapterIndex) => {
      const xform = computeChapterTransform(chapterIndex, progress, 0);
      expect(xform.rotateX).toBe(0);
      expect(xform.translateZ).toBe(0);
      expect(xform.translateY).toBe(0);
      expect(xform.scale).toBe(1);
      expect(xform.opacity).toBe(1);
      expect(xform.isFocused).toBe(true);
    });

    for (let chapter = 0; chapter < 3; chapter++) {
      for (let p = 0; p <= 1.001; p += 0.05) {
        for (const vel of [-40, -5, 0, 5, 40]) {
          const xform = computeChapterTransform(chapter, p, vel);
          expect(Math.abs(xform.rotateX)).toBeLessThanOrEqual(14);
          expect(xform.opacity).toBeGreaterThanOrEqual(0);
          expect(xform.opacity).toBeLessThanOrEqual(1);
        }
      }
    }

    // Incoming chapter sits deeper in Z space before reaching focus
    const upcoming = computeChapterTransform(1, 0, 0);
    expect(upcoming.translateZ).toBeLessThan(0);
    expect(upcoming.isFocused).toBe(false);
  });

  it('extracts live speedup and 25x memory compression numbers from BenchmarkSuite', () => {
    const sampleSuite: BenchmarkSuite = {
      dataset_name: 'glove100_50k',
      num_vectors: 49000,
      num_queries: 1000,
      dim: 100,
      metric: 'Cosine',
      hardware: 'aarch64-macos',
      generated_at: '2026-12-13T00:00:00Z',
      points: [
        {
          algorithm: 'brute_force',
          param_name: 'exact',
          param_value: 1,
          recall_at_10: 1.0,
          qps: 2078,
          avg_latency_ms: 0.481,
          avg_distance_evals: 49000,
          memory_bytes: 19_600_048,
          build_time_ms: 2.2,
        },
        {
          algorithm: 'hnsw',
          param_name: 'ef_search',
          param_value: 16,
          recall_at_10: 0.887,
          qps: 74875,
          avg_latency_ms: 0.013,
          avg_distance_evals: 426,
          memory_bytes: 27_619_980,
          build_time_ms: 3783,
        },
        {
          algorithm: 'hnsw',
          param_name: 'ef_search',
          param_value: 128,
          recall_at_10: 0.9948,
          qps: 14507,
          avg_latency_ms: 0.069,
          avg_distance_evals: 1859,
          memory_bytes: 27_619_980,
          build_time_ms: 3783,
        },
        {
          algorithm: 'sq8',
          param_name: 'rescore_k',
          param_value: 40,
          recall_at_10: 1.0,
          qps: 544,
          avg_latency_ms: 1.84,
          avg_distance_evals: 49040,
          memory_bytes: 4_900_800,
          build_time_ms: 5.9,
        },
        {
          algorithm: 'binary_quant',
          param_name: 'rescore_k',
          param_value: 128,
          recall_at_10: 0.7386,
          qps: 8274,
          avg_latency_ms: 0.121,
          avg_distance_evals: 49128,
          memory_bytes: 784_400,
          build_time_ms: 19.2,
        },
      ],
    };

    const metrics = extractFlythroughMetrics(sampleSuite);
    expect(metrics.speedupMultiplier).toBe(36);
    expect(metrics.speedupLabel).toBe('36×');
    expect(metrics.highRecallPctLabel).toBe('99.5%');
    expect(metrics.hnswEvalsLabel).toBe('1,859');
    expect(metrics.bruteEvalsLabel).toBe('49,000');
    expect(metrics.memoryCompressionMultiplier).toBe(25);
    expect(metrics.memoryCompressionLabel).toBe('25×');
    expect(metrics.rawMemoryMbLabel).toBe('19.6 MB');
    expect(metrics.compressedMemoryMbLabel).toBe('0.78 MB');
    expect(metrics.sq8RecallPctLabel).toBe('100%');
  });
});
