import React, { useCallback, useEffect, useRef, useState } from 'react';
import { prefersReducedMotion } from '../utils/physics';

export interface LiquidRevealHeroProps {
  paperCount: number;
  vocabCount: number;
  engineMode: 'wasm' | 'fallback';
  onLaunchResearch: () => void;
  onLaunchSimulator: () => void;
}

export const SIM_RESOLUTION = 192;
export const REVEAL_DECAY_DURATION_S = 2.5;
const BYTE_ZERO = 128 / 255;

export interface FluidTextureCapability {
  kind: 'half-float' | 'float' | 'unsigned-byte';
  isByteMode: boolean;
}

export function selectFluidTextureFormat(opts: {
  isWebGL2: boolean;
  hasHalfFloatColorBuffer: boolean;
  hasFloatColorBuffer: boolean;
  hasHalfFloatLinear: boolean;
}): FluidTextureCapability {
  if (opts.isWebGL2) {
    if (opts.hasHalfFloatColorBuffer) {
      return { kind: 'half-float', isByteMode: false };
    }
    if (opts.hasFloatColorBuffer) {
      return { kind: 'float', isByteMode: false };
    }
    return { kind: 'unsigned-byte', isByteMode: true };
  }
  if (opts.hasHalfFloatColorBuffer && opts.hasHalfFloatLinear) {
    return { kind: 'half-float', isByteMode: false };
  }
  return { kind: 'unsigned-byte', isByteMode: true };
}

export function clampFluidVelocity(vx: number, vy: number): [number, number] {
  const len = Math.hypot(vx, vy);
  if (len <= 1) return [vx, vy];
  return [vx / len, vy / len];
}

export function encodeByteVelocity(v: number): number {
  const clamped = Math.max(-1, Math.min(1, v));
  return Math.max(0, Math.min(1, BYTE_ZERO + clamped * 0.49));
}

export function decodeByteVelocity(byteNorm: number): number {
  return (byteNorm - BYTE_ZERO) / 0.49;
}

export function computePointerImpulse(
  dx: number,
  dy: number,
  width: number,
  height: number
): { vx: number; vy: number; energy: number } {
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const nx = dx / safeW;
  const ny = -dy / safeH;
  const speed = Math.hypot(nx, ny);
  const [vx, vy] = clampFluidVelocity(nx * 24, ny * 24);
  const energy = Math.min(1, Math.max(0.18, speed * 38));
  return { vx, vy, energy };
}

/**
 * Pure CPU reference step matching the WebGL reveal advection + decay shader.
 * Ensures ~2.5s organic return to 0 with no 8-bit quantization ghosting.
 */
export function stepRevealScalar(
  current: number,
  splatEnergy: number,
  dt: number,
  isByteMode: boolean
): number {
  const clampedDt = Math.min(Math.max(dt, 0.001), 0.1);
  const decayed =
    current * Math.exp(-clampedDt * 1.6) -
    (isByteMode ? Math.max(clampedDt * 0.042, 0.0024) : clampedDt * 0.036);
  const combined = Math.max(0, decayed) + Math.max(0, splatEnergy);
  const next = Math.min(1, combined);
  if (isByteMode) {
    return Math.round(next * 255) / 255;
  }
  return next < 0.0005 ? 0 : next;
}

const VERTEX_SHADER_SRC = `
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const SPLAT_FRAG_SRC = `
precision highp float;
varying vec2 v_uv;
uniform sampler2D u_target;
uniform vec2 u_point;
uniform vec2 u_force;
uniform float u_radius;
uniform float u_energy;
uniform float u_aspect;
uniform float u_isVelocity;
uniform float u_isByte;

const float BYTE_ZERO = 128.0 / 255.0;

void main() {
  vec4 base = texture2D(u_target, v_uv);
  vec2 delta = v_uv - u_point;
  delta.x *= u_aspect;
  float d2 = dot(delta, delta);
  float splat = exp(-d2 / max(u_radius, 0.0001));

  if (u_isVelocity > 0.5) {
    vec2 vel = u_isByte > 0.5
      ? (base.xy - BYTE_ZERO) / 0.49
      : base.xy;
    vel += u_force * splat;
    float mag = length(vel);
    if (mag > 1.0) {
      vel /= mag;
    }
    vec2 outVel = u_isByte > 0.5
      ? clamp(BYTE_ZERO + vel * 0.49, 0.0, 1.0)
      : vel;
    gl_FragColor = vec4(outVel, base.z, 1.0);
  } else {
    float nextMask = clamp(base.r + splat * u_energy, 0.0, 1.0);
    float nextHeat = clamp(base.g + splat * min(1.0, length(u_force) * 1.4 + 0.25), 0.0, 1.0);
    gl_FragColor = vec4(nextMask, nextHeat, base.b, 1.0);
  }
}
`;

const ADVECT_FRAG_SRC = `
precision highp float;
varying vec2 v_uv;
uniform sampler2D u_velocity;
uniform sampler2D u_source;
uniform vec2 u_texelSize;
uniform float u_dt;
uniform float u_time;
uniform float u_isVelocity;
uniform float u_isByte;

const float BYTE_ZERO = 128.0 / 255.0;

vec2 decodeVel(vec2 raw) {
  return u_isByte > 0.5 ? (raw - BYTE_ZERO) / 0.49 : raw;
}

void main() {
  vec2 vel = decodeVel(texture2D(u_velocity, v_uv).xy);

  // Subtle spatial curl from velocity neighbors for organic swirling eddies
  vec2 vL = decodeVel(texture2D(u_velocity, v_uv - vec2(u_texelSize.x, 0.0)).xy);
  vec2 vR = decodeVel(texture2D(u_velocity, v_uv + vec2(u_texelSize.x, 0.0)).xy);
  vec2 vB = decodeVel(texture2D(u_velocity, v_uv - vec2(0.0, u_texelSize.y)).xy);
  vec2 vT = decodeVel(texture2D(u_velocity, v_uv + vec2(0.0, u_texelSize.y)).xy);
  float curl = (vR.y - vL.y) - (vT.x - vB.x);
  vec2 curlForce = vec2(vT.y - vB.y, vL.x - vR.x) * curl * 0.22;

  vec2 backUv = clamp(v_uv - vel * u_dt * 0.28, vec2(0.002), vec2(0.998));

  if (u_isVelocity > 0.5) {
    vec2 advected = decodeVel(texture2D(u_source, backUv).xy);
    // Gentle swirl keeps fluid tendrils alive without runaway energy
    float angle = sin(u_time * 1.3 + v_uv.x * 7.0 + v_uv.y * 5.0) * 0.04 * length(advected);
    float c = cos(angle);
    float s = sin(angle);
    advected = mat2(c, -s, s, c) * advected + curlForce * u_dt;
    advected *= exp(-u_dt * 2.15);
    if (length(advected) < 0.012) {
      advected = vec2(0.0);
    }
    float mag = length(advected);
    if (mag > 1.0) advected /= mag;
    vec2 encoded = u_isByte > 0.5
      ? clamp(BYTE_ZERO + advected * 0.49, 0.0, 1.0)
      : advected;
    gl_FragColor = vec4(encoded, clamp(abs(curl) * 0.5, 0.0, 1.0), 1.0);
  } else {
    vec4 src = texture2D(u_source, backUv);
    float floorDecay = u_isByte > 0.5 ? max(u_dt * 0.042, 0.0024) : u_dt * 0.036;
    float mask = max(0.0, src.r * exp(-u_dt * 1.60) - floorDecay);
    float heat = max(0.0, src.g * exp(-u_dt * 1.85) - floorDecay);
    gl_FragColor = vec4(mask, heat, src.b, 1.0);
  }
}
`;

const COMPOSITE_FRAG_SRC = `
precision highp float;
varying vec2 v_uv;
uniform sampler2D u_baseTex;
uniform sampler2D u_revealTex;
uniform sampler2D u_revealMap;
uniform sampler2D u_velocity;
uniform vec2 u_texelSize;
uniform float u_time;
uniform float u_staticReveal;
uniform float u_isByte;

const float BYTE_ZERO = 128.0 / 255.0;

void main() {
  vec2 texUv = vec2(v_uv.x, 1.0 - v_uv.y);
  vec4 sim = texture2D(u_revealMap, v_uv);
  vec2 rawVel = texture2D(u_velocity, v_uv).xy;
  vec2 vel = u_isByte > 0.5 ? (rawVel - BYTE_ZERO) / 0.49 : rawVel;

  float revealVal = max(sim.r, u_staticReveal);
  float mask = smoothstep(0.04, 0.72, revealVal);

  // Subtle fluid displacement of the underlying vector lattice
  vec2 refractUv = clamp(texUv - vel * 0.014 * mask, vec2(0.0), vec2(1.0));
  vec4 baseColor = texture2D(u_baseTex, texUv);
  vec4 latticeColor = texture2D(u_revealTex, refractUv);

  // Harmonic energy pulse across the revealed manifold
  float pulseWave = 0.90 + 0.14 * sin(u_time * 1.85 - length(v_uv - 0.5) * 9.0);
  vec3 luminousLattice = latticeColor.rgb * pulseWave;

  // Fluid boundary meniscus rim (cyan -> emerald -> amber sheen)
  float rL = texture2D(u_revealMap, v_uv - vec2(u_texelSize.x, 0.0)).r;
  float rR = texture2D(u_revealMap, v_uv + vec2(u_texelSize.x, 0.0)).r;
  float rB = texture2D(u_revealMap, v_uv - vec2(0.0, u_texelSize.y)).r;
  float rT = texture2D(u_revealMap, v_uv + vec2(0.0, u_texelSize.y)).r;
  float grad = length(vec2(rR - rL, rT - rB));
  float rim = smoothstep(0.03, 0.24, revealVal) * (1.0 - smoothstep(0.32, 0.80, revealVal));
  vec3 rimTint = mix(vec3(0.133, 0.827, 0.933), vec3(0.961, 0.620, 0.043), sim.g);
  vec3 edgeGlow = rimTint * (rim * 0.34 + grad * 0.95) * (1.0 - u_staticReveal);

  vec3 color = mix(baseColor.rgb, luminousLattice, mask) + edgeGlow;

  // Gentle editorial text-legibility scrim on the left-center column when dormant
  float titleZone = exp(-pow((v_uv.x - 0.34) * 2.2, 2.0) - pow((v_uv.y - 0.52) * 2.6, 2.0));
  color *= 1.0 - titleZone * (0.16 * (1.0 - mask * 0.55));

  gl_FragColor = vec4(color, 1.0);
}
`;

function drawBaseBlueprintCanvas(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  paperCount: number,
  vocabCount: number
): void {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // Base obsidian surface (#07090E)
  ctx.fillStyle = '#07090E';
  ctx.fillRect(0, 0, width, height);

  // Subtle architectural radial depth
  const cx = width * 0.62;
  const cy = height * 0.48;
  const maxR = Math.max(width, height) * 0.75;
  const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, maxR);
  grad.addColorStop(0, 'rgba(30, 41, 59, 0.22)');
  grad.addColorStop(0.55, 'rgba(11, 15, 24, 0.10)');
  grad.addColorStop(1, 'rgba(4, 6, 10, 0.42)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Fine architectural coordinate grid
  const step = Math.max(48, Math.round(Math.min(width, height) / 14));
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.055)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = step; x < width; x += step) {
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, height);
  }
  for (let y = step; y < height; y += step) {
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(width, y + 0.5);
  }
  ctx.stroke();

  // Drafting crosshairs at intersections
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  ctx.beginPath();
  for (let x = step * 2; x < width; x += step * 2) {
    for (let y = step * 2; y < height; y += step * 2) {
      ctx.moveTo(x - 4, y + 0.5);
      ctx.lineTo(x + 5, y + 0.5);
      ctx.moveTo(x + 0.5, y - 4);
      ctx.lineTo(x + 0.5, y + 5);
    }
  }
  ctx.stroke();

  // Concentric blueprint survey rings centered on right-hand focal manifold
  const radii = [0.16, 0.28, 0.42, 0.58];
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
  ctx.setLineDash([4, 7]);
  for (const frac of radii) {
    ctx.beginPath();
    ctx.arc(cx, cy, Math.min(width, height) * frac, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Crisp faint arXiv citation & vector blueprint lines
  const fontSize = Math.max(10, Math.round(Math.min(width, height) * 0.012));
  ctx.font = `500 ${fontSize}px "JetBrains Mono", ui-monospace, monospace`;
  ctx.fillStyle = 'rgba(148, 163, 184, 0.16)';

  const blueprintLines = [
    `arXiv:2401.14892 · HNSW(M=16, ef=64) · L0..L3`,
    `arXiv:2310.08560 · DiskANN Vamana α-RNG Prune`,
    `arXiv:2208.03491 · 1-Bit Sign POPCNT + Rescore`,
    `CORPUS ${paperCount.toLocaleString()} PAPERS · VOCAB ${vocabCount.toLocaleString()}`,
    `⟨q, v_i⟩ / (‖q‖ · ‖v_i‖) · 100-D → 3D PCA`,
    `SIMD128 · ZERO ALLOC HOT PATH · 25× COMPRESSION`,
  ];

  const colX = width * 0.54;
  const startY = height * 0.2;
  const rowGap = Math.max(26, height * 0.11);
  blueprintLines.forEach((line, idx) => {
    const x = idx % 2 === 0 ? colX : colX + width * 0.06;
    const y = startY + idx * rowGap;
    if (x < width - 80 && y < height - 40) {
      ctx.fillText(line, x, y);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
      ctx.beginPath();
      ctx.moveTo(x, y + 6);
      ctx.lineTo(Math.min(width - 36, x + 260), y + 6);
      ctx.stroke();
    }
  });
}

function drawRevealLatticeCanvas(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  paperCount: number,
  vocabCount: number
): void {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // Deep nocturnal illuminated void
  ctx.fillStyle = '#040811';
  ctx.fillRect(0, 0, width, height);

  const cx = width * 0.6;
  const cy = height * 0.5;
  const scale = Math.min(width, height);

  // Ambient cyan/emerald/amber glow fields
  const glowA = ctx.createRadialGradient(cx, cy, 0, cx, cy, scale * 0.58);
  glowA.addColorStop(0, 'rgba(34, 211, 238, 0.22)');
  glowA.addColorStop(0.45, 'rgba(52, 211, 153, 0.12)');
  glowA.addColorStop(1, 'rgba(4, 8, 17, 0)');
  ctx.fillStyle = glowA;
  ctx.fillRect(0, 0, width, height);

  const glowB = ctx.createRadialGradient(
    width * 0.28,
    height * 0.62,
    0,
    width * 0.28,
    height * 0.62,
    scale * 0.42
  );
  glowB.addColorStop(0, 'rgba(245, 158, 11, 0.16)');
  glowB.addColorStop(0.6, 'rgba(34, 211, 238, 0.07)');
  glowB.addColorStop(1, 'rgba(4, 8, 17, 0)');
  ctx.fillStyle = glowB;
  ctx.fillRect(0, 0, width, height);

  // Deterministic high-dimensional vector lattice nodes across 3 hierarchical layers
  interface LatticeNode {
    x: number;
    y: number;
    layer: number;
    color: string;
    r: number;
  }

  const nodes: LatticeNode[] = [];
  const total = 84;
  for (let i = 0; i < total; i++) {
    const t = i / total;
    const goldenAngle = i * 2.399963229728653;
    const radius = scale * (0.08 + 0.58 * Math.sqrt(t));
    const stretchX = 1.24;
    const stretchY = 0.78;
    const x = cx + Math.cos(goldenAngle) * radius * stretchX - width * 0.07;
    const y = cy + Math.sin(goldenAngle) * radius * stretchY;
    const layer = i % 11 === 0 ? 2 : i % 4 === 0 ? 1 : 0;
    const color =
      layer === 2 ? '#F59E0B' : layer === 1 ? '#34D399' : '#22D3EE';
    const r = layer === 2 ? 4.4 : layer === 1 ? 3.1 : 2.1;
    nodes.push({ x, y, layer, color, r });
  }

  // Layer 0 dense manifold mesh (cyan)
  ctx.lineWidth = 1;
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      const dx = nodes[i].x - nodes[j].x;
      const dy = nodes[i].y - nodes[j].y;
      const d = Math.hypot(dx, dy);
      if (d < scale * 0.15) {
        const alpha = (1 - d / (scale * 0.15)) * 0.34;
        ctx.strokeStyle = `rgba(34, 211, 238, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.moveTo(nodes[i].x, nodes[i].y);
        ctx.lineTo(nodes[j].x, nodes[j].y);
        ctx.stroke();
      }
    }
  }

  // Layer 1 emerald bridge chords
  const l1Nodes = nodes.filter((n) => n.layer >= 1);
  ctx.lineWidth = 1.35;
  for (let i = 0; i < l1Nodes.length; i++) {
    const a = l1Nodes[i];
    const b = l1Nodes[(i + 3) % l1Nodes.length];
    ctx.strokeStyle = 'rgba(52, 211, 153, 0.42)';
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo(
      (a.x + b.x) * 0.5,
      (a.y + b.y) * 0.5 - scale * 0.06,
      b.x,
      b.y
    );
    ctx.stroke();
  }

  // Layer 2 HNSW skip-connection highway arcs (luminous amber)
  const l2Nodes = nodes.filter((n) => n.layer === 2);
  ctx.lineWidth = 1.9;
  for (let i = 0; i < l2Nodes.length - 1; i++) {
    const a = l2Nodes[i];
    const b = l2Nodes[i + 1];
    const arcGrad = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
    arcGrad.addColorStop(0, 'rgba(245, 158, 11, 0.85)');
    arcGrad.addColorStop(0.5, 'rgba(34, 211, 238, 0.85)');
    arcGrad.addColorStop(1, 'rgba(52, 211, 153, 0.85)');
    ctx.strokeStyle = arcGrad;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.bezierCurveTo(
      a.x,
      a.y - scale * 0.12,
      b.x,
      b.y - scale * 0.12,
      b.x,
      b.y
    );
    ctx.stroke();
  }

  // Draw glowing vector nodes
  for (const node of nodes) {
    ctx.fillStyle = node.color;
    ctx.beginPath();
    ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
    ctx.fill();

    if (node.layer >= 1) {
      ctx.strokeStyle =
        node.layer === 2
          ? 'rgba(245, 158, 11, 0.45)'
          : 'rgba(52, 211, 153, 0.38)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(node.x, node.y, node.r * 2.7, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // Crisp luminous telemetry callouts inside the revealed manifold
  const fontSize = Math.max(10, Math.round(scale * 0.0125));
  ctx.font = `600 ${fontSize}px "JetBrains Mono", ui-monospace, monospace`;
  ctx.fillStyle = 'rgba(34, 211, 238, 0.78)';
  ctx.fillText(
    `L2 EXPRESSWAY · ${paperCount.toLocaleString()} NODES`,
    width * 0.56,
    height * 0.18
  );
  ctx.fillStyle = 'rgba(52, 211, 153, 0.76)';
  ctx.fillText(
    `COSINE MANIFOLD · ${vocabCount.toLocaleString()} TOKENS`,
    width * 0.58,
    height * 0.84
  );
  ctx.fillStyle = 'rgba(245, 158, 11, 0.82)';
  ctx.fillText(`HNSW SKIP ARCS · O(log N)`, width * 0.14, height * 0.82);
}

interface FboPair {
  readTex: WebGLTexture;
  readFbo: WebGLFramebuffer;
  writeTex: WebGLTexture;
  writeFbo: WebGLFramebuffer;
  swap: () => void;
}

function compileShader(
  gl: WebGLRenderingContext,
  type: number,
  source: string
): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(
  gl: WebGLRenderingContext,
  vertSrc: string,
  fragSrc: string
): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function createRenderTarget(
  gl: WebGLRenderingContext,
  internalFormat: number,
  format: number,
  type: number,
  size: number,
  initialBytes?: Uint8Array
): { tex: WebGLTexture; fbo: WebGLFramebuffer } | null {
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) {
    if (tex) gl.deleteTexture(tex);
    if (fbo) gl.deleteFramebuffer(fbo);
    return null;
  }
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    internalFormat,
    size,
    size,
    0,
    format,
    type,
    type === gl.UNSIGNED_BYTE && initialBytes ? initialBytes : null
  );

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    gl.COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    tex,
    0
  );
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex);
    return null;
  }
  return { tex, fbo };
}

export function LiquidRevealHero({
  paperCount,
  vocabCount,
  engineMode,
  onLaunchResearch,
  onLaunchSimulator,
}: LiquidRevealHeroProps): React.ReactElement {
  const sectionRef = useRef<HTMLElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const revealCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [reducedMotion, setReducedMotion] = useState<boolean>(() =>
    prefersReducedMotion()
  );
  const [staticRevealed, setStaticRevealed] = useState(false);
  const [useCssFallback, setUseCssFallback] = useState(false);
  const [fallbackSpot, setFallbackSpot] = useState<{
    x: number;
    y: number;
    strength: number;
  }>({ x: 50, y: 50, strength: 0 });

  const pendingSplatsRef = useRef<
    Array<{ u: number; v: number; vx: number; vy: number; energy: number }>
  >([]);
  const lastPointerRef = useRef<{ x: number; y: number } | null>(null);
  const staticRevealRef = useRef(0);
  const fallbackDecayRef = useRef<number | null>(null);
  const [fallbackImages, setFallbackImages] = useState<{
    baseUrl: string;
    revealUrl: string;
  }>({ baseUrl: '', revealUrl: '' });

  useEffect(() => {
    staticRevealRef.current = reducedMotion && staticRevealed ? 1 : 0;
  }, [reducedMotion, staticRevealed]);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = () => setReducedMotion(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  // Keep procedural 2D canvases up to date for CSS fallback / reduced motion
  const refreshProceduralCanvases = useCallback(
    (width: number, height: number) => {
      if (typeof document === 'undefined') return;
      if (!baseCanvasRef.current) {
        baseCanvasRef.current = document.createElement('canvas');
      }
      if (!revealCanvasRef.current) {
        revealCanvasRef.current = document.createElement('canvas');
      }
      drawBaseBlueprintCanvas(
        baseCanvasRef.current,
        width,
        height,
        paperCount,
        vocabCount
      );
      drawRevealLatticeCanvas(
        revealCanvasRef.current,
        width,
        height,
        paperCount,
        vocabCount
      );
    },
    [paperCount, vocabCount]
  );

  // WebGL 2D Fluid Reveal Simulation
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof window === 'undefined') return;

    const gl2 = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    });
    const gl1 = !gl2
      ? canvas.getContext('webgl', {
          alpha: false,
          antialias: false,
          depth: false,
          stencil: false,
          powerPreference: 'high-performance',
        })
      : null;

    const gl: WebGLRenderingContext | WebGL2RenderingContext | null = gl2 || gl1;
    if (!gl) {
      setUseCssFallback(true);
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      refreshProceduralCanvases(
        Math.max(640, Math.round((rect.width || 1200) * dpr)),
        Math.max(480, Math.round((rect.height || 760) * dpr))
      );
      if (baseCanvasRef.current && revealCanvasRef.current) {
        setFallbackImages({
          baseUrl: baseCanvasRef.current.toDataURL(),
          revealUrl: revealCanvasRef.current.toDataURL(),
        });
      }
      return;
    }

    const isWebGL2 = Boolean(gl2);
    const hasHalfFloatColorBuffer = isWebGL2
      ? Boolean(gl.getExtension('EXT_color_buffer_half_float'))
      : Boolean(gl.getExtension('OES_texture_half_float'));
    const hasFloatColorBuffer = isWebGL2
      ? Boolean(gl.getExtension('EXT_color_buffer_float'))
      : false;
    const hasHalfFloatLinear = isWebGL2
      ? true
      : Boolean(gl.getExtension('OES_texture_half_float_linear'));

    if (isWebGL2) {
      gl.getExtension('OES_texture_float_linear');
    }

    const preferredCap = selectFluidTextureFormat({
      isWebGL2,
      hasHalfFloatColorBuffer,
      hasFloatColorBuffer,
      hasHalfFloatLinear,
    });

    const splatProg = createProgram(gl, VERTEX_SHADER_SRC, SPLAT_FRAG_SRC);
    const advectProg = createProgram(gl, VERTEX_SHADER_SRC, ADVECT_FRAG_SRC);
    const compositeProg = createProgram(
      gl,
      VERTEX_SHADER_SRC,
      COMPOSITE_FRAG_SRC
    );

    if (!splatProg || !advectProg || !compositeProg) {
      setUseCssFallback(true);
      return;
    }

    const quadBuf = gl.createBuffer();
    if (!quadBuf) {
      setUseCssFallback(true);
      return;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW
    );

    const resolveFormatParams = (cap: FluidTextureCapability) => {
      if (cap.kind === 'half-float' && gl2) {
        return {
          internalFormat: gl2.RGBA16F,
          format: gl.RGBA,
          type: gl2.HALF_FLOAT,
          isByteMode: false,
        };
      }
      if (cap.kind === 'half-float' && !isWebGL2) {
        const ext = gl.getExtension('OES_texture_half_float');
        if (ext) {
          return {
            internalFormat: gl.RGBA,
            format: gl.RGBA,
            type: ext.HALF_FLOAT_OES,
            isByteMode: false,
          };
        }
      }
      if (cap.kind === 'float' && gl2) {
        return {
          internalFormat: gl2.RGBA32F,
          format: gl.RGBA,
          type: gl.FLOAT,
          isByteMode: false,
        };
      }
      return {
        internalFormat: gl.RGBA,
        format: gl.RGBA,
        type: gl.UNSIGNED_BYTE,
        isByteMode: true,
      };
    };

    const zeroVelocityBytes = new Uint8Array(SIM_RESOLUTION * SIM_RESOLUTION * 4);
    for (let i = 0; i < zeroVelocityBytes.length; i += 4) {
      zeroVelocityBytes[i] = 128;
      zeroVelocityBytes[i + 1] = 128;
      zeroVelocityBytes[i + 2] = 0;
      zeroVelocityBytes[i + 3] = 255;
    }
    const zeroRevealBytes = new Uint8Array(SIM_RESOLUTION * SIM_RESOLUTION * 4);
    for (let i = 0; i < zeroRevealBytes.length; i += 4) {
      zeroRevealBytes[i] = 0;
      zeroRevealBytes[i + 1] = 0;
      zeroRevealBytes[i + 2] = 0;
      zeroRevealBytes[i + 3] = 255;
    }

    const createFboPairWithFallback = (): {
      vel: FboPair;
      reveal: FboPair;
      isByteMode: boolean;
    } | null => {
      const candidates: FluidTextureCapability[] =
        preferredCap.kind === 'unsigned-byte'
          ? [preferredCap]
          : [preferredCap, { kind: 'unsigned-byte', isByteMode: true }];

      for (const candidate of candidates) {
        const fmt = resolveFormatParams(candidate);
        const vA = createRenderTarget(
          gl,
          fmt.internalFormat,
          fmt.format,
          fmt.type,
          SIM_RESOLUTION,
          zeroVelocityBytes
        );
        const vB = vA
          ? createRenderTarget(
              gl,
              fmt.internalFormat,
              fmt.format,
              fmt.type,
              SIM_RESOLUTION,
              zeroVelocityBytes
            )
          : null;
        const rA = vB
          ? createRenderTarget(
              gl,
              fmt.internalFormat,
              fmt.format,
              fmt.type,
              SIM_RESOLUTION,
              zeroRevealBytes
            )
          : null;
        const rB = rA
          ? createRenderTarget(
              gl,
              fmt.internalFormat,
              fmt.format,
              fmt.type,
              SIM_RESOLUTION,
              zeroRevealBytes
            )
          : null;

        if (vA && vB && rA && rB) {
          const velPair: FboPair = {
            readTex: vA.tex,
            readFbo: vA.fbo,
            writeTex: vB.tex,
            writeFbo: vB.fbo,
            swap() {
              const tTex = this.readTex;
              const tFbo = this.readFbo;
              this.readTex = this.writeTex;
              this.readFbo = this.writeFbo;
              this.writeTex = tTex;
              this.writeFbo = tFbo;
            },
          };
          const revealPair: FboPair = {
            readTex: rA.tex,
            readFbo: rA.fbo,
            writeTex: rB.tex,
            writeFbo: rB.fbo,
            swap() {
              const tTex = this.readTex;
              const tFbo = this.readFbo;
              this.readTex = this.writeTex;
              this.readFbo = this.writeFbo;
              this.writeTex = tTex;
              this.writeFbo = tFbo;
            },
          };
          return {
            vel: velPair,
            reveal: revealPair,
            isByteMode: fmt.isByteMode,
          };
        }

        // Cleanup failed partial targets
        [vA, vB, rA, rB].forEach((rt) => {
          if (rt) {
            gl.deleteFramebuffer(rt.fbo);
            gl.deleteTexture(rt.tex);
          }
        });
      }
      return null;
    };

    const sim = createFboPairWithFallback();
    if (!sim) {
      gl.deleteBuffer(quadBuf);
      gl.deleteProgram(splatProg);
      gl.deleteProgram(advectProg);
      gl.deleteProgram(compositeProg);
      setUseCssFallback(true);
      return;
    }

    const baseGlTex = gl.createTexture();
    const revealGlTex = gl.createTexture();
    if (!baseGlTex || !revealGlTex) {
      setUseCssFallback(true);
      return;
    }

    const configureDisplayTex = (tex: WebGLTexture) => {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    };
    configureDisplayTex(baseGlTex);
    configureDisplayTex(revealGlTex);

    const uploadBackdropTextures = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(320, Math.round(rect.width * dpr));
      const h = Math.max(320, Math.round(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      refreshProceduralCanvases(w, h);
      if (baseCanvasRef.current) {
        gl.bindTexture(gl.TEXTURE_2D, baseGlTex);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          baseCanvasRef.current
        );
      }
      if (revealCanvasRef.current) {
        gl.bindTexture(gl.TEXTURE_2D, revealGlTex);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          revealCanvasRef.current
        );
      }
      gl.bindTexture(gl.TEXTURE_2D, null);
    };

    uploadBackdropTextures();

    const bindQuad = (prog: WebGLProgram) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      const loc = gl.getAttribLocation(prog, 'a_pos');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    };

    const byteFlag = sim.isByteMode ? 1.0 : 0.0;
    const texelSize = 1 / SIM_RESOLUTION;

    const drawComposite = (timeSec: number) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(compositeProg);
      bindQuad(compositeProg);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, baseGlTex);
      gl.uniform1i(gl.getUniformLocation(compositeProg, 'u_baseTex'), 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, revealGlTex);
      gl.uniform1i(gl.getUniformLocation(compositeProg, 'u_revealTex'), 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, sim.reveal.readTex);
      gl.uniform1i(gl.getUniformLocation(compositeProg, 'u_revealMap'), 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, sim.vel.readTex);
      gl.uniform1i(gl.getUniformLocation(compositeProg, 'u_velocity'), 3);

      gl.uniform2f(
        gl.getUniformLocation(compositeProg, 'u_texelSize'),
        texelSize,
        texelSize
      );
      gl.uniform1f(gl.getUniformLocation(compositeProg, 'u_time'), timeSec);
      gl.uniform1f(
        gl.getUniformLocation(compositeProg, 'u_staticReveal'),
        staticRevealRef.current
      );
      gl.uniform1f(gl.getUniformLocation(compositeProg, 'u_isByte'), byteFlag);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };

    let rafId = 0;
    let lastTime = performance.now();
    const startTime = lastTime;
    let disposed = false;

    const stepSimulation = (now: number) => {
      if (disposed) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      const elapsed = (now - startTime) / 1000;
      const aspect = canvas.width / Math.max(1, canvas.height);

      // If reduced motion is active, draw static frame and pause RAF loop
      if (reducedMotion) {
        drawComposite(0);
        return;
      }

      // 1. Apply pending pointer splats into velocity + reveal FBOs
      const splats = pendingSplatsRef.current;
      if (splats.length > 0) {
        gl.useProgram(splatProg);
        bindQuad(splatProg);
        gl.viewport(0, 0, SIM_RESOLUTION, SIM_RESOLUTION);
        gl.uniform1f(gl.getUniformLocation(splatProg, 'u_aspect'), aspect);
        gl.uniform1f(gl.getUniformLocation(splatProg, 'u_isByte'), byteFlag);

        for (let i = 0; i < splats.length; i++) {
          const s = splats[i];
          // Velocity splat
          gl.bindFramebuffer(gl.FRAMEBUFFER, sim.vel.writeFbo);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, sim.vel.readTex);
          gl.uniform1i(gl.getUniformLocation(splatProg, 'u_target'), 0);
          gl.uniform2f(gl.getUniformLocation(splatProg, 'u_point'), s.u, s.v);
          gl.uniform2f(gl.getUniformLocation(splatProg, 'u_force'), s.vx, s.vy);
          gl.uniform1f(gl.getUniformLocation(splatProg, 'u_radius'), 0.0042);
          gl.uniform1f(gl.getUniformLocation(splatProg, 'u_energy'), s.energy);
          gl.uniform1f(gl.getUniformLocation(splatProg, 'u_isVelocity'), 1.0);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
          sim.vel.swap();

          // Reveal mask splat
          gl.bindFramebuffer(gl.FRAMEBUFFER, sim.reveal.writeFbo);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, sim.reveal.readTex);
          gl.uniform1i(gl.getUniformLocation(splatProg, 'u_target'), 0);
          gl.uniform2f(gl.getUniformLocation(splatProg, 'u_point'), s.u, s.v);
          gl.uniform2f(gl.getUniformLocation(splatProg, 'u_force'), s.vx, s.vy);
          gl.uniform1f(gl.getUniformLocation(splatProg, 'u_radius'), 0.0085);
          gl.uniform1f(gl.getUniformLocation(splatProg, 'u_energy'), s.energy);
          gl.uniform1f(gl.getUniformLocation(splatProg, 'u_isVelocity'), 0.0);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
          sim.reveal.swap();
        }
        splats.length = 0;
      }

      // 2. Advect velocity + organic curl
      gl.useProgram(advectProg);
      bindQuad(advectProg);
      gl.viewport(0, 0, SIM_RESOLUTION, SIM_RESOLUTION);
      gl.uniform2f(
        gl.getUniformLocation(advectProg, 'u_texelSize'),
        texelSize,
        texelSize
      );
      gl.uniform1f(gl.getUniformLocation(advectProg, 'u_dt'), dt);
      gl.uniform1f(gl.getUniformLocation(advectProg, 'u_time'), elapsed);
      gl.uniform1f(gl.getUniformLocation(advectProg, 'u_isByte'), byteFlag);

      gl.bindFramebuffer(gl.FRAMEBUFFER, sim.vel.writeFbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sim.vel.readTex);
      gl.uniform1i(gl.getUniformLocation(advectProg, 'u_velocity'), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, sim.vel.readTex);
      gl.uniform1i(gl.getUniformLocation(advectProg, 'u_source'), 1);
      gl.uniform1f(gl.getUniformLocation(advectProg, 'u_isVelocity'), 1.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      sim.vel.swap();

      // 3. Advect reveal mask + 2.5s decay
      gl.bindFramebuffer(gl.FRAMEBUFFER, sim.reveal.writeFbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sim.vel.readTex);
      gl.uniform1i(gl.getUniformLocation(advectProg, 'u_velocity'), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, sim.reveal.readTex);
      gl.uniform1i(gl.getUniformLocation(advectProg, 'u_source'), 1);
      gl.uniform1f(gl.getUniformLocation(advectProg, 'u_isVelocity'), 0.0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      sim.reveal.swap();

      // 4. Composite base editorial obsidian & revealed vector lattice
      drawComposite(elapsed);

      rafId = window.requestAnimationFrame(stepSimulation);
    };

    const handleResize = () => {
      uploadBackdropTextures();
      if (reducedMotion) {
        drawComposite(0);
      }
    };

    const handleContextLost = (ev: Event) => {
      ev.preventDefault();
      setUseCssFallback(true);
    };

    window.addEventListener('resize', handleResize);
    canvas.addEventListener('webglcontextlost', handleContextLost);

    if (reducedMotion) {
      drawComposite(0);
    } else {
      rafId = window.requestAnimationFrame(stepSimulation);
    }

    return () => {
      disposed = true;
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('resize', handleResize);
      canvas.removeEventListener('webglcontextlost', handleContextLost);
      gl.deleteTexture(baseGlTex);
      gl.deleteTexture(revealGlTex);
      gl.deleteTexture(sim.vel.readTex);
      gl.deleteTexture(sim.vel.writeTex);
      gl.deleteFramebuffer(sim.vel.readFbo);
      gl.deleteFramebuffer(sim.vel.writeFbo);
      gl.deleteTexture(sim.reveal.readTex);
      gl.deleteTexture(sim.reveal.writeTex);
      gl.deleteFramebuffer(sim.reveal.readFbo);
      gl.deleteFramebuffer(sim.reveal.writeFbo);
      gl.deleteBuffer(quadBuf);
      gl.deleteProgram(splatProg);
      gl.deleteProgram(advectProg);
      gl.deleteProgram(compositeProg);
    };
  }, [paperCount, vocabCount, reducedMotion, staticRevealed, refreshProceduralCanvases]);

  // Decay loop for CSS fallback mode
  useEffect(() => {
    if (!useCssFallback || reducedMotion) return;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      setFallbackSpot((prev) => {
        if (prev.strength <= 0.005) {
          return prev.strength === 0 ? prev : { ...prev, strength: 0 };
        }
        const nextStrength = stepRevealScalar(prev.strength, 0, dt, false);
        return { ...prev, strength: nextStrength };
      });
      fallbackDecayRef.current = window.requestAnimationFrame(tick);
    };
    fallbackDecayRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (fallbackDecayRef.current) {
        window.cancelAnimationFrame(fallbackDecayRef.current);
      }
    };
  }, [useCssFallback, reducedMotion]);

  const enqueuePointerSplat = useCallback(
    (clientX: number, clientY: number, isDown = false) => {
      if (reducedMotion) return;
      const el = sectionRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const relX = clientX - rect.left;
      const relY = clientY - rect.top;
      const u = Math.min(1, Math.max(0, relX / rect.width));
      const v = Math.min(1, Math.max(0, 1 - relY / rect.height));

      const prev = lastPointerRef.current;
      const dx = prev ? relX - prev.x : isDown ? 8 : 0;
      const dy = prev ? relY - prev.y : isDown ? -8 : 0;
      lastPointerRef.current = { x: relX, y: relY };

      const { vx, vy, energy } = computePointerImpulse(
        dx,
        dy,
        rect.width,
        rect.height
      );

      if (useCssFallback) {
        setFallbackSpot({
          x: u * 100,
          y: (1 - v) * 100,
          strength: Math.min(1, Math.max(0.55, energy)),
        });
        return;
      }

      if (pendingSplatsRef.current.length < 16) {
        pendingSplatsRef.current.push({
          u,
          v,
          vx,
          vy,
          energy: isDown ? Math.max(0.7, energy) : energy,
        });
      }
    },
    [reducedMotion, useCssFallback]
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLElement>) => {
      enqueuePointerSplat(e.clientX, e.clientY, false);
    },
    [enqueuePointerSplat]
  );

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLElement>) => {
      lastPointerRef.current = null;
      enqueuePointerSplat(e.clientX, e.clientY, true);
    },
    [enqueuePointerSplat]
  );

  const handlePointerLeave = useCallback(() => {
    lastPointerRef.current = null;
  }, []);

  const cssMaskOpacity = reducedMotion
    ? staticRevealed
      ? 1
      : 0
    : fallbackSpot.strength;

  return (
    <section
      ref={sectionRef}
      onPointerMove={handlePointerMove}
      onPointerDown={handlePointerDown}
      onPointerLeave={handlePointerLeave}
      aria-label="Vector Atlas Editorial Hero"
      className="relative flex min-h-[94svh] w-full flex-col justify-between overflow-hidden border-b border-slate-800/80 bg-[#07090E] touch-pan-y select-none"
    >
      {/* Effect #1: WebGL 2D Liquid Cursor Reveal Canvas */}
      {!useCssFallback ? (
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="absolute inset-0 h-full w-full block"
        />
      ) : (
        <div aria-hidden="true" className="absolute inset-0">
          {fallbackImages.baseUrl ? (
            <img
              src={fallbackImages.baseUrl}
              alt=""
              className="absolute inset-0 h-full w-full object-cover"
            />
          ) : (
            <div className="absolute inset-0 bg-[#07090E]" />
          )}
          <div
            className="absolute inset-0 transition-opacity duration-300"
            style={{
              opacity: cssMaskOpacity,
              backgroundImage: fallbackImages.revealUrl
                ? `url(${fallbackImages.revealUrl})`
                : 'radial-gradient(circle at 60% 50%, rgba(34,211,238,0.28), rgba(52,211,153,0.16) 40%, rgba(245,158,11,0.08) 70%, transparent 90%)',
              backgroundSize: 'cover',
              backgroundPosition: 'center',
              WebkitMaskImage: reducedMotion
                ? undefined
                : `radial-gradient(circle 280px at ${fallbackSpot.x}% ${fallbackSpot.y}%, rgba(0,0,0,1) 0%, rgba(0,0,0,0.6) 45%, rgba(0,0,0,0) 100%)`,
              maskImage: reducedMotion
                ? undefined
                : `radial-gradient(circle 280px at ${fallbackSpot.x}% ${fallbackSpot.y}%, rgba(0,0,0,1) 0%, rgba(0,0,0,0.6) 45%, rgba(0,0,0,0) 100%)`,
            }}
          />
        </div>
      )}

      {/* Editorial Foreground (pointer-events-none wrapper, pointer-events-auto controls) */}
      <div className="pointer-events-none relative z-10 mx-auto flex min-h-[94svh] w-full max-w-7xl flex-col justify-between px-6 py-7 sm:px-10 sm:py-10 lg:px-14">
        {/* Top Hairline Status Strip */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-400/15 pb-4">
          <div className="flex items-center gap-2.5 font-mono text-[11px] tracking-[0.16em] text-slate-300/90 uppercase">
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                engineMode === 'wasm'
                  ? 'bg-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.9)]'
                  : 'bg-amber-400 shadow-[0_0_10px_rgba(245,158,11,0.8)]'
              }`}
              title={
                engineMode === 'wasm'
                  ? 'Rust WASM SIMD128 Engine Active'
                  : 'TypeScript Fallback Engine Active'
              }
            />
            <span>
              RUST -&gt; WASM SIMD128 · 6 ENGINES FROM SCRATCH ·{' '}
              {paperCount.toLocaleString()} REAL ARXIV PAPERS · ZERO BACKEND
            </span>
          </div>

          <div className="hidden items-center gap-4 font-mono text-[10px] tracking-[0.18em] text-slate-400/75 uppercase md:flex">
            <span>{vocabCount.toLocaleString()} VOCAB TOKENS</span>
            <span className="text-slate-600">/</span>
            <span>{engineMode === 'wasm' ? 'WASM LIVE' : 'FALLBACK'}</span>
          </div>
        </header>

        {/* Monumental Editorial Centerpiece */}
        <div className="my-auto max-w-4xl py-12 sm:py-16">
          <h1
            className="text-[clamp(3rem,7.4vw,6.5rem)] leading-[0.95] font-semibold tracking-[-0.038em] text-slate-50 drop-shadow-[0_2px_28px_rgba(7,9,14,0.85)]"
            style={{
              fontFamily:
                '"Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif',
            }}
          >
            Search inside the machine.
          </h1>

          <p className="mt-7 max-w-2xl text-base leading-relaxed font-normal text-slate-300/90 sm:text-xl sm:leading-relaxed">
            Real Rust retrieval engines compiled to WebAssembly, searching live
            AI research papers in your browser — and showing exactly why
            enterprise AI search scales, breaks, and saves millions.
          </p>

          <div className="pointer-events-auto mt-9 flex flex-wrap items-center gap-3.5">
            <button
              type="button"
              onClick={onLaunchResearch}
              className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-cyan-300/40 bg-cyan-400/95 px-6 py-3 text-sm font-semibold tracking-tight text-slate-950 shadow-[0_0_32px_rgba(34,211,238,0.28)] transition hover:bg-cyan-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-300"
            >
              Launch Live Research Engine ↓
            </button>

            <button
              type="button"
              onClick={onLaunchSimulator}
              className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-slate-500/40 bg-[#0B0F17]/80 px-6 py-3 text-sm font-medium tracking-tight text-slate-100 backdrop-blur-md transition hover:border-slate-300/60 hover:bg-slate-800/80 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-300"
            >
              Cloud Cost Simulator ↓
            </button>

            {reducedMotion && (
              <button
                type="button"
                onClick={() => setStaticRevealed((prev) => !prev)}
                aria-pressed={staticRevealed}
                className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-emerald-400/35 bg-emerald-500/10 px-5 py-3 font-mono text-xs tracking-wider text-emerald-200 transition hover:bg-emerald-500/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-300"
              >
                {staticRevealed
                  ? 'Hide Vector Lattice'
                  : 'Reveal Vector Lattice'}
              </button>
            )}
          </div>
        </div>

        {/* Bottom Subtle Editorial Hint */}
        <footer className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-400/10 pt-4">
          <p className="font-mono text-[11px] tracking-[0.12em] text-slate-400/80">
            {reducedMotion
              ? 'Reduced motion active — use Reveal Vector Lattice to inspect the manifold.'
              : 'Stir cursor or drag to part the text and expose the vector lattice'}
          </p>
          <span className="font-mono text-[10px] tracking-[0.18em] text-slate-500 uppercase">
            SCROLL FOR 3D FLYTHROUGH ↓
          </span>
        </footer>
      </div>
    </section>
  );
}
