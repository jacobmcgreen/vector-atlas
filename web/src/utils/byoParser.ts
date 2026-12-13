import type { Dataset3D, GraphTopology, PcaProjection } from '../types/contracts';
import {
  buildHnswStagesFromTopology,
  buildVamanaPruneDiffFromDataset,
  buildVoronoiFromCoords,
  createRng,
} from '../engine/fallbackData';

export interface ParsedByoInput {
  labels: string[];
  vectors: number[][];
  dim: number;
}

const MAX_BYO_VECTORS = 2000;

export function parseByoVectors(rawText: string, fileName = 'custom'): ParsedByoInput {
  const trimmed = rawText.trim();
  if (!trimmed) {
    throw new Error('Input is empty. Provide JSON arrays or CSV rows of numeric vectors.');
  }

  let result: ParsedByoInput;
  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    result = parseByoJson(trimmed);
  } else {
    result = parseByoCsv(trimmed);
  }

  if (result.vectors.length < 4) {
    throw new Error('Need at least 4 vectors to build an index and 3D PCA projection.');
  }
  if (result.dim < 2) {
    throw new Error('Vectors must have dimensionality >= 2.');
  }

  if (result.vectors.length > MAX_BYO_VECTORS) {
    result = {
      labels: result.labels.slice(0, MAX_BYO_VECTORS),
      vectors: result.vectors.slice(0, MAX_BYO_VECTORS),
      dim: result.dim,
    };
  }

  void fileName;
  return result;
}

function parseByoJson(text: string): ParsedByoInput {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error('Invalid JSON syntax.');
  }

  const labels: string[] = [];
  const vectors: number[][] = [];

  if (Array.isArray(parsed)) {
    if (parsed.length === 0) {
      throw new Error('JSON array is empty.');
    }
    if (Array.isArray(parsed[0])) {
      for (let i = 0; i < parsed.length; i++) {
        const row = parsed[i];
        if (!Array.isArray(row)) throw new Error(`Row ${i} is not a vector array.`);
        vectors.push(toFiniteNumbers(row, i));
        labels.push(`vec_${i}`);
      }
    } else if (typeof parsed[0] === 'object' && parsed[0] !== null) {
      for (let i = 0; i < parsed.length; i++) {
        const obj = parsed[i] as Record<string, unknown>;
        const vec = obj.vector ?? obj.embedding ?? obj.values;
        if (!Array.isArray(vec)) {
          throw new Error(`Object at index ${i} must have a numeric array "vector" or "values".`);
        }
        vectors.push(toFiniteNumbers(vec, i));
        const rawLabel = obj.label ?? obj.word ?? obj.id ?? obj.name;
        labels.push(typeof rawLabel === 'string' && rawLabel.trim() ? rawLabel.trim() : `vec_${i}`);
      }
    } else {
      throw new Error('Unsupported JSON array format.');
    }
  } else if (typeof parsed === 'object' && parsed !== null) {
    const obj = parsed as Record<string, unknown>;
    const rawVecs = obj.vectors ?? obj.embeddings ?? obj.data;
    if (!Array.isArray(rawVecs) || rawVecs.length === 0) {
      throw new Error('JSON object must contain a non-empty "vectors" array.');
    }
    const rawLabels = Array.isArray(obj.labels) ? obj.labels : null;
    for (let i = 0; i < rawVecs.length; i++) {
      const row = rawVecs[i];
      if (!Array.isArray(row)) throw new Error(`vectors[${i}] is not an array.`);
      vectors.push(toFiniteNumbers(row, i));
      const lbl = rawLabels && typeof rawLabels[i] === 'string' ? rawLabels[i] : `vec_${i}`;
      labels.push(String(lbl));
    }
  } else {
    throw new Error('JSON root must be an array or an object with "vectors".');
  }

  const dim = vectors[0]?.length ?? 0;
  for (let i = 1; i < vectors.length; i++) {
    if (vectors[i].length !== dim) {
      throw new Error(`Dimension mismatch at row ${i}: expected ${dim}, got ${vectors[i].length}.`);
    }
  }

  return { labels, vectors, dim };
}

function parseByoCsv(text: string): ParsedByoInput {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));

  if (lines.length < 2) {
    throw new Error('CSV must contain at least 4 data rows.');
  }

  const splitRow = (line: string) =>
    line.split(/[,\t;]/).map((cell) => cell.trim());

  const firstCells = splitRow(lines[0]);
  const firstIsHeader = firstCells.every((c) => !Number.isFinite(Number(c)));
  const dataLines = firstIsHeader ? lines.slice(1) : lines;
  if (dataLines.length === 0) {
    throw new Error('CSV contains only a header row.');
  }

  const labels: string[] = [];
  const vectors: number[][] = [];

  // Determine whether column 0 is a string label
  const sampleCells = splitRow(dataLines[0]);
  const hasLabelCol =
    sampleCells.length >= 3 && !Number.isFinite(Number(sampleCells[0]));

  for (let i = 0; i < dataLines.length; i++) {
    const cells = splitRow(dataLines[i]);
    if (hasLabelCol) {
      labels.push(cells[0] || `row_${i}`);
      vectors.push(toFiniteNumbers(cells.slice(1), i));
    } else {
      labels.push(`row_${i}`);
      vectors.push(toFiniteNumbers(cells, i));
    }
  }

  const dim = vectors[0]?.length ?? 0;
  for (let i = 1; i < vectors.length; i++) {
    if (vectors[i].length !== dim) {
      throw new Error(`CSV column count mismatch at row ${i + 1}: expected ${dim}, got ${vectors[i].length}.`);
    }
  }

  return { labels, vectors, dim };
}

function toFiniteNumbers(arr: unknown[], rowIdx: number): number[] {
  return arr.map((val, colIdx) => {
    const num = typeof val === 'number' ? val : Number(val);
    if (!Number.isFinite(num)) {
      throw new Error(`Non-numeric entry at row ${rowIdx}, col ${colIdx}.`);
    }
    return num;
  });
}

/**
 * Computes top-3 principal components via centered power iteration + Hotelling deflation
 * directly in the browser (works for any vector dimension >= 2).
 */
export function computePca3D(vectors: number[][]): {
  coords3d: [number, number, number][];
  pca: PcaProjection;
} {
  const n = vectors.length;
  const dim = vectors[0]?.length ?? 3;

  const mean = new Array<number>(dim).fill(0);
  for (const v of vectors) {
    for (let d = 0; d < dim; d++) mean[d] += v[d];
  }
  for (let d = 0; d < dim; d++) mean[d] /= Math.max(1, n);

  const centered: Float64Array[] = vectors.map((v) => {
    const row = new Float64Array(dim);
    for (let d = 0; d < dim; d++) row[d] = v[d] - mean[d];
    return row;
  });

  const components: number[][] = [];
  const numComp = Math.min(3, dim);
  const residual = centered.map((r) => new Float64Array(r));

  for (let c = 0; c < numComp; c++) {
    // Deterministic seeded initial vector
    let vec = new Float64Array(dim);
    for (let d = 0; d < dim; d++) {
      vec[d] = Math.sin((c + 1) * 1.73 + (d + 1) * 0.61) + 0.35;
    }
    normalizeInPlace(vec);

    for (let iter = 0; iter < 24; iter++) {
      const next = new Float64Array(dim);
      for (let i = 0; i < n; i++) {
        const row = residual[i];
        let proj = 0;
        for (let d = 0; d < dim; d++) proj += row[d] * vec[d];
        for (let d = 0; d < dim; d++) next[d] += proj * row[d];
      }
      // Re-orthogonalize against previous components
      for (const prev of components) {
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += next[d] * prev[d];
        for (let d = 0; d < dim; d++) next[d] -= dot * prev[d];
      }
      const norm = normalizeInPlace(next);
      if (norm < 1e-12) {
        next[c % dim] = 1;
      }
      vec = next;
    }

    components.push(Array.from(vec));

    // Deflate residual
    for (let i = 0; i < n; i++) {
      const row = residual[i];
      let proj = 0;
      for (let d = 0; d < dim; d++) proj += row[d] * vec[d];
      for (let d = 0; d < dim; d++) row[d] -= proj * vec[d];
    }
  }

  // Pad to 3 components if dim === 2
  while (components.length < 3) {
    components.push(new Array<number>(dim).fill(0));
  }

  const rawCoords: [number, number, number][] = centered.map((row) => {
    const x = dotArr(row, components[0]);
    const y = dotArr(row, components[1]);
    const z = dotArr(row, components[2]);
    return [x, y, z];
  });

  let maxAbs = 1e-6;
  for (const [x, y, z] of rawCoords) {
    maxAbs = Math.max(maxAbs, Math.abs(x), Math.abs(y), Math.abs(z));
  }
  const scale = 4.6 / maxAbs;

  const coords3d: [number, number, number][] = rawCoords.map(([x, y, z]) => [
    Number((x * scale).toFixed(4)),
    Number((y * scale * 0.45).toFixed(4)),
    Number((z * scale).toFixed(4)),
  ]);

  return {
    coords3d,
    pca: { mean, components, scale },
  };
}

function dotArr(a: Float64Array, b: number[]): number {
  let s = 0;
  for (let i = 0; i < b.length; i++) s += a[i] * b[i];
  return s;
}

function normalizeInPlace(vec: Float64Array): number {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) normSq += vec[i] * vec[i];
  const norm = Math.sqrt(normSq);
  if (norm > 1e-12) {
    for (let i = 0; i < vec.length; i++) vec[i] /= norm;
  }
  return norm;
}

export function buildByoDataset(
  parsed: ParsedByoInput,
  datasetName = 'BYO Custom Embeddings'
): Dataset3D {
  const { labels, vectors, dim } = parsed;
  const count = vectors.length;
  const { coords3d, pca } = computePca3D(vectors);

  const numClusters = Math.min(12, Math.max(2, Math.round(Math.sqrt(count / 5))));
  const clusters = assignKMeansClusters3D(coords3d, numClusters);
  const cluster_names = Array.from({ length: numClusters }, (_, c) => {
    const sampleLabels: string[] = [];
    for (let i = 0; i < count && sampleLabels.length < 2; i++) {
      if (clusters[i] === c) sampleLabels.push(labels[i]);
    }
    return sampleLabels.length > 0
      ? `Cluster ${c + 1} (${sampleLabels.join(', ')})`
      : `Cluster ${c + 1}`;
  });

  const rng = createRng(0x4259_4f31 ^ count);
  const maxLayer = count >= 48 ? 3 : count >= 16 ? 2 : 1;
  const nodeMaxLayer = new Array<number>(count).fill(0);
  for (let i = 0; i < count; i++) {
    const u = Math.max(1e-6, rng());
    nodeMaxLayer[i] = Math.min(maxLayer, Math.floor(-Math.log(u) * 0.55));
  }
  nodeMaxLayer[0] = maxLayer;

  const distSq = (a: number, b: number) => {
    const dx = coords3d[a][0] - coords3d[b][0];
    const dy = coords3d[a][1] - coords3d[b][1];
    const dz = coords3d[a][2] - coords3d[b][2];
    return dx * dx + dy * dy + dz * dz;
  };

  const layerEdges: [number, number][][] = [];
  for (let l = 0; l <= maxLayer; l++) {
    const active: number[] = [];
    for (let i = 0; i < count; i++) {
      if (nodeMaxLayer[i] >= l) active.push(i);
    }
    const deg = l === 0 ? Math.min(8, Math.max(2, count - 1)) : Math.min(5, Math.max(1, active.length - 1));
    const seen = new Set<string>();
    const edges: [number, number][] = [];
    for (const u of active) {
      const nearest: { v: number; d: number }[] = [];
      for (const v of active) {
        if (v !== u) nearest.push({ v, d: distSq(u, v) });
      }
      nearest.sort((a, b) => a.d - b.d);
      for (const item of nearest.slice(0, deg)) {
        const lo = Math.min(u, item.v);
        const hi = Math.max(u, item.v);
        const key = `${lo}:${hi}`;
        if (!seen.has(key)) {
          seen.add(key);
          edges.push([lo, hi]);
        }
      }
    }
    layerEdges.push(edges);
  }

  const topology: GraphTopology = {
    max_layer: maxLayer,
    entry_node: 0,
    node_max_layer: nodeMaxLayer,
    layer_edges: layerEdges,
  };

  return {
    name: `${datasetName} (${count}×${dim}d)`,
    dim,
    metric: 'cosine',
    count,
    labels,
    coords3d,
    clusters,
    cluster_names,
    pca,
    topology,
    voronoi: buildVoronoiFromCoords(coords3d, clusters),
    vamana_prune_diff: buildVamanaPruneDiffFromDataset(coords3d, layerEdges[0] ?? []),
    hnsw_build_stages: buildHnswStagesFromTopology(count, topology),
  };
}

function assignKMeansClusters3D(
  coords: [number, number, number][],
  k: number
): number[] {
  const n = coords.length;
  const centroids: [number, number, number][] = [];
  const step = Math.max(1, Math.floor(n / k));
  for (let c = 0; c < k; c++) {
    centroids.push([...coords[Math.min(n - 1, c * step)]]);
  }
  const assignments = new Array<number>(n).fill(0);

  for (let iter = 0; iter < 8; iter++) {
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestD = Number.POSITIVE_INFINITY;
      for (let c = 0; c < k; c++) {
        const dx = coords[i][0] - centroids[c][0];
        const dy = coords[i][1] - centroids[c][1];
        const dz = coords[i][2] - centroids[c][2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      assignments[i] = bestC;
    }

    const sums = Array.from({ length: k }, () => [0, 0, 0, 0]);
    for (let i = 0; i < n; i++) {
      const c = assignments[i];
      sums[c][0] += coords[i][0];
      sums[c][1] += coords[i][1];
      sums[c][2] += coords[i][2];
      sums[c][3] += 1;
    }
    for (let c = 0; c < k; c++) {
      if (sums[c][3] > 0) {
        centroids[c] = [
          sums[c][0] / sums[c][3],
          sums[c][1] / sums[c][3],
          sums[c][2] / sums[c][3],
        ];
      }
    }
  }
  return assignments;
}

export type SampleManifoldKind = 'gaussian_16d' | 'swiss_roll' | 'semantic_csv';

export function generateSampleManifoldText(kind: SampleManifoldKind): {
  title: string;
  text: string;
} {
  const rng = createRng(kind === 'gaussian_16d' ? 101 : kind === 'swiss_roll' ? 202 : 303);
  if (kind === 'gaussian_16d') {
    const dim = 16;
    const clusters = 8;
    const perCluster = 24;
    const vectors: number[][] = [];
    const labels: string[] = [];
    for (let c = 0; c < clusters; c++) {
      const center = Array.from({ length: dim }, (_, d) =>
        Number((Math.sin((c + 1) * (d + 1) * 0.7) * 2.4).toFixed(4))
      );
      for (let j = 0; j < perCluster; j++) {
        const vec = center.map((v) => Number((v + (rng() - 0.5) * 0.9).toFixed(4)));
        vectors.push(vec);
        labels.push(`g${c}_pt${j}`);
      }
    }
    return {
      title: '16D Gaussian Clusters (192 pts)',
      text: JSON.stringify({ labels, vectors }),
    };
  }

  if (kind === 'swiss_roll') {
    const rows: string[] = ['label,x0,x1,x2,x3,x4,x5'];
    for (let i = 0; i < 180; i++) {
      const t = 1.5 * Math.PI * (1 + 2 * (i / 180));
      const h = (rng() - 0.5) * 3.0;
      const x0 = Number((t * Math.cos(t)).toFixed(4));
      const x1 = Number(h.toFixed(4));
      const x2 = Number((t * Math.sin(t)).toFixed(4));
      const x3 = Number((Math.sin(t * 0.5) * 1.4).toFixed(4));
      const x4 = Number((Math.cos(t * 0.5) * 1.4).toFixed(4));
      const x5 = Number(((rng() - 0.5) * 0.4).toFixed(4));
      rows.push(`roll_${i},${x0},${x1},${x2},${x3},${x4},${x5}`);
    }
    return {
      title: '6D Swiss Roll Manifold (180 pts CSV)',
      text: rows.join('\n'),
    };
  }

  // Semantic concept CSV
  const rows: string[] = ['word,tech,nature,space,arts,finance,bio'];
  const concepts: [string, number[]][] = [
    ['neural', [0.95, 0.05, 0.1, 0.05, 0.15, 0.25]],
    ['compiler', [0.98, 0.02, 0.05, 0.02, 0.05, 0.02]],
    ['tensor', [0.92, 0.02, 0.2, 0.04, 0.1, 0.05]],
    ['kernel', [0.94, 0.05, 0.04, 0.02, 0.05, 0.04]],
    ['forest', [0.05, 0.96, 0.05, 0.12, 0.02, 0.72]],
    ['river', [0.02, 0.94, 0.05, 0.15, 0.04, 0.45]],
    ['glacier', [0.02, 0.92, 0.18, 0.1, 0.01, 0.28]],
    ['canopy', [0.04, 0.95, 0.04, 0.1, 0.02, 0.75]],
    ['orbit', [0.22, 0.06, 0.96, 0.08, 0.05, 0.04]],
    ['pulsar', [0.15, 0.05, 0.98, 0.06, 0.02, 0.02]],
    ['nebula', [0.1, 0.12, 0.95, 0.22, 0.02, 0.04]],
    ['rocket', [0.45, 0.04, 0.91, 0.05, 0.14, 0.02]],
    ['sonata', [0.05, 0.1, 0.05, 0.96, 0.04, 0.04]],
    ['canvas', [0.12, 0.15, 0.05, 0.94, 0.08, 0.04]],
    ['cello', [0.04, 0.12, 0.04, 0.95, 0.04, 0.05]],
    ['fresco', [0.05, 0.14, 0.04, 0.93, 0.06, 0.04]],
    ['ledger', [0.42, 0.02, 0.02, 0.04, 0.94, 0.02]],
    ['bond', [0.12, 0.02, 0.02, 0.04, 0.96, 0.02]],
    ['equity', [0.15, 0.02, 0.02, 0.04, 0.95, 0.02]],
    ['option', [0.2, 0.02, 0.02, 0.04, 0.92, 0.02]],
    ['genome', [0.28, 0.4, 0.05, 0.04, 0.05, 0.96]],
    ['enzyme', [0.15, 0.35, 0.04, 0.02, 0.04, 0.95]],
    ['cell', [0.18, 0.38, 0.04, 0.04, 0.05, 0.94]],
    ['mitosis', [0.1, 0.32, 0.04, 0.02, 0.02, 0.97]],
  ];
  for (const [name, base] of concepts) {
    for (let rep = 0; rep < 4; rep++) {
      const suffix = rep === 0 ? name : `${name}_${rep}`;
      const vals = base.map((x) => Number((x + (rng() - 0.5) * 0.12).toFixed(4)));
      rows.push(`${suffix},${vals.join(',')}`);
    }
  }
  return {
    title: '6D Semantic Concepts (96 words CSV)',
    text: rows.join('\n'),
  };
}
