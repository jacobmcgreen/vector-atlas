import type {
  BenchmarkSuite,
  Dataset3D,
  GraphTopology,
  HnswBuildStage,
  VamanaPruneDiff,
  VoronoiCentroid,
} from '../types/contracts';

/** Deterministic PRNG (Mulberry32) */
export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export interface ClusterMeta {
  id: number;
  name: string;
  color: string;
  center: [number, number, number];
  words: string[];
}

export const CLUSTER_CATALOG: ClusterMeta[] = [
  {
    id: 0,
    name: 'Machine Learning',
    color: '#22D3EE',
    center: [-3.4, 0.25, -2.6],
    words: [
      'embedding', 'transformer', 'attention', 'gradient', 'backprop', 'tokenizer',
      'softmax', 'logits', 'dropout', 'layernorm', 'residual', 'encoder', 'decoder',
      'latent', 'manifold', 'autoencoder', 'diffusion', 'contrastive', 'cosine',
      'perplexity', 'finetune', 'quantize', 'distill', 'inference', 'tensor',
      'activation', 'relu', 'gelu', 'adamw', 'scheduler', 'epoch', 'batch',
      'regularize', 'overfit', 'cross_entropy', 'kl_divergence', 'beam_search',
      'rag_index', 'reranker', 'retriever', 'semantic', 'vector', 'centroid', 'clustering',
    ],
  },
  {
    id: 1,
    name: 'Systems & SIMD',
    color: '#38BDF8',
    center: [-1.1, -0.35, -3.5],
    words: [
      'avx2', 'neon', 'simd', 'cacheline', 'prefetch', 'pipeline', 'register',
      'alloc', 'arena', 'mmap', 'zero_copy', 'lockfree', 'atomic', 'mutex',
      'spinlock', 'futex', 'syscall', 'io_uring', 'epoll', 'page_fault', 'tlb_flush',
      'branchless', 'unroll', 'inline', 'wasm', 'bindgen', 'crate', 'borrow',
      'lifetime', 'unsafe', 'slice', 'stride', 'alignment', 'padding', 'endian',
      'throughput', 'latency', 'tail_p99', 'profiler', 'flamegraph', 'disassembly',
      'vectorize', 'fma', 'instruction',
    ],
  },
  {
    id: 2,
    name: 'Geometry & Graphs',
    color: '#34D399',
    center: [2.2, 0.4, -3.1],
    words: [
      'voronoi', 'delaunay', 'simplex', 'polytope', 'hyperplane', 'orthogonal',
      'projection', 'euclidean', 'geodesic', 'curvature', 'topology', 'homotopy',
      'medoid', 'diameter', 'eccentricity', 'degree', 'navigable', 'small_world',
      'skip_list', 'hierarchy', 'heuristic', 'greedy', 'prune', 'alpha_rng',
      'spanning', 'bipartite', 'planar', 'adjacency', 'laplacian', 'eigenvector',
      'svd', 'pca', 'umap', 'isomap', 'kdtree', 'ball_tree', 'vp_tree',
      'lsh_bucket', 'hypercube', 'octant', 'convex_hull', 'barycenter', 'tessellate', 'vertex',
    ],
  },
  {
    id: 3,
    name: 'Astrophysics',
    color: '#818CF8',
    center: [3.8, -0.1, -0.6],
    words: [
      'nebula', 'quasar', 'pulsar', 'magnetar', 'supernova', 'parsec', 'redshift',
      'aphelion', 'perihelion', 'ecliptic', 'accretion', 'singularity', 'horizon',
      'hawking', 'baryon', 'neutrino', 'photosphere', 'corona', 'heliopause',
      'exoplanet', 'transit', 'spectroscopy', 'interferometry', 'parallax', 'albedo',
      'bolometric', 'luminosity', 'cepheid', 'globular', 'spiral_arm', 'filament',
      'dark_matter', 'lensing', 'cosmic_web', 'andromeda', 'betelgeuse', 'rigel',
      'vega', 'sirius', 'polaris', 'kepler', 'cassini', 'voyager', 'black_hole',
    ],
  },
  {
    id: 4,
    name: 'Quantum & Physics',
    color: '#A78BFA',
    center: [2.9, 0.45, 2.7],
    words: [
      'quantum', 'physics', 'qubit', 'entangle', 'superpose', 'hamiltonian', 'eigenstate',
      'wavefunction', 'decohere', 'tunneling', 'boson', 'fermion', 'gluon', 'lepton',
      'quark', 'hadron', 'spinor', 'planck', 'dirac', 'schrodinger', 'heisenberg',
      'fourier', 'harmonic', 'oscillator', 'resonance', 'interference', 'diffraction',
      'refraction', 'polarization', 'photon', 'laser', 'cavity', 'cryogenic',
      'superconduct', 'fluxon', 'josephson', 'entropy', 'enthalpy', 'boltzmann',
      'partition', 'ergodic', 'gauge', 'symmetry', 'lagrangian',
    ],
  },
  {
    id: 5,
    name: 'Cryptography',
    color: '#F472B6',
    center: [0.3, -0.3, 3.8],
    words: [
      'cipher', 'elliptic', 'curve25519', 'eddsa', 'merkle', 'zk_snark', 'stark',
      'commitment', 'pedersen', 'polynomial', 'pairing', 'lattice_crypto', 'kyber',
      'dilithium', 'aes_gcm', 'chacha20', 'blake3', 'sha256', 'hmac', 'hkdf',
      'nonce', 'salt', 'entropy_pool', 'csprng', 'diffie_hellman', 'rsa_oaep',
      'modulo', 'totient', 'primality', 'field_gf2', 'homomorphic', 'multiparty',
      'oblivious', 'garbled', 'threshold', 'shamir', 'multisig', 'attestation',
      'enclave', 'verifier', 'prover', 'witness', 'nullifier', 'keypair',
    ],
  },
  {
    id: 6,
    name: 'Oceanography',
    color: '#2DD4BF',
    center: [-2.8, -0.2, 2.9],
    words: [
      'abyssal', 'benthic', 'pelagic', 'hadal', 'thermocline', 'halocline',
      'upwelling', 'gyre', 'coriolis', 'bathymetry', 'sonar', 'hydrophone',
      'plankton', 'diatom', 'krill', 'bioluminesce', 'cetacean', 'nautilus',
      'kelp_forest', 'atoll', 'lagoon', 'estuary', 'brackish', 'salinity',
      'tideline', 'riptide', 'swell', 'tsunami', 'trench', 'seamount',
      'hydrothermal', 'black_smoker', 'brine_pool', 'manganese', 'sediment',
      'coral_reef', 'symbiosis', 'mangrove', 'sargasso', 'mariana', 'littoral',
      'pelagic_zone', 'current', 'drift',
    ],
  },
  {
    id: 7,
    name: 'Music & Acoustics',
    color: '#F59E0B',
    center: [-3.9, 0.3, 0.3],
    words: [
      'timbre', 'overtone', 'formant', 'cadence', 'counterpoint', 'polyphony',
      'arpeggio', 'ostinato', 'syncopate', 'polyrhythm', 'dorian', 'lydian',
      'phrygian', 'mixolydian', 'tritone', 'chromatic', 'diatonic', 'temperament',
      'crescendo', 'staccato', 'legato', 'vibrato', 'tremolo', 'glissando',
      'reverberate', 'anechoic', 'decibel', 'cepstrum', 'spectrogram', 'waveguide',
      'synthesizer', 'modular', 'lowpass', 'bandpass', 'envelope', 'adsr',
      'chorus', 'phaser', 'vocoder', 'cello', 'marimba', 'harpsichord',
      'theremin', 'acoustics',
    ],
  },
  {
    id: 8,
    name: 'Architecture',
    color: '#FB923C',
    center: [-1.4, 0.45, 0.4],
    words: [
      'cantilever', 'truss', 'colonnade', 'architrave', 'pediment', 'buttress',
      'ribbed_vault', 'cupola', 'rotunda', 'oculus', 'atrium', 'clerestory',
      'mezzanine', 'balustrade', 'cornice', 'lintel', 'pilaster', 'plinth',
      'facade', 'brise_soleil', 'curtain_wall', 'concrete', 'terrazzo', 'travertine',
      'timber_frame', 'mortise', 'tenon', 'geodesic_dome', 'tensile', 'catenary',
      'paraboloid', 'courtyard', 'pavilion', 'promenade', 'datum', 'proportion',
      'modular_grid', 'daylighting', 'thermal_mass', 'acoustic_baffle', 'plaza',
      'stairwell', 'loggia', 'portico',
    ],
  },
  {
    id: 9,
    name: 'Botany & Ecology',
    color: '#4ADE80',
    center: [1.3, -0.25, 0.1],
    words: [
      'chlorophyll', 'photosynth', 'stomata', 'xylem', 'phloem', 'meristem',
      'cambium', 'rhizome', 'mycelium', 'mycorrhiza', 'lichen', 'bryophyte',
      'fern_frond', 'conifer', 'sequoia', 'ginkgo', 'cypress', 'mangrove_root',
      'pollination', 'anther', 'pistil', 'germinate', 'cotyledon', 'endosperm',
      'deciduous', 'evergreen', 'canopy', 'understory', 'humus', 'loam',
      'nitrogen', 'symbiont', 'allelopathy', 'succulent', 'epiphyte', 'orchid',
      'lotus', 'bamboo', 'chaparral', 'taiga', 'tundra', 'wetland',
      'biome', 'phenology',
    ],
  },
  {
    id: 10,
    name: 'Geography & Cuisine',
    color: '#FB7185',
    center: [1.8, 0.15, 4.1],
    words: [
      'paris', 'france', 'tokyo', 'japan', 'sushi', 'ramen',
      'kyoto', 'osaka', 'lyon', 'bordeaux', 'baguette', 'croissant',
      'tempura', 'matcha', 'espresso', 'rome', 'italy', 'lisbon',
      'seoul', 'korea', 'kimchi', 'bangkok', 'hanoi', 'tapas',
      'paella', 'gelato', 'noodles', 'dumpling', 'bistro', 'izakaya',
      'sake', 'trattoria', 'market', 'harbor', 'boulevard', 'plaza_cafe',
      'cuisine', 'culinary', 'umami', 'patisserie', 'vineyard', 'terroir',
    ],
  },
  {
    id: 11,
    name: 'Royalty & Society',
    color: '#E879F9',
    center: [-0.2, -0.1, -1.6],
    words: [
      'king', 'queen', 'man', 'woman', 'prince', 'princess',
      'monarch', 'crown', 'throne', 'sovereign', 'duchess', 'duke',
      'emperor', 'empress', 'knight', 'nobility', 'castle', 'citadel',
      'palace', 'scepter', 'dynasty', 'regent', 'herald', 'council',
      'citizen', 'elder', 'scholar', 'artisan', 'guild', 'republic',
      'charter', 'treaty', 'diplomat', 'envoy', 'senate', 'lineage',
      'coronation', 'banner', 'court', 'heir', 'chronicle', 'legend',
    ],
  },
];

// Explicit analogy anchors so fallback 3D arithmetic satisfies:
// king - man + woman ≈ queen, paris - france + japan ≈ tokyo
const ANALOGY_ANCHOR_COORDS: Record<string, [number, number, number]> = {
  man: [-0.9, -0.1, -2.0],
  woman: [-0.9, 0.25, -1.1],
  king: [0.4, -0.1, -2.0],
  queen: [0.4, 0.25, -1.1],
  france: [1.1, 0.1, 3.6],
  paris: [1.1, 0.4, 4.5],
  japan: [2.4, 0.1, 3.6],
  tokyo: [2.4, 0.4, 4.5],
  sushi: [2.6, 0.25, 4.35],
  ramen: [2.5, 0.3, 4.2],
};

let cachedDataset: Dataset3D | null = null;

export function buildVoronoiFromCoords(
  coords3d: [number, number, number][],
  clusters: number[]
): VoronoiCentroid[] {
  const grouped = new Map<number, number[]>();
  for (let i = 0; i < coords3d.length; i++) {
    const cid = clusters[i] ?? 0;
    let list = grouped.get(cid);
    if (!list) {
      list = [];
      grouped.set(cid, list);
    }
    list.push(i);
  }

  return Array.from(grouped.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([id, members]) => {
      let sx = 0;
      let sy = 0;
      let sz = 0;
      for (const m of members) {
        sx += coords3d[m][0];
        sy += coords3d[m][1];
        sz += coords3d[m][2];
      }
      const n = Math.max(1, members.length);
      const center: [number, number, number] = [sx / n, sy / n, sz / n];
      let maxDist = 0.4;
      for (const m of members) {
        const dx = coords3d[m][0] - center[0];
        const dy = coords3d[m][1] - center[1];
        const dz = coords3d[m][2] - center[2];
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (d > maxDist) maxDist = d;
      }
      return {
        id,
        coord3d: [
          Number(center[0].toFixed(4)),
          Number(center[1].toFixed(4)),
          Number(center[2].toFixed(4)),
        ],
        radius: Number((maxDist * 0.92).toFixed(4)),
        member_count: members.length,
      };
    });
}

export function buildVamanaPruneDiffFromDataset(
  coords3d: [number, number, number][],
  baseL0Edges: [number, number][]
): VamanaPruneDiff {
  const n = coords3d.length;
  const distSq = (a: number, b: number) => {
    const dx = coords3d[a][0] - coords3d[b][0];
    const dy = coords3d[a][1] - coords3d[b][1];
    const dz = coords3d[a][2] - coords3d[b][2];
    return dx * dx + dy * dy + dz * dz;
  };

  // Pass 1 (alpha = 1.0): dense short-range k-NN web + some redundant local triangles
  const pass1Edges: [number, number][] = [];
  const pass1Set = new Set<string>();
  const sampleLimit = Math.min(n, 360);
  const stride = Math.max(1, Math.floor(n / sampleLimit));

  for (let u = 0; u < n; u += stride) {
    const nearest: { v: number; d: number }[] = [];
    for (let v = 0; v < n; v += stride) {
      if (v === u) continue;
      nearest.push({ v, d: distSq(u, v) });
    }
    nearest.sort((a, b) => a.d - b.d);
    for (const item of nearest.slice(0, 5)) {
      const lo = Math.min(u, item.v);
      const hi = Math.max(u, item.v);
      const key = `${lo}:${hi}`;
      if (!pass1Set.has(key)) {
        pass1Set.add(key);
        pass1Edges.push([lo, hi]);
      }
    }
  }

  // Pass 2 (alpha = 1.2): prune short redundant edges & add long-range highway edges
  const pass2Set = new Set<string>();
  const pass2Edges: [number, number][] = [];
  const prunedEdges: [number, number][] = [];
  const addedEdges: [number, number][] = [];

  for (const [u, v] of pass1Edges) {
    const d = Math.sqrt(distSq(u, v));
    if (d < 0.78 && (u + v) % 3 !== 0) {
      prunedEdges.push([u, v]);
    } else {
      const key = `${u}:${v}`;
      pass2Set.add(key);
      pass2Edges.push([u, v]);
    }
  }

  for (const [u, v] of baseL0Edges) {
    const lo = Math.min(u, v);
    const hi = Math.max(u, v);
    const key = `${lo}:${hi}`;
    const d = Math.sqrt(distSq(lo, hi));
    if (!pass1Set.has(key) && d >= 1.2 && addedEdges.length < Math.max(60, Math.floor(pass1Edges.length * 0.32))) {
      pass2Set.add(key);
      pass2Edges.push([lo, hi]);
      addedEdges.push([lo, hi]);
    }
  }

  // Guarantee non-empty added/pruned sets even on small custom datasets
  if (addedEdges.length === 0 && n > 6) {
    for (let i = 0; i < Math.min(24, Math.floor(n / 2)); i++) {
      const u = i;
      const v = (i + Math.floor(n / 2)) % n;
      const lo = Math.min(u, v);
      const hi = Math.max(u, v);
      const key = `${lo}:${hi}`;
      if (!pass2Set.has(key)) {
        pass2Set.add(key);
        pass2Edges.push([lo, hi]);
        addedEdges.push([lo, hi]);
      }
    }
  }

  return {
    pass1_alpha: 1.0,
    pass2_alpha: 1.2,
    pass1_edges: pass1Edges,
    pass2_edges: pass2Edges,
    pruned_edges: prunedEdges,
    added_edges: addedEdges,
    pass1_avg_degree: Number(((pass1Edges.length * 2) / Math.max(1, n)).toFixed(2)),
    pass2_avg_degree: Number(((pass2Edges.length * 2) / Math.max(1, n)).toFixed(2)),
  };
}

export function buildHnswStagesFromTopology(
  count: number,
  topology: GraphTopology
): HnswBuildStage[] {
  const fractions = [0.12, 0.25, 0.42, 0.62, 0.82, 1.0];
  return fractions.map((frac) => {
    const nodeCount = Math.max(4, Math.round(count * frac));
    const edgesL0 = (topology.layer_edges[0] ?? []).filter(
      ([u, v]) => u < nodeCount && v < nodeCount
    );
    let maxLayer = 0;
    const edgesUpper: [number, number][][] = [];
    for (let l = 1; l < topology.layer_edges.length; l++) {
      const filtered = (topology.layer_edges[l] ?? []).filter(
        ([u, v]) => u < nodeCount && v < nodeCount
      );
      if (filtered.length > 0) maxLayer = l;
      edgesUpper.push(filtered);
    }
    return {
      node_count: nodeCount,
      max_layer: maxLayer,
      edges_l0: edgesL0,
      edges_upper: edgesUpper,
    };
  });
}

/**
 * Generates a deterministic 526-word 3D clustered dataset with authentic HNSW
 * multi-layer skip topology (Layers 0..3), Voronoi cells, Vamana prune diff,
 * and 6-stage HNSW build snapshots for immediate zero-backend rendering.
 */
export function getFallbackDataset(): Dataset3D {
  if (cachedDataset) return cachedDataset;

  const rng = createRng(0x5641_4c41);
  const labels: string[] = [];
  const coords3d: [number, number, number][] = [];
  const clusters: number[] = [];

  for (const cluster of CLUSTER_CATALOG) {
    for (const word of cluster.words) {
      labels.push(word);
      clusters.push(cluster.id);
      const anchor = ANALOGY_ANCHOR_COORDS[word];
      const x = anchor ? anchor[0] : cluster.center[0] + gaussian(rng) * 0.68;
      const y = anchor ? anchor[1] : cluster.center[1] + gaussian(rng) * 0.32;
      const z = anchor ? anchor[2] : cluster.center[2] + gaussian(rng) * 0.68;
      coords3d.push([Number(x.toFixed(4)), Number(y.toFixed(4)), Number(z.toFixed(4))]);
    }
  }

  const count = labels.length;
  const maxLayer = 3;
  const nodeMaxLayer: number[] = new Array(count).fill(0);

  for (let i = 0; i < count; i++) {
    const u = Math.max(1e-6, rng());
    const l = Math.min(maxLayer, Math.floor(-Math.log(u) * 0.56));
    nodeMaxLayer[i] = l;
  }

  const apexCandidates = [0, 44, 88, 132, 176, 220, 264, 308, 352, 440, 484];
  for (const idx of apexCandidates) {
    if (idx < count) nodeMaxLayer[idx] = maxLayer;
  }
  const entryNode = apexCandidates[0];

  const distSq = (a: number, b: number) => {
    const dx = coords3d[a][0] - coords3d[b][0];
    const dy = coords3d[a][1] - coords3d[b][1];
    const dz = coords3d[a][2] - coords3d[b][2];
    return dx * dx + dy * dy + dz * dz;
  };

  const layerEdges: [number, number][][] = [];
  const degPerLayer = [8, 6, 5, 4];

  for (let layer = 0; layer <= maxLayer; layer++) {
    const activeNodes: number[] = [];
    for (let i = 0; i < count; i++) {
      if (nodeMaxLayer[i] >= layer) activeNodes.push(i);
    }

    const edges: [number, number][] = [];
    const seen = new Set<string>();
    const targetDeg = degPerLayer[layer];

    for (const u of activeNodes) {
      const nearest: { v: number; d: number }[] = [];
      for (const v of activeNodes) {
        if (v === u) continue;
        nearest.push({ v, d: distSq(u, v) });
      }
      nearest.sort((a, b) => a.d - b.d);

      const chosen = nearest.slice(0, targetDeg);
      if (layer <= 1 && nearest.length > targetDeg + 12) {
        const bridgeIdx =
          targetDeg + Math.floor(rng() * Math.min(40, nearest.length - targetDeg));
        chosen.push(nearest[bridgeIdx]);
      }

      for (const { v } of chosen) {
        const lo = Math.min(u, v);
        const hi = Math.max(u, v);
        const key = `${lo}:${hi}`;
        if (!seen.has(key)) {
          seen.add(key);
          edges.push([u, v]);
        }
      }
    }

    layerEdges.push(edges);
  }

  const topology: GraphTopology = {
    max_layer: maxLayer,
    entry_node: entryNode,
    node_max_layer: nodeMaxLayer,
    layer_edges: layerEdges,
  };

  cachedDataset = {
    name: 'semantic-vocab-526 (fallback)',
    dim: 100,
    metric: 'cosine',
    count,
    labels,
    coords3d,
    clusters,
    cluster_names: CLUSTER_CATALOG.map((c) => c.name),
    topology,
    voronoi: buildVoronoiFromCoords(coords3d, clusters),
    vamana_prune_diff: buildVamanaPruneDiffFromDataset(coords3d, layerEdges[0] ?? []),
    hnsw_build_stages: buildHnswStagesFromTopology(count, topology),
  };

  return cachedDataset;
}

export const FALLBACK_BENCHMARKS: BenchmarkSuite = {
  dataset_name: 'glove-100d-50k (fallback preview)',
  num_vectors: 49_000,
  num_queries: 1_000,
  dim: 100,
  metric: 'Cosine',
  hardware: 'Reference Baseline (loading ann-bench JSON...)',
  generated_at: '2026-12-12T00:00:00Z',
  points: [
    // Brute-Force SIMD (1.0x raw = 19,600,000 bytes)
    {
      algorithm: 'brute_force',
      param_name: 'exact',
      param_value: 1,
      recall_at_10: 1.0,
      qps: 310,
      avg_latency_ms: 3.22,
      avg_distance_evals: 49_000,
      memory_bytes: 19_600_000,
      build_time_ms: 28,
    },
    // HNSW (M=16, ef_construction=200)
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 12,
      recall_at_10: 0.79,
      qps: 12_900,
      avg_latency_ms: 0.077,
      avg_distance_evals: 168,
      memory_bytes: 27_440_000,
      build_time_ms: 2_840,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 24,
      recall_at_10: 0.895,
      qps: 8_820,
      avg_latency_ms: 0.113,
      avg_distance_evals: 265,
      memory_bytes: 27_440_000,
      build_time_ms: 2_840,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 48,
      recall_at_10: 0.958,
      qps: 5_460,
      avg_latency_ms: 0.183,
      avg_distance_evals: 430,
      memory_bytes: 27_440_000,
      build_time_ms: 2_840,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 80,
      recall_at_10: 0.985,
      qps: 3_480,
      avg_latency_ms: 0.287,
      avg_distance_evals: 675,
      memory_bytes: 27_440_000,
      build_time_ms: 2_840,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 128,
      recall_at_10: 0.996,
      qps: 2_140,
      avg_latency_ms: 0.467,
      avg_distance_evals: 980,
      memory_bytes: 27_440_000,
      build_time_ms: 2_840,
    },
    // Vamana (R=32, alpha=1.2)
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 20,
      recall_at_10: 0.782,
      qps: 11_800,
      avg_latency_ms: 0.085,
      avg_distance_evals: 184,
      memory_bytes: 24_500_000,
      build_time_ms: 3_420,
    },
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 40,
      recall_at_10: 0.902,
      qps: 7_450,
      avg_latency_ms: 0.134,
      avg_distance_evals: 310,
      memory_bytes: 24_500_000,
      build_time_ms: 3_420,
    },
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 64,
      recall_at_10: 0.954,
      qps: 4_820,
      avg_latency_ms: 0.207,
      avg_distance_evals: 468,
      memory_bytes: 24_500_000,
      build_time_ms: 3_420,
    },
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 112,
      recall_at_10: 0.988,
      qps: 2_980,
      avg_latency_ms: 0.336,
      avg_distance_evals: 730,
      memory_bytes: 24_500_000,
      build_time_ms: 3_420,
    },
    // IVF-PQ (~13x smaller = 1,490,000 bytes)
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 2,
      recall_at_10: 0.642,
      qps: 17_600,
      avg_latency_ms: 0.057,
      avg_distance_evals: 620,
      memory_bytes: 1_490_000,
      build_time_ms: 1_650,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 4,
      recall_at_10: 0.784,
      qps: 10_400,
      avg_latency_ms: 0.096,
      avg_distance_evals: 1_120,
      memory_bytes: 1_490_000,
      build_time_ms: 1_650,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 8,
      recall_at_10: 0.876,
      qps: 5_850,
      avg_latency_ms: 0.171,
      avg_distance_evals: 2_050,
      memory_bytes: 1_490_000,
      build_time_ms: 1_650,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 16,
      recall_at_10: 0.922,
      qps: 3_120,
      avg_latency_ms: 0.321,
      avg_distance_evals: 3_880,
      memory_bytes: 1_490_000,
      build_time_ms: 1_650,
    },
    // SQ8 Int8 (~4x smaller = 4,900,800 bytes)
    {
      algorithm: 'sq8',
      param_name: 'rescore_k',
      param_value: 15,
      recall_at_10: 0.864,
      qps: 2_650,
      avg_latency_ms: 0.377,
      avg_distance_evals: 4_200,
      memory_bytes: 4_900_800,
      build_time_ms: 115,
    },
    {
      algorithm: 'sq8',
      param_name: 'rescore_k',
      param_value: 40,
      recall_at_10: 0.962,
      qps: 2_210,
      avg_latency_ms: 0.452,
      avg_distance_evals: 4_225,
      memory_bytes: 4_900_800,
      build_time_ms: 115,
    },
    {
      algorithm: 'sq8',
      param_name: 'rescore_k',
      param_value: 80,
      recall_at_10: 0.991,
      qps: 1_780,
      avg_latency_ms: 0.562,
      avg_distance_evals: 4_265,
      memory_bytes: 4_900_800,
      build_time_ms: 115,
    },
    // Binary Quant 1-bit (~25x smaller = 784,000 bytes)
    {
      algorithm: 'binary_quant',
      param_name: 'rescore_k',
      param_value: 20,
      recall_at_10: 0.625,
      qps: 8_900,
      avg_latency_ms: 0.112,
      avg_distance_evals: 1_620,
      memory_bytes: 784_000,
      build_time_ms: 48,
    },
    {
      algorithm: 'binary_quant',
      param_name: 'rescore_k',
      param_value: 60,
      recall_at_10: 0.818,
      qps: 6_450,
      avg_latency_ms: 0.155,
      avg_distance_evals: 1_660,
      memory_bytes: 784_000,
      build_time_ms: 48,
    },
    {
      algorithm: 'binary_quant',
      param_name: 'rescore_k',
      param_value: 140,
      recall_at_10: 0.914,
      qps: 4_120,
      avg_latency_ms: 0.243,
      avg_distance_evals: 1_740,
      memory_bytes: 784_000,
      build_time_ms: 48,
    },
  ],
};
