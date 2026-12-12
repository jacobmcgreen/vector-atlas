import type { BenchmarkSuite, Dataset3D, GraphTopology } from '../types/contracts';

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
    color: '#38BDF8',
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
    color: '#22D3EE',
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
      'vega', 'sirius', 'polaris', 'kepler', 'cassini', 'voyager', 'lagrange',
    ],
  },
  {
    id: 4,
    name: 'Quantum & Physics',
    color: '#A78BFA',
    center: [2.9, 0.45, 2.7],
    words: [
      'qubit', 'entangle', 'superpose', 'hamiltonian', 'eigenstate', 'wavefunction',
      'decohere', 'tunneling', 'boson', 'fermion', 'gluon', 'lepton', 'quark',
      'hadron', 'spinor', 'planck', 'dirac', 'schrodinger', 'heisenberg', 'fourier',
      'harmonic', 'oscillator', 'resonance', 'interference', 'diffraction', 'refraction',
      'polarization', 'photon', 'laser', 'cavity', 'cryogenic', 'superconduct',
      'fluxon', 'josephson', 'entropy', 'enthalpy', 'boltzmann', 'partition',
      'ergodic', 'gauge', 'symmetry', 'noether', 'lagrangian', 'momentum',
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
      'ribbed_vault', 'cupola', 'rotunda', 'oculus', 'atrium', 'clere_story',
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
];

let cachedDataset: Dataset3D | null = null;

/**
 * Generates a deterministic 440-word 3D clustered dataset with authentic HNSW
 * multi-layer skip topology (Layers 0..3) for immediate zero-backend rendering
 * before/alongside live Rust WASM + JSON data.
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
      const x = cluster.center[0] + gaussian(rng) * 0.72;
      const y = cluster.center[1] + gaussian(rng) * 0.34;
      const z = cluster.center[2] + gaussian(rng) * 0.72;
      coords3d.push([Number(x.toFixed(4)), Number(y.toFixed(4)), Number(z.toFixed(4))]);
    }
  }

  const count = labels.length;
  const maxLayer = 3;
  const nodeMaxLayer: number[] = new Array(count).fill(0);

  // Assign HNSW-like exponential layer distribution (~1/e^l)
  for (let i = 0; i < count; i++) {
    const u = Math.max(1e-6, rng());
    const l = Math.min(maxLayer, Math.floor(-Math.log(u) * 0.56));
    nodeMaxLayer[i] = l;
  }

  // Ensure at least 6 nodes at top layer for rich upper-layer routing
  const apexCandidates = [0, 44, 88, 132, 176, 220, 264, 308];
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
      // Sort neighbors by spatial distance (fast for ~440 nodes)
      const nearest: { v: number; d: number }[] = [];
      for (const v of activeNodes) {
        if (v === u) continue;
        nearest.push({ v, d: distSq(u, v) });
      }
      nearest.sort((a, b) => a.d - b.d);

      const chosen = nearest.slice(0, targetDeg);
      // Add 1 small-world long-range bridge edge on Layer 0/1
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
    name: 'semantic-vocab-440 (fallback)',
    dim: 128,
    metric: 'cosine',
    count,
    labels,
    coords3d,
    clusters,
    topology,
  };

  return cachedDataset;
}

export const FALLBACK_BENCHMARKS: BenchmarkSuite = {
  dataset_name: 'semantic-10k-128d (fallback preview)',
  num_vectors: 10_000,
  num_queries: 200,
  dim: 128,
  metric: 'Cosine',
  hardware: 'Reference Baseline (loading ann-bench JSON...)',
  generated_at: '2026-12-12T00:00:00Z',
  points: [
    // Brute-Force SIMD
    {
      algorithm: 'brute_force',
      param_name: 'exact',
      param_value: 1,
      recall_at_10: 1.0,
      qps: 425,
      avg_latency_ms: 2.35,
      avg_distance_evals: 10_000,
      memory_bytes: 5_120_000,
      build_time_ms: 14,
    },
    // HNSW (M=16, ef_construction=200)
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 10,
      recall_at_10: 0.785,
      qps: 14_800,
      avg_latency_ms: 0.068,
      avg_distance_evals: 112,
      memory_bytes: 7_290_000,
      build_time_ms: 680,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 20,
      recall_at_10: 0.892,
      qps: 10_400,
      avg_latency_ms: 0.096,
      avg_distance_evals: 178,
      memory_bytes: 7_290_000,
      build_time_ms: 680,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 40,
      recall_at_10: 0.956,
      qps: 6_550,
      avg_latency_ms: 0.153,
      avg_distance_evals: 286,
      memory_bytes: 7_290_000,
      build_time_ms: 680,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 64,
      recall_at_10: 0.981,
      qps: 4_480,
      avg_latency_ms: 0.223,
      avg_distance_evals: 412,
      memory_bytes: 7_290_000,
      build_time_ms: 680,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 100,
      recall_at_10: 0.993,
      qps: 3_020,
      avg_latency_ms: 0.331,
      avg_distance_evals: 590,
      memory_bytes: 7_290_000,
      build_time_ms: 680,
    },
    {
      algorithm: 'hnsw',
      param_name: 'ef_search',
      param_value: 160,
      recall_at_10: 0.998,
      qps: 1_960,
      avg_latency_ms: 0.51,
      avg_distance_evals: 845,
      memory_bytes: 7_290_000,
      build_time_ms: 680,
    },
    // Vamana (R=32, alpha=1.2)
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 16,
      recall_at_10: 0.764,
      qps: 13_400,
      avg_latency_ms: 0.075,
      avg_distance_evals: 128,
      memory_bytes: 6_400_000,
      build_time_ms: 910,
    },
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 32,
      recall_at_10: 0.884,
      qps: 9_120,
      avg_latency_ms: 0.11,
      avg_distance_evals: 210,
      memory_bytes: 6_400_000,
      build_time_ms: 910,
    },
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 64,
      recall_at_10: 0.958,
      qps: 5_380,
      avg_latency_ms: 0.186,
      avg_distance_evals: 342,
      memory_bytes: 6_400_000,
      build_time_ms: 910,
    },
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 100,
      recall_at_10: 0.984,
      qps: 3_620,
      avg_latency_ms: 0.276,
      avg_distance_evals: 498,
      memory_bytes: 6_400_000,
      build_time_ms: 910,
    },
    {
      algorithm: 'vamana',
      param_name: 'L',
      param_value: 160,
      recall_at_10: 0.996,
      qps: 2_310,
      avg_latency_ms: 0.433,
      avg_distance_evals: 740,
      memory_bytes: 6_400_000,
      build_time_ms: 910,
    },
    // IVF-PQ (nlist=128, M=16, 8-bit codes)
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 1,
      recall_at_10: 0.562,
      qps: 26_500,
      avg_latency_ms: 0.038,
      avg_distance_evals: 206,
      memory_bytes: 394_240,
      build_time_ms: 420,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 2,
      recall_at_10: 0.694,
      qps: 18_200,
      avg_latency_ms: 0.055,
      avg_distance_evals: 284,
      memory_bytes: 394_240,
      build_time_ms: 420,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 4,
      recall_at_10: 0.805,
      qps: 11_400,
      avg_latency_ms: 0.088,
      avg_distance_evals: 440,
      memory_bytes: 394_240,
      build_time_ms: 420,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 8,
      recall_at_10: 0.878,
      qps: 6_400,
      avg_latency_ms: 0.156,
      avg_distance_evals: 752,
      memory_bytes: 394_240,
      build_time_ms: 420,
    },
    {
      algorithm: 'ivf_pq',
      param_name: 'nprobe',
      param_value: 16,
      recall_at_10: 0.918,
      qps: 3_420,
      avg_latency_ms: 0.292,
      avg_distance_evals: 1_376,
      memory_bytes: 394_240,
      build_time_ms: 420,
    },
  ],
};
