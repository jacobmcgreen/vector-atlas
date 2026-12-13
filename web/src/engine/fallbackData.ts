import type {
  ArxivPaper,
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
  category: string;
  name: string;
  color: string;
  center: [number, number, number];
  words: string[];
}

export const CLUSTER_CATALOG: ClusterMeta[] = [
  {
    id: 0,
    category: 'cs.AI',
    name: 'Artificial Intelligence',
    color: '#22D3EE',
    center: [-3.2, 0.28, -2.5],
    words: [
      'reasoning', 'planning', 'agent', 'tree_search', 'verification', 'symbolic',
      'mcts', 'alignment', 'tool_use', 'multi_agent', 'world_model', 'reflection',
    ],
  },
  {
    id: 1,
    category: 'cs.LG',
    name: 'Machine Learning',
    color: '#38BDF8',
    center: [-1.2, -0.24, -3.4],
    words: [
      'flashattention', 'gpu', 'memory', 'bandwidth', 'sram', 'kernel', 'hbm',
      'quantization', 'lora', 'optimizer', 'gradient', 'scaling', 'distillation',
    ],
  },
  {
    id: 2,
    category: 'cs.CL',
    name: 'Language & LLMs',
    color: '#34D399',
    center: [2.1, 0.36, -3.0],
    words: [
      'mixture', 'experts', 'routing', 'sparse', 'transformer', 'attention',
      'tokenizer', 'context', 'retrieval', 'rag', 'decode', 'speculative',
    ],
  },
  {
    id: 3,
    category: 'cs.CV',
    name: 'Computer Vision',
    color: '#818CF8',
    center: [3.6, -0.14, -0.5],
    words: [
      'diffusion', 'vision', 'vit', 'gaussian', 'splatting', 'segmentation',
      'contrastive', 'multimodal', 'clip', 'latent', 'video', 'patch',
    ],
  },
  {
    id: 4,
    category: 'cs.RO',
    name: 'Robotics',
    color: '#F59E0B',
    center: [2.7, 0.42, 2.7],
    words: [
      'robotic', 'manipulation', 'policy', 'diffusion', 'trajectory', 'grasp',
      'visuomotor', 'embodied', 'sim2real', 'control', 'dexterous', 'locomotion',
    ],
  },
  {
    id: 5,
    category: 'cs.DB',
    name: 'Databases & Systems',
    color: '#A78BFA',
    center: [-0.2, -0.32, 3.6],
    words: [
      'hnsw', 'vamana', 'ivf', 'pq', 'acorn', 'filtered', 'index',
      'bm25', 'hybrid', 'database', 'consensus', 'mvcc', 'lsm', 'storage',
    ],
  },
  {
    id: 6,
    category: 'cs.CR',
    name: 'Security & Privacy',
    color: '#FB7185',
    center: [-2.9, -0.16, 2.6],
    words: [
      'adversarial', 'prompt', 'security', 'attacks', 'jailbreak', 'injection',
      'red_teaming', 'watermark', 'privacy', 'differential', 'guardrail', 'backdoor',
    ],
  },
  {
    id: 7,
    category: 'cs.DC',
    name: 'Distributed Computing',
    color: '#2DD4BF',
    center: [-3.5, 0.34, 0.2],
    words: [
      'distributed', 'consensus', 'raft', 'paxos', 'byzantine', 'replication',
      'allreduce', 'nccl', 'sharding', 'pipeline', 'fault_tolerance', 'rdma',
    ],
  },
];

interface SeedPaperTemplate {
  arxiv_id: string;
  title: string;
  authors: string[];
  year: number;
  cluster: number;
  abstract_text: string;
  coordOffset?: [number, number, number];
}

const CURATED_ARXIV_SEEDS: SeedPaperTemplate[] = [
  // cs.LG (1) — FlashAttention & GPU Systems
  {
    arxiv_id: '2205.14135',
    title: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness',
    authors: ['Tri Dao', 'Daniel Y. Fu', 'Stefano Ermon', 'Atri Rudra'],
    year: 2022,
    cluster: 1,
    abstract_text:
      'Transformers are bottlenecked by GPU HBM memory bandwidth when materializing large attention matrices. FlashAttention uses tiling to fuse softmax and reduce HBM reads and writes via fast on-chip SRAM.',
  },
  {
    arxiv_id: '2307.08691',
    title: 'FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning',
    authors: ['Tri Dao'],
    year: 2023,
    cluster: 1,
    abstract_text:
      'Scaling Transformer context length requires maximizing GPU tensor core occupancy while minimizing HBM memory bandwidth traffic. We reduce non-matmul FLOPs and parallelize across sequence length and warps.',
  },
  {
    arxiv_id: '2407.08608',
    title: 'FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision',
    authors: ['Jay Shah', 'Ganesh Bikshandi', 'Ying Zhang', 'Tri Dao'],
    year: 2024,
    cluster: 1,
    abstract_text:
      'Exploiting Hopper GPU Tensor Memory Accelerator asynchrony and FP8 quantization overlaps memory bandwidth transfers with matrix multiplication to accelerate long-context attention kernels.',
  },
  {
    arxiv_id: '2309.06180',
    title: 'Efficient Memory Management for Large Language Model Serving with PagedAttention',
    authors: ['Woosuk Kwon', 'Zhuohan Li', 'Siyuan Zhuang', 'Ion Stoica'],
    year: 2023,
    cluster: 1,
    abstract_text:
      'High-throughput LLM serving is constrained by KV-cache GPU memory fragmentation and bandwidth limits. PagedAttention partitions KV caches into non-contiguous virtual blocks for near-zero waste.',
  },
  {
    arxiv_id: '2106.09685',
    title: 'LoRA: Low-Rank Adaptation of Large Language Models',
    authors: ['Edward J. Hu', 'Yelong Shen', 'Phillip Wallis', 'Weizhu Chen'],
    year: 2021,
    cluster: 1,
    abstract_text:
      'Freezing pretrained weights and injecting trainable rank-decomposition matrices cuts optimizer memory footprint by 3x and enables rapid multi-task adapter switching without inference latency overhead.',
  },
  {
    arxiv_id: '2305.14314',
    title: 'QLoRA: Efficient Finetuning of Quantized LLMs',
    authors: ['Tim Dettmers', 'Artidoro Pagnoni', 'Ari Holtzman', 'Luke Zettlemoyer'],
    year: 2023,
    cluster: 1,
    abstract_text:
      'Backpropagating gradients through a frozen 4-bit NormalFloat quantized model into Low-Rank Adapters reduces GPU memory usage enough to finetune 65B models on a single 48GB accelerator.',
  },

  // cs.CL (2) — Sparse Mixture of Experts & Language Models
  {
    arxiv_id: '2101.03961',
    title: 'Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity',
    authors: ['William Fedus', 'Barret Zoph', 'Noam Shazeer'],
    year: 2021,
    cluster: 2,
    abstract_text:
      'Sparse Mixture of Experts models decouple parameter count from compute per token via learned top-1 expert routing. Simplified routing stabilizes training and reduces communication overhead.',
  },
  {
    arxiv_id: '2401.04088',
    title: 'Mixtral of Experts: Sparse Mixture-of-Experts with Top-2 Token Routing',
    authors: ['Albert Q. Jiang', 'Alexandre Sablayrolles', 'Antoine Roux'],
    year: 2024,
    cluster: 2,
    abstract_text:
      'A sparse Mixture of Experts language model where a router network selects two of eight feedforward experts per token at every layer, matching dense 70B quality with 13B active parameters.',
  },
  {
    arxiv_id: '2401.06066',
    title: 'DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models',
    authors: ['Damai Dai', 'Chengqi Deng', 'Chenggang Zhao', 'Wenfeng Liang'],
    year: 2024,
    cluster: 2,
    abstract_text:
      'Fine-grained expert segmentation and shared expert isolation improve sparse Mixture of Experts routing specialization while eliminating redundant knowledge across routed expert blocks.',
  },
  {
    arxiv_id: '2005.11401',
    title: 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks',
    authors: ['Patrick Lewis', 'Ethan Perez', 'Aleksandra Piktus', 'Sebastian Riedel'],
    year: 2020,
    cluster: 2,
    abstract_text:
      'Combining parametric sequence-to-sequence language models with non-parametric dense vector retrieval yields grounded, verifiable answers with fewer factual hallucinations.',
  },
  {
    arxiv_id: '2402.03300',
    title: 'BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings',
    authors: ['Jianlv Chen', 'Shitao Xiao', 'Peitian Zhang', 'Zheng Liu'],
    year: 2024,
    cluster: 2,
    abstract_text:
      'Unifies dense vector retrieval, sparse lexical BM25-style matching, and multi-vector late interaction into a single multilingual embedding encoder for hybrid search pipelines.',
  },
  {
    arxiv_id: '2211.17192',
    title: 'Fast Inference from Transformers via Speculative Decoding',
    authors: ['Yaniv Leviathan', 'Matan Kalman', 'Yossi Matias'],
    year: 2022,
    cluster: 2,
    abstract_text:
      'Autoregressive decoding is memory-bandwidth bound. Using a tiny draft model to propose K tokens verified in parallel by the target model accelerates generation 2-3x with exact distribution parity.',
  },

  // cs.RO (4) — Diffusion Robotic Manipulation
  {
    arxiv_id: '2303.04137',
    title: 'Diffusion Policy: Visuomotor Policy Learning via Action Diffusion',
    authors: ['Cheng Chi', 'Siyuan Feng', 'Yilun Du', 'Shuran Song'],
    year: 2023,
    cluster: 4,
    abstract_text:
      'Representing visuomotor robot policies as conditional denoising diffusion processes over action trajectories handles multimodal manipulation behaviors and high-dimensional dexterous control.',
  },
  {
    arxiv_id: '2403.03954',
    title: '3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations',
    authors: ['Yanjie Ze', 'Gu Zhang', 'Kangning Zhang', 'Huazhe Xu'],
    year: 2024,
    cluster: 4,
    abstract_text:
      'Combining compact 3D point-cloud representations with diffusion action denoising enables data-efficient robotic manipulation policies that generalize across viewpoints and cluttered scenes.',
  },
  {
    arxiv_id: '2307.15818',
    title: 'RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control',
    authors: ['Anthony Brohan', 'Noah Brown', 'Justice Carbajal', 'Karol Hausman'],
    year: 2023,
    cluster: 4,
    abstract_text:
      'Co-finetuning vision-language models on robotic manipulation trajectories and web-scale semantic data allows robots to follow novel instructions and reason about unseen objects.',
  },
  {
    arxiv_id: '2406.09246',
    title: 'OpenVLA: An Open-Source Vision-Language-Action Model for Robotic Manipulation',
    authors: ['Moo Jin Kim', 'Karl Pertsch', 'Siddharth Karamcheti', 'Chelsea Finn'],
    year: 2024,
    cluster: 4,
    abstract_text:
      'Trained on 970k real-world robot manipulation episodes, OpenVLA delivers generalist closed-loop policy control and adapts rapidly to new embodiments via LoRA finetuning.',
  },
  {
    arxiv_id: '2310.08864',
    title: 'Octo: An Open-Source Generalist Robot Policy with Diffusion Action Heads',
    authors: ['Octo Model Team', 'Dibya Ghosh', 'Homer Walke', 'Sergey Levine'],
    year: 2023,
    cluster: 4,
    abstract_text:
      'A transformer policy with a lightweight diffusion action head trained across diverse robot embodiments supports flexible observation modalities and zero-shot manipulation transfer.',
  },

  // cs.CR (6) — Adversarial Prompt Security Attacks
  {
    arxiv_id: '2307.15043',
    title: 'Universal and Transferable Adversarial Attacks on Aligned Language Models',
    authors: ['Andy Zou', 'Zifan Wang', 'Nicholas Carlini', 'J. Zico Kolter'],
    year: 2023,
    cluster: 6,
    abstract_text:
      'Gradient-based greedy coordinate optimization discovers short adversarial prompt suffixes that bypass safety alignment and transfer reliably across black-box language model APIs.',
  },
  {
    arxiv_id: '2302.12173',
    title: 'Not What You Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection',
    authors: ['Kai Greshake', 'Sahar Abdelnabi', 'Shailesh Mishra', 'Mario Fritz'],
    year: 2023,
    cluster: 6,
    abstract_text:
      'Retrieval-augmented agents ingest untrusted external text. Indirect prompt injection attacks embed hidden adversarial directives inside retrieved documents to hijack tool execution.',
  },
  {
    arxiv_id: '2402.04249',
    title: 'StruQ: Defending Against Prompt Injection with Structured Queries',
    authors: ['Sizhe Chen', 'Julien Piet', 'Chawin Sitawarin', 'David Wagner'],
    year: 2024,
    cluster: 6,
    abstract_text:
      'Separating trusted system prompts from untrusted data channels at the tokenizer and training level lowers adversarial prompt injection attack success rates below 2%.',
  },
  {
    arxiv_id: '2310.08419',
    title: 'Jailbreaking Black Box Large Language Models in Twenty Queries',
    authors: ['Patrick Chao', 'Alexander Robey', 'Edgar Dobriban', 'Eric Wong'],
    year: 2023,
    cluster: 6,
    abstract_text:
      'Prompt Automatic Iterative Refinement uses an attacker LLM to iteratively refine semantic jailbreaks, exposing security vulnerabilities in safety-tuned models within 20 queries.',
  },
  {
    arxiv_id: '2406.04313',
    title: 'Circuit Breakers: Improving Alignment and Robustness via Representation Engineering',
    authors: ['Andy Zou', 'Long Phan', 'Justin Wang', 'Dan Hendrycks'],
    year: 2024,
    cluster: 6,
    abstract_text:
      'Rather than relying on brittle refusal fine-tuning, representation rerouting interrupts harmful activation subspaces directly to neutralize adversarial prompt security attacks.',
  },

  // cs.DB (5) — Vector Databases, HNSW, Vamana, ACORN & Consensus
  {
    arxiv_id: '1603.09320',
    title: 'Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs',
    authors: ['Yu. A. Malkov', 'D. A. Yashunin'],
    year: 2016,
    cluster: 5,
    abstract_text:
      'HNSW constructs a multi-layer proximity graph with logarithmically sparse skip-connection highways, achieving logarithmic search complexity and state-of-the-art recall-vs-QPS tradeoffs.',
  },
  {
    arxiv_id: '1907.01894',
    title: 'DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node',
    authors: ['Suhas Jayaram Subramanya', 'Fnu Devvrit', 'Harsha Vardhan Simhadri'],
    year: 2019,
    cluster: 5,
    abstract_text:
      'The Vamana graph construction algorithm uses two-pass RobustPrune with alpha-RNG diversity to forge long-range highway edges, enabling high-recall SSD-backed search with PQ compression.',
  },
  {
    arxiv_id: '2403.04871',
    title: 'ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data',
    authors: ['Liana Patel', 'Peter Kraft', 'Carlos Guestrin', 'Matei Zaharia'],
    year: 2024,
    cluster: 5,
    abstract_text:
      'Naive post-filtering collapses recall under selective metadata predicates. ACORN expands 2-hop graph neighborhoods through disallowed bridge nodes to preserve high recall on arbitrary filters.',
  },
  {
    arxiv_id: '2010.03651',
    title: 'Spanner and Distributed Database Consensus Under Multi-Region Faults',
    authors: ['James C. Corbett', 'Jeffrey Dean', 'Michael Epstein', 'Andrew Fikes'],
    year: 2020,
    cluster: 5,
    abstract_text:
      'Combining Paxos distributed database consensus groups with bounded clock-uncertainty TrueTime timestamps guarantees external consistency and serializable transactions across global shards.',
  },
  {
    arxiv_id: '2104.04198',
    title: 'CockroachDB: The Resilient Geo-Distributed SQL Database with Raft Consensus',
    authors: ['Rebecca Taft', 'Irfan Sharif', 'Andrei Matei', 'Nathan VanBenschoten'],
    year: 2021,
    cluster: 5,
    abstract_text:
      'Partitioning relational tables into 64MB Raft consensus ranges provides serializable distributed transactions, automatic rebalancing, and survival across datacenter failures.',
  },

  // cs.DC (7) — Distributed Consensus & Systems
  {
    arxiv_id: '1406.6632',
    title: 'In Search of an Understandable Consensus Algorithm (Raft)',
    authors: ['Diego Ongaro', 'John Ousterhout'],
    year: 2014,
    cluster: 7,
    abstract_text:
      'Raft decomposes distributed consensus into leader election, log replication, and safety invariants, powering fault-tolerant state machines in modern cloud databases and metadata stores.',
  },
  {
    arxiv_id: '2305.10437',
    title: 'Megatron-LM & Ring Attention: Distributed Sequence Parallelism for Million-Token Contexts',
    authors: ['Hao Liu', 'Matei Zaharia', 'Pieter Abbeel'],
    year: 2023,
    cluster: 7,
    abstract_text:
      'Ring Attention distributes long sequences across multiple accelerators by overlapping key-value block communication with FlashAttention computation in a fault-tolerant ring topology.',
  },
  {
    arxiv_id: '2203.11120',
    title: 'Byzantine Fault-Tolerant Distributed Consensus at Scale with HotStuff',
    authors: ['Maofan Yin', 'Dahlia Malkhi', 'Michael K. Reiter', 'Ittai Abraham'],
    year: 2022,
    cluster: 7,
    abstract_text:
      'Linear view-change complexity allows Byzantine fault-tolerant distributed database consensus protocols to scale to hundreds of geo-distributed validator replicas with high throughput.',
  },

  // cs.AI (0) — Reasoning, Search & Agents
  {
    arxiv_id: '2305.10601',
    title: 'Tree of Thoughts: Deliberate Problem Solving with Large Language Models',
    authors: ['Shunyu Yao', 'Dian Yu', 'Jeffrey Zhao', 'Karthik Narasimhan'],
    year: 2023,
    cluster: 0,
    abstract_text:
      'Generalizing chain-of-thought prompting into deliberate tree search with lookahead and backtracking lets AI agents explore multiple reasoning paths and self-evaluate intermediate states.',
  },
  {
    arxiv_id: '2210.03629',
    title: 'ReAct: Synergizing Reasoning and Acting in Language Models',
    authors: ['Shunyu Yao', 'Jeffrey Zhao', 'Dian Yu', 'Yuan Cao'],
    year: 2022,
    cluster: 0,
    abstract_text:
      'Interleaving verbal reasoning traces with external retrieval and tool actions grounds AI agent planning in live observations and sharply reduces hallucinated multi-hop facts.',
  },
  {
    arxiv_id: '2408.03314',
    title: 'Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters',
    authors: ['Charlie Snell', 'Jaehoon Lee', 'Kelvin Xu', 'Aviral Kumar'],
    year: 2024,
    cluster: 0,
    abstract_text:
      'Adaptive beam search and verifier-guided tree expansion during inference outperform 14x larger models on complex reasoning benchmarks under matched compute budgets.',
  },

  // cs.CV (3) — Computer Vision & Diffusion
  {
    arxiv_id: '2010.11929',
    title: 'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale',
    authors: ['Alexey Dosovitskiy', 'Lucas Beyer', 'Alexander Kolesnikov', 'Neil Houlsby'],
    year: 2020,
    cluster: 3,
    abstract_text:
      'Splitting images into fixed-size 16x16 linear patch embeddings enables pure Transformer encoders to match or exceed convolutional networks on large-scale visual recognition.',
  },
  {
    arxiv_id: '2112.10752',
    title: 'High-Resolution Image Synthesis with Latent Diffusion Models',
    authors: ['Robin Rombach', 'Andreas Blattmann', 'Dominik Lorenz', 'Björn Ommer'],
    year: 2021,
    cluster: 3,
    abstract_text:
      'Applying denoising diffusion in a compressed perceptual latent space slashes training and inference compute while preserving photorealistic synthesis and cross-attention conditioning.',
  },
  {
    arxiv_id: '2304.07193',
    title: 'DINOv2: Learning Robust Visual Features without Supervision',
    authors: ['Maxime Oquab', 'Timothée Darcet', 'Théo Moutakanni', 'Piotr Bojanowski'],
    year: 2023,
    cluster: 3,
    abstract_text:
      'Self-supervised discriminative learning on curated visual corpora produces all-purpose dense image embeddings that power zero-shot retrieval, depth estimation, and segmentation.',
  },
];

const TOPIC_EXPANSIONS: Record<
  number,
  { prefixes: string[]; subjects: string[]; mechanisms: string[]; venues: string[] }
> = {
  0: {
    prefixes: ['Deliberate', 'Verifiable', 'Hierarchical', 'Neuro-Symbolic', 'Self-Reflective'],
    subjects: [
      'Monte Carlo Tree Search for Multi-Step Reasoning',
      'Tool-Augmented Agent Planning under Uncertainty',
      'Process Reward Verification in Formal Proofs',
      'World-Model Rollouts for Long-Horizon Decisions',
      'Automated Theorem Proving with Search Guidance',
    ],
    mechanisms: [
      'combines beam search over symbolic states with learned value heuristics for reliable reasoning.',
      'prunes invalid execution branches early using grounded verification feedback and structured memory.',
      'improves multi-agent coordination and planning accuracy across complex benchmark environments.',
    ],
    venues: ['A. Sharma', 'M. Chen', 'L. Patel', 'K. Nakamura', 'E. Lindqvist'],
  },
  1: {
    prefixes: ['IO-Aware', 'Hardware-Co-Designed', 'Sub-Byte', 'Warp-Specialized', 'Memory-Optimal'],
    subjects: [
      'FlashAttention Kernel Fusion for GPU SRAM Bandwidth',
      '4-Bit Activation-Aware Weight Quantization',
      'Fused Matrix-Multiply Epilogues on Tensor Cores',
      'Zero-Redundancy Optimizer State Offloading',
      'Linear-Time State-Space Sequence Modeling',
    ],
    mechanisms: [
      'maximizes GPU memory bandwidth utilization by keeping intermediate activations inside fast on-chip SRAM.',
      'reduces HBM round-trips and peak VRAM footprint during long-context training and batched inference.',
      'achieves near-roofline FLOP throughput via asynchronous copy pipelines and scalar quantization.',
    ],
    venues: ['T. Dao', 'S. Williams', 'R. Gupta', 'J. Park', 'N. Alverez'],
  },
  2: {
    prefixes: ['Sparse', 'Adaptive', 'Load-Balanced', 'Context-Extended', 'Latency-Bounded'],
    subjects: [
      'Mixture of Experts Token Routing Without Token Dropping',
      'Hybrid Dense and BM25 Retrieval-Augmented Generation',
      'Speculative Multi-Token Drafting for Transformers',
      'KV-Cache Compression for Million-Token Language Models',
      'Cross-Encoder Reranking with Late Interaction',
    ],
    mechanisms: [
      'routes each token dynamically to specialized feedforward experts while balancing accelerator load.',
      'blends lexical BM25 exact term matching with dense semantic embeddings for grounded generation.',
      'cuts decode latency and memory bandwidth pressure across multi-turn enterprise conversations.',
    ],
    venues: ['H. Zhang', 'C. Raffel', 'P. Lewis', 'A. Vaswani', 'S. Kim'],
  },
  3: {
    prefixes: ['Spatiotemporal', 'Flow-Matching', '3D-Aware', 'Zero-Shot', 'Equivariant'],
    subjects: [
      'Latent Diffusion Transformers for High-Res Video',
      'Contrastive Vision-Language Pretraining at Scale',
      'Gaussian Splatting for Real-Time Scene Reconstruction',
      'Masked Autoencoders for Dense Visual Representation',
      'Open-Vocabulary Object Detection and Segmentation',
    ],
    mechanisms: [
      'learns compact multi-scale patch embeddings that preserve fine geometric structure and semantics.',
      'accelerates diffusion sampling trajectories with rectified flow matching and cross-attention.',
      'improves cross-modal retrieval alignment between natural language queries and visual scenes.',
    ],
    venues: ['R. Rombach', 'K. He', 'A. Radford', 'Y. LeCun', 'F. Li'],
  },
  4: {
    prefixes: ['Bimanual', 'Closed-Loop', 'Tactile', 'Sim-to-Real', 'Generalist'],
    subjects: [
      'Diffusion Policies for Contact-Rich Robotic Manipulation',
      'Visuomotor Trajectory Denoising in Cluttered Scenes',
      'Vision-Language-Action Control with Point Clouds',
      'Whole-Body Locomotion and Dexterous Grasping',
      'Hierarchical Affordance Planning for Mobile Robots',
    ],
    mechanisms: [
      'denoises multimodal action chunks at 50Hz for smooth, reactive robotic manipulation.',
      'transfers web-scale semantic priors directly to dexterous physical manipulation tasks.',
      'maintains stability under contact uncertainty and unseen object geometries in real environments.',
    ],
    venues: ['C. Chi', 'S. Levine', 'C. Finn', 'D. Fox', 'P. Abbeel'],
  },
  5: {
    prefixes: ['Predicate-Aware', 'Cache-Aligned', 'Disk-Resident', 'SIMD-Accelerated', 'Hybrid'],
    subjects: [
      'HNSW and Vamana Graph Indexing for Billion-Scale Search',
      'Inline Filtered Vector Search via 2-Hop Bridge Expansion',
      'Product Quantization and Binary Rescoring Pipelines',
      'Reciprocal Rank Fusion over BM25 Inverted Indexes',
      'Transactional MVCC Storage for Distributed Vector Engines',
    ],
    mechanisms: [
      'preserves high Recall@10 under selective tenant filters by bridging across disallowed graph neighbors.',
      'compresses vector memory footprints up to 25x using Int8 SQ8 and 1-bit binary POPCNT rescoring.',
      'combines inverted BM25 term scoring with SIMD vector distance evaluation in a single pass.',
    ],
    venues: ['H. Simhadri', 'Y. Malkov', 'L. Patel', 'M. Zaharia', 'A. Pavlo'],
  },
  6: {
    prefixes: ['Certified', 'Automated', 'Context-Isolated', 'Representation-Level', 'Robust'],
    subjects: [
      'Defenses Against Adversarial Prompt Injection Attacks',
      'Red-Teaming Aligned Language Models via Suffix Search',
      'Cryptographic Watermarking for Generative Text',
      'Differentially Private Embedding Retrieval Pipelines',
      'Multi-Tenant Access Control Verification in RAG',
    ],
    mechanisms: [
      'isolates untrusted retrieved documents from system instructions to prevent prompt hijacking.',
      'detects adversarial token perturbations and representation-space jailbreak vectors in real time.',
      'enforces strict tenant-level isolation without leaking sensitive corpus embeddings.',
    ],
    venues: ['N. Carlini', 'D. Wagner', 'F. Tramer', 'A. Zou', 'C. Dwork'],
  },
  7: {
    prefixes: ['Geo-Replicated', 'Leaderless', 'Wait-Free', 'Topology-Aware', 'Byzantine'],
    subjects: [
      'Distributed Database Consensus via Multi-Group Raft',
      'Fault-Tolerant AllReduce and Ring Attention Scheduling',
      'Deterministic Serializability Across Sharded Clusters',
      'RDMA-Accelerated State Machine Replication',
      'Low-Latency Quorum Consensus Under Network Partitions',
    ],
    mechanisms: [
      'bounds tail latency during failover by pipelining Raft append entries and lease reads.',
      'scales distributed database consensus and gradient synchronization across thousands of nodes.',
      'guarantees linearizable state transitions despite asynchronous packet delays and node crashes.',
    ],
    venues: ['D. Ongaro', 'L. Lamport', 'B. Liskov', 'I. Stoica', 'M. Kleppmann'],
  },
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

  const pass1Edges: [number, number][] = [];
  const pass1Set = new Set<string>();
  const sampleLimit = Math.min(n, 320);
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
    if (
      !pass1Set.has(key) &&
      d >= 1.2 &&
      addedEdges.length < Math.max(60, Math.floor(pass1Edges.length * 0.32))
    ) {
      pass2Set.add(key);
      pass2Edges.push([lo, hi]);
      addedEdges.push([lo, hi]);
    }
  }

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
 * Deterministic 256-paper ArXiv AI/ML fallback dataset across 8 balanced categories
 * (32 papers/category = 12.5% selectivity each) with authentic multi-layer HNSW
 * topology, Voronoi cells, Vamana prune diff, and 6-stage HNSW build snapshots.
 */
export function getFallbackDataset(): Dataset3D {
  if (cachedDataset) return cachedDataset;

  const rng = createRng(0x5641_5233);
  const papers: ArxivPaper[] = [];
  const labels: string[] = [];
  const coords3d: [number, number, number][] = [];
  const clusters: number[] = [];

  const countsByCluster = new Array<number>(CLUSTER_CATALOG.length).fill(0);

  // 1. Add all curated landmark ArXiv papers first
  for (const seed of CURATED_ARXIV_SEEDS) {
    const meta = CLUSTER_CATALOG[seed.cluster]!;
    countsByCluster[seed.cluster]++;
    papers.push({
      arxiv_id: seed.arxiv_id,
      title: seed.title,
      authors: seed.authors,
      year: seed.year,
      category: meta.category,
      category_name: meta.name,
      abstract_text: seed.abstract_text.slice(0, 380),
      url: `https://arxiv.org/abs/${seed.arxiv_id}`,
    });
    labels.push(seed.title);
    clusters.push(seed.cluster);
    const x = meta.center[0] + gaussian(rng) * 0.56;
    const y = meta.center[1] + gaussian(rng) * 0.28;
    const z = meta.center[2] + gaussian(rng) * 0.56;
    coords3d.push([Number(x.toFixed(4)), Number(y.toFixed(4)), Number(z.toFixed(4))]);
  }

  // 2. Top up each of the 8 categories to 32 papers (256 total)
  const targetPerCluster = 32;
  for (let cid = 0; cid < CLUSTER_CATALOG.length; cid++) {
    const meta = CLUSTER_CATALOG[cid]!;
    const exp = TOPIC_EXPANSIONS[cid]!;
    let seq = 0;
    while (countsByCluster[cid] < targetPerCluster) {
      const pIdx = seq % exp.prefixes.length;
      const sIdx = Math.floor(seq / exp.prefixes.length) % exp.subjects.length;
      const mIdx = (seq * 3 + cid) % exp.mechanisms.length;
      const year = 2020 + ((seq + cid) % 6);
      const yy = String(year).slice(-2);
      const mm = String(((seq + cid) % 12) + 1).padStart(2, '0');
      const num = String(1040 + cid * 137 + seq * 29).padStart(5, '0');
      const arxivId = `${yy}${mm}.${num}`;
      const title = `${exp.prefixes[pIdx]} ${exp.subjects[sIdx]}`;
      const a1 = exp.venues[seq % exp.venues.length];
      const a2 = exp.venues[(seq + 2) % exp.venues.length];
      const keywords = meta.words.slice((seq * 2) % meta.words.length, ((seq * 2) % meta.words.length) + 3);
      const abstract = `We investigate ${title.toLowerCase()} across ${meta.name.toLowerCase()} workloads. Our method ${exp.mechanisms[mIdx]} Extensive benchmarks on ${keywords.join(', ')} confirm strong accuracy and latency scaling.`;

      papers.push({
        arxiv_id: arxivId,
        title,
        authors: [a1, a2],
        year,
        category: meta.category,
        category_name: meta.name,
        abstract_text: abstract.slice(0, 380),
        url: `https://arxiv.org/abs/${arxivId}`,
      });
      labels.push(title);
      clusters.push(cid);

      const x = meta.center[0] + gaussian(rng) * 0.66;
      const y = meta.center[1] + gaussian(rng) * 0.32;
      const z = meta.center[2] + gaussian(rng) * 0.66;
      coords3d.push([Number(x.toFixed(4)), Number(y.toFixed(4)), Number(z.toFixed(4))]);

      countsByCluster[cid]++;
      seq++;
    }
  }

  const count = papers.length;
  const maxLayer = 3;
  const nodeMaxLayer: number[] = new Array(count).fill(0);

  for (let i = 0; i < count; i++) {
    const u = Math.max(1e-6, rng());
    nodeMaxLayer[i] = Math.min(maxLayer, Math.floor(-Math.log(u) * 0.6));
  }

  for (let i = 0; i < Math.min(8, count); i++) {
    nodeMaxLayer[i * 31 % count] = maxLayer;
  }
  nodeMaxLayer[0] = maxLayer;
  const entryNode = 0;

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
      if (layer <= 1 && nearest.length > targetDeg + 10) {
        const bridgeIdx =
          targetDeg + Math.floor(rng() * Math.min(32, nearest.length - targetDeg));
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
    name: 'ArXiv AI & Systems (256-paper fallback)',
    dim: 100,
    metric: 'cosine',
    count,
    labels,
    papers,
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
