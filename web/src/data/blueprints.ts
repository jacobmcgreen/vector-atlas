import type { AlgorithmId } from '../types/contracts';
import type { EnterpriseWorkload } from '../utils/costModel';

export interface EnterpriseBlueprint {
  id: string;
  industry: string;
  title: string;
  tagline: string;
  scaleBadge: string;
  highlightMetric: string;
  architectureSummary: string;
  workload: EnterpriseWorkload;
  sampleQuery: string;
  recommendedMode: 'explore' | 'race' | 'filter_lab' | 'build_lab';
  recommendedAlgo: AlgorithmId;
  filterCategory?: number;
}

export const BLUEPRINTS: EnterpriseBlueprint[] = [
  {
    id: 'legal-discovery-copilot',
    industry: 'LegalTech · eDiscovery',
    title: 'Legal Discovery Copilot',
    tagline:
      'High-recall privilege & precedent retrieval isolated across thousands of strict case-matter tenants.',
    scaleBadge: '80M × 1536d',
    highlightMetric: '75% lower RAM vs HNSW',
    architectureSummary:
      'SQ8 scalar quantization keeps 1536d legal embeddings resident in memory with exact f32 rescoring, paired with inline ACORN predicate filtering at 12% matter selectivity.',
    workload: {
      corpusSize: 80_000_000,
      dim: 1536,
      targetQps: 450,
      minRecall: 0.96,
      filterSelectivity: 0.12,
      activeBlueprintId: 'legal-discovery-copilot',
    },
    sampleQuery: 'adversarial robustness detection',
    recommendedMode: 'filter_lab',
    recommendedAlgo: 'sq8',
    filterCategory: 2,
  },
  {
    id: 'fraud-anomaly-radar',
    industry: 'FinTech · Real-Time Risk',
    title: 'Sub-5ms Fraud & Anomaly Radar',
    tagline:
      'Ultra-low-latency behavioral transaction matching inside the payment authorization hot path.',
    scaleBadge: '15M × 384d',
    highlightMetric: '< 2ms p99 tail',
    architectureSummary:
      'In-memory HNSW multi-layer skip graph serves 4,500 QPS with sub-millisecond graph descent and zero disk I/O jitter.',
    workload: {
      corpusSize: 15_000_000,
      dim: 384,
      targetQps: 4_500,
      minRecall: 0.94,
      filterSelectivity: 0.35,
      activeBlueprintId: 'fraud-anomaly-radar',
    },
    sampleQuery: 'anomaly detection gradient boosting',
    recommendedMode: 'race',
    recommendedAlgo: 'hnsw',
    filterCategory: 1,
  },
  {
    id: 'edge-medical-rag',
    industry: 'Healthcare · Point-of-Care',
    title: 'Edge Offline Medical RAG',
    tagline:
      'Air-gapped clinical literature & diagnostic retrieval running on compact local NVMe appliances.',
    scaleBadge: '2.5M × 768d',
    highlightMetric: '25× RAM compression',
    architectureSummary:
      '1-bit Binary POPCNT shortlist fits 2.5M clinical abstracts in ~260 MiB RAM while rescoring top candidates against local NVMe FP32 embeddings.',
    workload: {
      corpusSize: 2_500_000,
      dim: 768,
      targetQps: 120,
      minRecall: 0.9,
      filterSelectivity: 0.25,
      activeBlueprintId: 'edge-medical-rag',
    },
    sampleQuery: 'clinical multimodal transformer diagnosis',
    recommendedMode: 'explore',
    recommendedAlgo: 'binary_quant',
    filterCategory: 3,
  },
  {
    id: 'ecommerce-visual-search',
    industry: 'Retail · Visual Catalog',
    title: 'Global E-Commerce Visual Search',
    tagline:
      'Quarter-billion SKU image & catalog embedding retrieval across regional inventory filters.',
    scaleBadge: '250M × 1024d',
    highlightMetric: '88% cloud savings',
    architectureSummary:
      'Binary 1-bit codes in RAM drive high-throughput POPCNT candidate filtering across 250M SKUs, backed by i4i.2xlarge NVMe rescore tiers.',
    workload: {
      corpusSize: 250_000_000,
      dim: 1024,
      targetQps: 2_800,
      minRecall: 0.92,
      filterSelectivity: 0.15,
      activeBlueprintId: 'ecommerce-visual-search',
    },
    sampleQuery: 'vision transformer contrastive representation',
    recommendedMode: 'explore',
    recommendedAlgo: 'binary_quant',
    filterCategory: 4,
  },
  {
    id: 'multi-tenant-enterprise-wiki',
    industry: 'SaaS · Knowledge Graph',
    title: 'Multi-Tenant Enterprise Wiki',
    tagline:
      'Unified workspace retrieval where strict org-ID ACL filters slice down to 8% of the corpus.',
    scaleBadge: '40M × 1536d',
    highlightMetric: 'Single-layer Vamana',
    architectureSummary:
      'Vamana α-RNG flat highway edges resist small-world disconnection under heavy tenant ACL predicates, sustaining 95%+ recall without naive post-filter collapse.',
    workload: {
      corpusSize: 40_000_000,
      dim: 1536,
      targetQps: 1_200,
      minRecall: 0.95,
      filterSelectivity: 0.08,
      activeBlueprintId: 'multi-tenant-enterprise-wiki',
    },
    sampleQuery: 'distributed consensus fault tolerance',
    recommendedMode: 'filter_lab',
    recommendedAlgo: 'vamana',
    filterCategory: 5,
  },
  {
    id: 'frontier-research-engine',
    industry: 'AI R&D · ArXiv Scale',
    title: 'Frontier Research Literature Engine',
    tagline:
      'Half-billion 3072d dense chunks powering citation discovery and hybrid dense+BM25 synthesis.',
    scaleBadge: '500M × 3072d',
    highlightMetric: '6+ TiB FP32 shrunk',
    architectureSummary:
      'Compresses 500M × 3072d embeddings (5.6+ TiB raw f32) via SQ8 or Binary+NVMe rescoring, eliminating 70+ memory nodes while meeting 94% research recall.',
    workload: {
      corpusSize: 500_000_000,
      dim: 3072,
      targetQps: 800,
      minRecall: 0.94,
      filterSelectivity: 0.2,
      activeBlueprintId: 'frontier-research-engine',
    },
    sampleQuery: 'transformer attention GPU memory',
    recommendedMode: 'build_lab',
    recommendedAlgo: 'sq8',
    filterCategory: 0,
  },
];
