export interface CorpusDocumentInput {
  title: string;
  abstract_text: string;
  category?: string;
}

export interface SampleCorpus {
  id: string;
  name: string;
  description: string;
  docs: CorpusDocumentInput[];
}

const MAX_DERIVED_TITLE_LEN = 80;

const TITLE_HEADER_LIST = ['title', 'name', 'heading', 'subject', 'id'];
const TEXT_HEADER_LIST = [
  'abstract_text',
  'abstract',
  'text',
  'content',
  'body',
  'description',
  'summary',
  'notes',
];
const CATEGORY_HEADER_LIST = ['category', 'tag', 'topic', 'domain', 'label'];

const TITLE_HEADERS = new Set(TITLE_HEADER_LIST);
const TEXT_HEADERS = new Set(TEXT_HEADER_LIST);

function normalizeInput(raw: string): string {
  return raw.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
}

function truncateAtWordBoundary(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  const budget = maxLen - 3;
  const slice = text.slice(0, budget);
  const lastSpace = slice.lastIndexOf(' ');
  const cut = lastSpace >= Math.floor(budget * 0.5) ? slice.slice(0, lastSpace) : slice;
  return `${cut.trimEnd()}...`;
}

export function deriveTitle(text: string): string {
  const cleaned = text.trim();
  if (!cleaned) return 'Untitled note';

  const firstLine =
    cleaned
      .split('\n')
      .map((line) => line.trim())
      .find((line) => line.length > 0) ?? cleaned;

  if (firstLine.length <= MAX_DERIVED_TITLE_LEN) {
    return firstLine;
  }

  const sentenceMatch = firstLine.match(/^(.+?[.!?])(?:\s|$)/);
  if (sentenceMatch && sentenceMatch[1].trim().length <= MAX_DERIVED_TITLE_LEN) {
    return sentenceMatch[1].trim();
  }

  return truncateAtWordBoundary(firstLine, MAX_DERIVED_TITLE_LEN);
}

function parsePlainChunks(content: string): CorpusDocumentInput[] {
  const paragraphs = content
    .split(/\n\s*\n+/)
    .map((chunk) => chunk.trim())
    .filter((chunk) => chunk.length > 0);

  return paragraphs.map((paragraph) => ({
    title: deriveTitle(paragraph),
    abstract_text: paragraph,
  }));
}

function parseMarkdown(content: string): CorpusDocumentInput[] {
  const lines = content.split('\n');
  const sections: { title: string | null; lines: string[] }[] = [];
  let current: { title: string | null; lines: string[] } = { title: null, lines: [] };
  let activeFence: string | null = null;
  let foundHeading = false;

  for (const line of lines) {
    const trimmed = line.trim();
    const fenceMatch = trimmed.match(/^(```+|~~~+)/);
    if (fenceMatch) {
      const marker = fenceMatch[1][0];
      if (!activeFence) {
        activeFence = marker;
      } else if (activeFence === marker) {
        activeFence = null;
      }
      current.lines.push(line);
      continue;
    }

    if (!activeFence) {
      const headingMatch = line.match(/^#{1,3}\s+(.+?)\s*#*$/);
      if (headingMatch) {
        foundHeading = true;
        sections.push(current);
        current = { title: headingMatch[1].trim(), lines: [] };
        continue;
      }
    }

    current.lines.push(line);
  }
  sections.push(current);

  if (!foundHeading) {
    return parsePlainChunks(content);
  }

  const docs: CorpusDocumentInput[] = [];
  for (const section of sections) {
    const body = section.lines.join('\n').trim();
    if (!body) continue;

    const title = section.title && section.title.length > 0 ? section.title : deriveTitle(body);
    docs.push({
      title,
      abstract_text: body,
    });
  }

  return docs;
}

function pickStringField(record: Record<string, unknown>, keys: string[]): string | undefined {
  for (const key of keys) {
    const val = record[key];
    if (typeof val === 'string') {
      const trimmed = val.trim();
      if (trimmed.length > 0) return trimmed;
    } else if (typeof val === 'number' && Number.isFinite(val)) {
      return String(val);
    }
  }
  return undefined;
}

function parseJson(content: string): CorpusDocumentInput[] {
  const trimmed = content.trim();
  if (!trimmed) return [];

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Malformed JSON';
    throw new Error(`Invalid JSON corpus: ${msg}`);
  }

  let items: unknown[] | null = null;
  if (Array.isArray(parsed)) {
    items = parsed;
  } else if (parsed && typeof parsed === 'object') {
    const obj = parsed as Record<string, unknown>;
    for (const key of ['documents', 'docs', 'items', 'papers', 'records']) {
      if (Array.isArray(obj[key])) {
        items = obj[key] as unknown[];
        break;
      }
    }
  }

  if (!items) {
    throw new Error('JSON corpus must be an array of document objects or strings.');
  }

  const docs: CorpusDocumentInput[] = [];
  for (const item of items) {
    if (typeof item === 'string') {
      const text = item.trim();
      if (!text) continue;
      docs.push({
        title: deriveTitle(text),
        abstract_text: text,
      });
      continue;
    }

    if (item && typeof item === 'object' && !Array.isArray(item)) {
      const rec = item as Record<string, unknown>;
      const body = pickStringField(rec, [
        'abstract_text',
        'abstract',
        'text',
        'body',
        'content',
        'description',
        'summary',
      ]);
      const rawTitle = pickStringField(rec, ['title', 'name', 'heading', 'subject', 'id']);
      const category = pickStringField(rec, ['category', 'tag', 'topic', 'domain']);

      const abstract_text = body ?? '';
      if (!abstract_text) continue;

      const doc: CorpusDocumentInput = {
        title: rawTitle ?? deriveTitle(abstract_text),
        abstract_text,
      };
      if (category) {
        doc.category = category;
      }
      docs.push(doc);
    }
  }

  return docs;
}

function parseRfc4180Rows(content: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < content.length; i++) {
    const ch = content[i];

    if (inQuotes) {
      if (ch === '"') {
        if (content[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      if (field.length === 0) {
        inQuotes = true;
      } else {
        field += ch;
      }
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\n') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => cell.trim().length > 0));
}

function normalizeHeader(header: string): string {
  return header.trim().toLowerCase().replace(/[\s-]+/g, '_');
}

function findHeaderIndex(headers: string[], candidates: string[]): number {
  for (const candidate of candidates) {
    const idx = headers.indexOf(candidate);
    if (idx !== -1) return idx;
  }
  return -1;
}

function parseCsv(content: string): CorpusDocumentInput[] {
  const rows = parseRfc4180Rows(content);
  if (rows.length === 0) return [];

  const firstRowNormalized = rows[0].map(normalizeHeader);
  const hasHeader = firstRowNormalized.some(
    (h) => TITLE_HEADERS.has(h) || TEXT_HEADERS.has(h)
  );

  const docs: CorpusDocumentInput[] = [];

  if (hasHeader) {
    const titleIdx = findHeaderIndex(firstRowNormalized, TITLE_HEADER_LIST);
    const textIdx = findHeaderIndex(firstRowNormalized, TEXT_HEADER_LIST);
    const categoryIdx = findHeaderIndex(firstRowNormalized, CATEGORY_HEADER_LIST);

    for (let i = 1; i < rows.length; i++) {
      const row = rows[i];
      const rawTitle = titleIdx >= 0 ? (row[titleIdx] ?? '').trim() : '';
      const rawText =
        textIdx >= 0
          ? (row[textIdx] ?? '').trim()
          : row
              .filter((_, colIdx) => colIdx !== titleIdx && colIdx !== categoryIdx)
              .map((cell) => cell.trim())
              .filter(Boolean)
              .join(' ');
      const rawCategory = categoryIdx >= 0 ? (row[categoryIdx] ?? '').trim() : '';

      const abstract_text = rawText || rawTitle;
      if (!abstract_text) continue;

      const doc: CorpusDocumentInput = {
        title: rawTitle || deriveTitle(abstract_text),
        abstract_text,
      };
      if (rawCategory) {
        doc.category = rawCategory;
      }
      docs.push(doc);
    }

    return docs;
  }

  for (const row of rows) {
    const col0 = (row[0] ?? '').trim();
    const rest = row
      .slice(1)
      .map((cell) => cell.trim())
      .filter(Boolean)
      .join(' ');

    if (!col0 && !rest) continue;

    if (row.length === 1) {
      docs.push({
        title: deriveTitle(col0),
        abstract_text: col0,
      });
    } else {
      const abstract_text = rest || col0;
      docs.push({
        title: col0 || deriveTitle(abstract_text),
        abstract_text,
      });
    }
  }

  return docs;
}

export function parseCorpusFile(filename: string, content: string): CorpusDocumentInput[] {
  const normalized = normalizeInput(content);
  if (!normalized.trim()) return [];

  const extMatch = filename.trim().toLowerCase().match(/\.([a-z0-9]+)$/);
  const ext = extMatch ? extMatch[1] : 'txt';

  switch (ext) {
    case 'md':
    case 'markdown':
      return parseMarkdown(normalized);
    case 'json':
      return parseJson(normalized);
    case 'csv':
      return parseCsv(normalized);
    case 'txt':
    default:
      return parsePlainChunks(normalized);
  }
}

export const SAMPLE_CORPORA: SampleCorpus[] = [
  {
    id: 'distributed-systems',
    name: 'Distributed Systems Engineering Notes',
    description: '14 architecture notes on consensus, replication, storage engines, and tail latency.',
    docs: [
      {
        title: 'Raft Leader Election & Term Monotonicity',
        category: 'Consensus',
        abstract_text:
          'Raft decomposes consensus into leader election, log replication, and safety. Nodes transition from follower to candidate when randomized election timeouts expire, increment their current term, and request votes. The election restriction guarantees a candidate receives votes only if its log is at least as up-to-date as a majority quorum, ensuring committed entries are never lost across leader failovers.',
      },
      {
        title: 'Multi-Paxos Log Pipelining & Leadership Leases',
        category: 'Consensus',
        abstract_text:
          'Single-decree Paxos requires two round-trips (Prepare and Accept) per decision. Multi-Paxos amortizes Phase 1 across an entire sequence of log slots once a stable leader holds a promise over future instances. Combining leader leases with bounded clock drift allows serving linearizable reads locally without a quorum round-trip, provided the lease expires before another proposer can win Phase 1.',
      },
      {
        title: 'Vector Clocks & Causal Partial Ordering',
        category: 'Clocks & Ordering',
        abstract_text:
          'Unlike Lamport scalar timestamps, vector clocks capture exact causal precedence: event A happens-before B if and only if every component of V(A) is less than or equal to V(B) and strictly smaller in at least one position. Concurrent writes produce incomparable vectors, allowing storage engines such as Dynamo-style key-value stores to surface sibling versions for application-level conflict resolution.',
      },
      {
        title: 'Consistent Hashing with Bounded-Load Virtual Nodes',
        category: 'Partitioning',
        abstract_text:
          'Assigning each physical host multiple virtual tokens along a 64-bit hash ring reduces key distribution variance from O(sqrt(N)) to under a few percent while smoothing rebalancing when nodes join or fail. Adding a bounded-load cap (e.g., 1.25x average load) prevents hot-key skew from overwhelming a single shard by forwarding overflow requests clockwise to the next available replica.',
      },
      {
        title: 'Linearizability Verification with Jepsen & Knossos',
        category: 'Verification',
        abstract_text:
          'Linearizability requires every operation to appear to take effect atomically at a single point between its invocation and response, respecting real-time ordering. Fault-injection harnesses like Jepsen introduce asymmetric network partitions, process pauses, and clock skew while recording concurrent client histories, then check whether a valid sequential witness exists under the register or transactional specification.',
      },
      {
        title: 'Write-Ahead Logging & ARIES Recovery Protocol',
        category: 'Storage Engines',
        abstract_text:
          'ARIES achieves steal/no-force buffer pool management using physical-logical logging and a three-phase crash recovery pass: Analysis reconstructs the dirty page table and active transactions, Redo repeats history from the smallest recLSN to restore the exact crash state, and Undo rolls back uncommitted transactions using Compensation Log Records so repeated crashes remain idempotent.',
      },
      {
        title: 'Two-Phase Commit Blocking vs Saga Orchestration',
        category: 'Transactions',
        abstract_text:
          'Two-Phase Commit provides atomic distributed commitment across shards but blocks holding locks if the coordinator crashes between Prepare and Commit until a consensus-backed coordinator recovers. Long-lived workflows avoid cross-service lock contention by decomposing transactions into local ACID steps paired with idempotent compensating actions coordinated via an orchestration log.',
      },
      {
        title: 'SWIM Gossip Membership & Suspicion Subprotocol',
        category: 'Failure Detection',
        abstract_text:
          'SWIM separates failure detection from membership dissemination using fixed-rate random probes and indirect ping-req relays to tolerate transient asymmetric packet loss. Instead of immediately declaring an unresponsive peer dead, nodes enter a suspicion state that gossips across the cluster for a bounded timeout, slashing false-positive cluster churn under GC pauses or microbursts.',
      },
      {
        title: 'State-Based vs Operation-Based CRDT Convergence',
        category: 'Replication',
        abstract_text:
          'Conflict-free Replicated Data Types guarantee strong eventual consistency without coordination. State-based CvRDTs exchange full states merged via a join-semilattice that is commutative, associative, and idempotent, tolerating duplicate and out-of-order messages. Operation-based CmRDTs ship smaller deltas but require reliable causal broadcast so concurrent updates commute deterministically.',
      },
      {
        title: 'Distributed Rate Limiting with Token Buckets & Redis Lua',
        category: 'Traffic Control',
        abstract_text:
          'Enforcing global API quotas across stateless edge proxies requires atomic read-modify-write updates on shared counters or sliding-window logs. Executing token bucket refills inside single-threaded Redis Lua scripts eliminates race conditions, while local proxy batching trades tight sub-second accuracy for an order-of-magnitude reduction in central coordinator RPC traffic.',
      },
      {
        title: 'MVCC Snapshot Isolation & Write Skew Anomalies',
        category: 'Concurrency Control',
        abstract_text:
          'Multi-Version Concurrency Control lets readers inspect a consistent historical snapshot without blocking concurrent writers using transaction start timestamps and version chains. However, pure Snapshot Isolation remains vulnerable to write skew when two transactions read overlapping ranges and update disjoint keys; Serializable Snapshot Isolation detects dangerous rw-antidependency cycles to restore full serializability.',
      },
      {
        title: 'LSM-Tree Leveled vs Tiered Compaction Tradeoffs',
        category: 'Storage Engines',
        abstract_text:
          'Log-Structured Merge-trees turn random writes into sequential memtable flushes and immutable SSTables. Size-tiered compaction minimizes write amplification for write-heavy telemetry workloads at the cost of higher space and read amplification, whereas leveled compaction maintains non-overlapping key ranges per level to keep point lookups and range scans predictable.',
      },
      {
        title: 'Hedged Requests & Backup Queries for P99 Tail Latency',
        category: 'Reliability',
        abstract_text:
          'In large fan-out services, a single slow backend shard dictates overall response latency. Issuing a hedged secondary request after a query exceeds the P95 latency threshold—and canceling the slower flight as soon as either returns—cuts P99 latency dramatically while adding less than five percent extra backend load when paired with cross-request retry budgets.',
      },
      {
        title: 'ZooKeeper ZAB Broadcast & Ephemeral Session Locks',
        category: 'Coordination',
        abstract_text:
          'ZooKeeper Atomic Broadcast ensures strict FIFO client order and primary-order prefix consistency across all state transitions. Distributed lock services avoid split-brain stale holders by tying ephemeral znodes to heartbeat leases and issuing monotonically increasing fencing tokens that downstream storage servers validate on every mutation.',
      },
    ],
  },
  {
    id: 'llm-inference',
    name: 'LLM Inference & Quantization Notes',
    description: '14 systems notes on KV caching, attention kernels, batching, and low-bit quantization.',
    docs: [
      {
        title: 'PagedAttention & Non-Contiguous KV Cache Blocks',
        category: 'Memory Management',
        abstract_text:
          'Autoregressive decoding caches key and value tensors per layer for every active sequence, historically forcing engines to pre-allocate contiguous slabs sized for maximum context length. PagedAttention partitions each sequence KV cache into fixed-size virtual blocks mapped via a block table, eliminating internal fragmentation and enabling copy-on-write prefix sharing across beam search and system prompts.',
      },
      {
        title: 'FlashAttention IO-Aware Tiled Exact Attention',
        category: 'GPU Kernels',
        abstract_text:
          'Standard attention materializes the N-by-N score matrix in GPU HBM, making long-context layers severely memory-bandwidth bound. FlashAttention fuses softmax normalization and value weighting inside fast on-chip SRAM by tiling Q, K, and V blocks and tracking running row-wise max and sum statistics, reducing HBM traffic from quadratic to linear without approximating outputs.',
      },
      {
        title: 'Continuous Batching & Iteration-Level Scheduling',
        category: 'Serving',
        abstract_text:
          'Static request batching forces fast-finishing generations to idle until the longest sequence in the batch emits an EOS token. Iteration-level continuous batching schedules tokens per forward step, immediately evicting completed requests and admitting queued prefills or decodes into freed slots, boosting GPU utilization and throughput by 4x to 10x under skewed output lengths.',
      },
      {
        title: 'Speculative Decoding with Lossless Draft Verification',
        category: 'Decoding',
        abstract_text:
          'Memory-bound autoregressive decoding underutilizes tensor cores because each step processes a single token per request. Speculative decoding uses a small draft model or Medusa heads to propose K candidate tokens, then evaluates all K+1 positions in one parallel target-model forward pass using modified rejection sampling that preserves the exact target output distribution.',
      },
      {
        title: 'AWQ Activation-Aware INT4 Weight Quantization',
        category: 'Quantization',
        abstract_text:
          'Not all model weights contribute equally to perplexity: roughly one percent of salient weight channels correspond to large activation magnitudes. Instead of keeping mixed-precision outliers, AWQ searches per-channel scaling factors that protect salient channels prior to uniform INT4 quantization, recovering near-FP16 accuracy with fast dequantizing GEMV kernels.',
      },
      {
        title: 'GPTQ Second-Order Hessian Weight Reconstruction',
        category: 'Quantization',
        abstract_text:
          'GPTQ performs one-shot post-training quantization by solving layer-wise squared error against a small calibration set using the inverse Hessian of the input activations. Updating unquantized weights in column blocks with Cholesky decomposition compensates for rounding error along the same row, compressing 70B models to 4 bits per weight in minutes with minimal accuracy drop.',
      },
      {
        title: 'FP8 E4M3 & E5M2 Dynamic Scaling for Inference',
        category: 'Precision',
        abstract_text:
          'Modern Hopper and Blackwell tensor cores double FLOPs in FP8 relative to FP16 while halving KV cache and weight bandwidth. E4M3 prioritizes mantissa precision for forward activations and weights, whereas E5M2 preserves exponent dynamic range for gradients; per-tensor or block-wise scaling factors keep narrow tensors inside representable bounds without underflow.',
      },
      {
        title: 'Grouped-Query Attention (GQA) Bandwidth Savings',
        category: 'Architecture',
        abstract_text:
          'Multi-Head Attention allocates independent key and value projections for every query head, causing KV cache reads to dominate decode latency. Grouped-Query Attention shares each KV head across a small group of query heads, interpolating between Multi-Query and Multi-Head Attention to cut KV cache footprint and HBM bandwidth by 4x to 8x while retaining multi-head quality.',
      },
      {
        title: 'Prefill-Decode Disaggregation & TTFT vs TPOT Isolation',
        category: 'Serving',
        abstract_text:
          'Compute-bound prefill chunks stall co-located memory-bound decode iterations, creating spiky time-between-tokens latency whenever long prompts arrive. Disaggregating prefill and decode onto separate GPU pools transfers the initial KV cache over NVLink or RDMA right after the first token, letting each cluster optimize batching and parallelism independently.',
      },
      {
        title: 'Tensor Parallelism All-Reduce Synchronization Overhead',
        category: 'Parallelism',
        abstract_text:
          'Megatron-style tensor parallelism splits attention heads and MLP hidden dimensions column- and row-wise across GPUs within a node, requiring two all-reduce collectives per transformer block. At small decode batch sizes, NVLink collective latency limits scaling efficiency; overlapping GEMM tiles with asynchronous communication or switching to sequence parallelism mitigates stalls.',
      },
      {
        title: 'Ring Attention for Million-Token Context Windows',
        category: 'Long Context',
        abstract_text:
          'When sequence lengths exceed single-GPU HBM even for activations, Ring Attention partitions queries and KV blocks across devices arranged in a logical ring. Each device computes local block attention while asynchronously passing its KV shard to its neighbor, hiding inter-node communication behind FLOPs when block sizes are large enough.',
      },
      {
        title: 'Mixture-of-Experts Routing & Auxiliary Load Balancing',
        category: 'Sparse Models',
        abstract_text:
          'Sparse MoE layers route each token to top-K expert FFNs, decoupling active FLOPs per token from total parameter capacity. During training and batched serving, router collapse can overload a handful of experts and trigger token drops; auxiliary load-balancing losses, capacity factors, and grouped-GEMM fused kernels keep expert utilization balanced across devices.',
      },
      {
        title: 'S-LoRA Multi-Adapter Batched Serving',
        category: 'Fine-Tuning Serving',
        abstract_text:
          'Serving hundreds of tenant-specific LoRA adapters over a shared frozen base model breaks naive fused GEMMs because requests in the same batch reference distinct low-rank matrices. S-LoRA pages adapter weights dynamically in unified memory alongside KV blocks and dispatches custom segmented gather-GEMM kernels to batch heterogeneous adapters in a single forward pass.',
      },
      {
        title: 'RoPE NTK-Aware & YaRN Context Length Extrapolation',
        category: 'Positional Encoding',
        abstract_text:
          'Rotary Position Embeddings encode relative token offsets via complex rotations across frequency bands, but extrapolate poorly beyond training length. NTK-aware scaling stretches low-frequency wavelengths more than high-frequency local bands, while YaRN combines partitioned frequency interpolation with attention temperature scaling to extend context windows with minimal fine-tuning.',
      },
    ],
  },
];
