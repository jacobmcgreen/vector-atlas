import type { AlgorithmId, SweepPoint } from '../types/contracts';

/**
 * Computes the non-dominated Pareto frontier maximizing both recall_at_10 and qps.
 * Returns points ordered by ascending recall_at_10.
 */
export function computeParetoFrontier(points: SweepPoint[]): SweepPoint[] {
  if (points.length === 0) return [];
  const sorted = [...points].sort(
    (a, b) => b.recall_at_10 - a.recall_at_10 || b.qps - a.qps
  );

  const frontier: SweepPoint[] = [];
  let maxQpsSeen = -Infinity;
  for (const pt of sorted) {
    if (pt.qps > maxQpsSeen) {
      frontier.push(pt);
      maxQpsSeen = pt.qps;
    }
  }
  return frontier.sort((a, b) => a.recall_at_10 - b.recall_at_10);
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

export function groupBestByAlgorithm(
  points: SweepPoint[],
  targetRecall = 0.9
): Partial<Record<AlgorithmId, SweepPoint>> {
  const grouped: Partial<Record<AlgorithmId, SweepPoint[]>> = {};
  for (const p of points) {
    const arr = (grouped[p.algorithm] ??= []);
    arr.push(p);
  }

  const best: Partial<Record<AlgorithmId, SweepPoint>> = {};
  (Object.keys(grouped) as AlgorithmId[]).forEach((alg) => {
    const list = grouped[alg] ?? [];
    const qualifying = list.filter((p) => p.recall_at_10 >= targetRecall);
    if (qualifying.length > 0) {
      qualifying.sort((a, b) => b.qps - a.qps);
      best[alg] = qualifying[0];
    } else if (list.length > 0) {
      const sorted = [...list].sort((a, b) => b.recall_at_10 - a.recall_at_10);
      best[alg] = sorted[0];
    }
  });
  return best;
}
