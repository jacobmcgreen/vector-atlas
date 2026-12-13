import { describe, expect, it } from 'vitest';
import {
  buildByoDataset,
  computePca3D,
  generateSampleManifoldText,
  parseByoVectors,
} from './byoParser';

describe('byoParser & in-browser PCA', () => {
  it('parses JSON array of labeled objects and projects via PCA to 3D', () => {
    const raw = JSON.stringify([
      { label: 'alpha', vector: [1, 0, 0, 0] },
      { label: 'beta', vector: [0.9, 0.2, 0, 0] },
      { label: 'gamma', vector: [0, 1, 0, 0] },
      { label: 'delta', vector: [0, 0, 1, 0.5] },
      { label: 'epsilon', vector: [0, 0, 0.9, 0.6] },
    ]);
    const parsed = parseByoVectors(raw, 'test.json');
    expect(parsed.labels).toEqual(['alpha', 'beta', 'gamma', 'delta', 'epsilon']);
    expect(parsed.dim).toBe(4);

    const { coords3d, pca } = computePca3D(parsed.vectors);
    expect(coords3d.length).toBe(5);
    expect(pca.mean.length).toBe(4);
    expect(pca.components.length).toBe(3);
    expect(pca.scale).toBeGreaterThan(0);
  });

  it('parses CSV with header + string labels and builds full v2 Dataset3D', () => {
    const sample = generateSampleManifoldText('swiss_roll');
    const parsed = parseByoVectors(sample.text, sample.title);
    expect(parsed.vectors.length).toBe(180);
    expect(parsed.dim).toBe(6);

    const ds = buildByoDataset(parsed, sample.title);
    expect(ds.count).toBe(180);
    expect(ds.cluster_names?.length).toBeGreaterThanOrEqual(2);
    expect(ds.voronoi?.length).toBeGreaterThanOrEqual(2);
    expect(ds.vamana_prune_diff?.pass1_edges.length).toBeGreaterThan(0);
    expect(ds.hnsw_build_stages?.length).toBe(6);
  });

  it('rejects malformed or undersized vector inputs cleanly', () => {
    expect(() => parseByoVectors('[[1,2],[3,4]]')).toThrow(/at least 4/i);
    expect(() => parseByoVectors('{"vectors": [[1,2],[1,2,3],[1,2],[1,2]]}')).toThrow(
      /mismatch/i
    );
  });
});
