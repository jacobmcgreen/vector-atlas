import { describe, expect, it } from 'vitest';
import { buildUrlSearch, parseUrlState, type UrlAppState } from './urlState';

const DEFAULTS: UrlAppState = {
  mode: 'explore',
  algo: 'hnsw',
  q: 'king - man + woman',
  param: 32,
};

describe('urlState deep-linking', () => {
  it('parses valid mode, algo, q, and param from query string', () => {
    const parsed = parseUrlState(
      '?mode=race&algo=binary_quant&q=paris+-+france+%2B+japan&param=80',
      DEFAULTS
    );
    expect(parsed).toEqual({
      mode: 'race',
      algo: 'binary_quant',
      q: 'paris - france + japan',
      param: 80,
    });
  });

  it('falls back safely on invalid mode/algo and clamps out-of-range param', () => {
    const parsed = parseUrlState('?mode=bogus&algo=sq8&param=9999&q=', DEFAULTS);
    expect(parsed.mode).toBe('explore');
    expect(parsed.algo).toBe('sq8');
    expect(parsed.param).toBe(120); // sq8 paramMax
    expect(parsed.q).toBe(DEFAULTS.q);
  });

  it('round-trips serialized URL search parameters', () => {
    const state: UrlAppState = {
      mode: 'filter_lab',
      algo: 'ivf_pq',
      q: 'quantum physics black hole',
      param: 12,
    };
    const search = buildUrlSearch(state);
    const roundTripped = parseUrlState(search, DEFAULTS);
    expect(roundTripped).toEqual(state);
  });
});
