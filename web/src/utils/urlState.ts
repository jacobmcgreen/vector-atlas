import {
  ALGORITHM_CONFIGS,
  ALGORITHM_ORDER,
  type AlgorithmId,
  type ExplorerMode,
} from '../types/contracts';

export interface UrlAppState {
  mode: ExplorerMode;
  algo: AlgorithmId;
  q: string;
  param: number;
}

const VALID_MODES = new Set<ExplorerMode>([
  'explore',
  'race',
  'filter_lab',
  'build_lab',
  'byo',
]);

const VALID_ALGOS = new Set<AlgorithmId>(ALGORITHM_ORDER);

export function parseUrlState(
  search: string,
  defaults: UrlAppState
): UrlAppState {
  const params = new URLSearchParams(search.startsWith('?') ? search : `?${search}`);

  const rawMode = params.get('mode') as ExplorerMode | null;
  const mode: ExplorerMode = rawMode && VALID_MODES.has(rawMode) ? rawMode : defaults.mode;

  const rawAlgo = params.get('algo') as AlgorithmId | null;
  const algo: AlgorithmId = rawAlgo && VALID_ALGOS.has(rawAlgo) ? rawAlgo : defaults.algo;

  const cfg = ALGORITHM_CONFIGS[algo];
  const rawParam = params.get('param');
  let param = algo === defaults.algo ? defaults.param : cfg.defaultParam;
  if (rawParam !== null && rawParam.trim() !== '') {
    const parsed = Number(rawParam);
    if (Number.isFinite(parsed)) {
      param = Math.max(cfg.paramMin, Math.min(cfg.paramMax, Math.round(parsed)));
    }
  }

  const rawQ = params.get('q');
  const q = rawQ !== null && rawQ.trim().length > 0 ? rawQ.trim() : defaults.q;

  return { mode, algo, q, param };
}

export function buildUrlSearch(state: UrlAppState): string {
  const params = new URLSearchParams();
  params.set('mode', state.mode);
  params.set('algo', state.algo);
  if (state.q.trim().length > 0) {
    params.set('q', state.q.trim());
  }
  params.set('param', String(Math.round(state.param)));
  return `?${params.toString()}`;
}

export function syncUrlState(state: UrlAppState): void {
  if (typeof window === 'undefined' || !window.history?.replaceState) return;
  const nextSearch = buildUrlSearch(state);
  const currentUrl = new URL(window.location.href);
  if (currentUrl.search === nextSearch) return;
  currentUrl.search = nextSearch;
  try {
    window.history.replaceState(null, '', currentUrl.toString());
  } catch {
    // Ignore history errors in sandboxed iframes
  }
}

export function buildShareUrl(state: UrlAppState): string {
  const search = buildUrlSearch(state);
  if (typeof window === 'undefined') return search;
  const url = new URL(window.location.href);
  url.search = search;
  return url.toString();
}
