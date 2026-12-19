export type ScreenId =
  | "overview"
  | "data"
  | "labeling"
  | "validation"
  | "results"
  | "paper"
  | "live"
  | "online"
  | "contour"
  | "repro";

export interface OverviewData {
  model_version: string;
  run_id: string;
  evaluated_part: string;
  rows_scored: number;
  rows_in_part: number;
  symbols_scored: number;
  kpis: {
    model: { macro_f1: number; ci_low: number; ci_high: number };
    rule_based: { macro_f1: number; ci_low: number; ci_high: number };
    majority: { macro_f1: number; ci_low: number; ci_high: number };
    no_rd: {
      macro_f1: number;
      ci_low: number;
      ci_high: number;
      diff_point: number;
      diff_low: number;
      diff_high: number;
    };
    diff_vs_rule: { point: number; low: number; high: number };
  };
  reproducibility: {
    tests_passed: number;
    coverage_pct: number;
    clean_room_commit: string;
    clean_room_wall_time: string;
    clean_room_steps: number;
    peak_memory_gib: number;
    docker_min_ram_gb: number;
    rebuilt_model: string;
    model_sha256_prefix: string;
    archive_name: string;
    archive_sha256: string;
    val_raw_macro_f1: number;
    val_full_macro_f1: number;
    demo_received: number;
    demo_duplicates: number;
    demo_ok: number;
    demo_no_signal: number;
    perf_p95_ms: number;
    perf_p50_ms: number;
    perf_budget_ms: number;
  };
}

export interface AuditData {
  cards: {
    files: number;
    symbols: number;
    rows: number;
    days: number;
    period: string;
    missing_days: string;
    sha_verified: string;
    coverage_pct: number;
    duplicates: number;
    nan_count: number;
    ohlc_violations: number;
    gaps: number;
    missing_minutes: number;
    segments: number;
    short_segments: number;
    zero_volume_rows: number;
    zero_volume_pct: number;
    flat_ohlc_runs: number;
    outliers_flagged: number;
    universe_symbols: number;
    outside_universe_symbols: number;
    midnight_resets: number;
    midnight_jump_median: number;
    intraday_step_median: number;
    rd_day_ret_corr: number;
  };
  days: string[];
  heatmap: {
    symbol: string;
    in_universe: boolean;
    days: number[];
  }[];
  zero_vol_hist: {
    range: string;
    count: number;
    bin_start: number;
  }[];
  rd_profile_symbol: string;
  rd_profile: {
    ts: number;
    label: string;
    rd: number;
    close: number;
    is_midnight: boolean;
  }[];
  rd_lead: {
    lag: number;
    lag_label: string;
    rd_corr: number | null;
    ret_autocorr: number | null;
  }[];
  signal_barrier: {
    values_neg1: number;
    values_pos1: number;
    past_10m_agree: number;
    future_10m_agree: number;
    risk: string;
    policy: string;
  };
}

export interface GridPoint {
  horizon: number;
  k: number;
  rho: number;
  min_duration: number;
  sell: number;
  neutral: number;
  buy: number;
  defined_share: number;
  run_median_buy: number;
  run_median_sell: number;
  switches_per_1000: number;
  day_min_side: number;
  day_std_buy: number;
  tercile_min_side: number;
  passes: boolean;
}

export interface CandlePoint {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface LabelingData {
  symbol: string;
  slice_label: string;
  selected: { horizon: number; k: number; rho: number; min_duration: number };
  v1: { horizon: number; k: number; rho: number; min_duration: number };
  params: Record<string, unknown>;
  purge_bars: number;
  label_available_offset_min: number;
  excluded_counts: Record<string, number>;
  grid: GridPoint[];
  candles: CandlePoint[];
  labels_by_key: Record<string, (number | null)[]>;
  feature_schema: {
    version: string;
    n_features: number;
    window_size: number;
    lookback: number;
    rd_lag_bars: number;
    schema_hash: string;
    dtype: string;
    groups: {
      group: string;
      count: number;
      features: { name: string; description: string; lookback: number }[];
    }[];
  };
}

export interface MlData {
  split: {
    frozen_at: string;
    purge_bars: number;
    embargo_bars: number;
    universe_symbols: number;
    parts: {
      name: string;
      period: string;
      days: number;
      examples: number;
      color: string;
    }[];
  };
  journal: {
    index: number;
    accessed_at: string;
    model: string;
    code_version: string;
    compared: string[];
    note: string;
  }[];
  model_zoo: {
    name: string;
    kind: string;
    macro_f1: number;
    ci_low: number;
    ci_high: number;
    diff: number | null;
    diff_low: number | null;
    diff_high: number | null;
    verdict: string;
    false_per_1000: number;
    latency_p95_ms: number | null;
    train_seconds: number | null;
    runtime_dep_mb: number | null;
    model_bytes: number | null;
    trees: number | null;
    safe_serialization: boolean;
    deterministic: boolean;
    ece: number | null;
  }[];
  ablation: {
    name: string;
    macro_f1: number;
    ci_low: number;
    ci_high: number;
    delta_vs_ref: number;
    minus_rule: number;
    minus_rule_low: number;
    minus_rule_high: number;
    false_per_1000: number;
    missed_share: number;
    features: number;
    note: string;
  }[];
}

export interface ResultsData {
  predictors: {
    key: string;
    label: string;
    macro_f1: number;
    ci_low: number;
    ci_high: number;
    balanced_acc: number;
    mcc: number;
    log_loss: number | null;
    false_per_1000: number;
    delay_median: number | null;
    missed_pct: number | null;
  }[];
  confusion: number[][];
  confusion_norm: number[][];
  per_class: {
    name: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }[];
  by_day: { segment: string; rows: number; majority?: number; rule_based?: number; model?: number }[];
  by_liquidity: { segment: string; rows: number; majority?: number; rule_based?: number; model?: number }[];
  by_sigma: { segment: string; rows: number; majority?: number; rule_based?: number; model?: number }[];
  rd_boundary: { segment: string; rows: number; model: number; no_rd: number }[];
  reliability: { bin: string; rows: number; confidence: number; accuracy: number }[];
  ece: number;
  abstention_pct: number;
  outside_universe: {
    symbols: number;
    rows: number;
    model_f1: number;
    model_ci_low: number;
    model_ci_high: number;
    rule_f1: number;
    diff_point: number;
  };
  error_summary: {
    neutral_vs_event_pct: number;
    wrong_sign_pct: number;
    hit_pct: number;
    miss_pct: number;
    false_alarm_pct: number;
    boundary_errors_val: {
      key: string;
      share_pct: number;
      error_rate_pct: number;
      error_share_pct: number;
      miss_pct: number;
      false_alarm_pct: number;
    }[];
  };
}

export interface TestBar {
  ts: number;
  time: number;
  rd: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  label: number | null;
  pred: number | null;
  p_sell: number | null;
  p_neutral: number | null;
  p_buy: number | null;
}

export interface TestCandlesData {
  period: string;
  symbols: string[];
  data: Record<string, { symbol: string; count: number; bars: TestBar[] }>;
}

export interface FixturesData {
  scenarios: Record<string, Record<string, unknown>>;
  nan_raw: string;
  wrong_contract: Record<string, unknown>;
}

export interface ServiceStatus {
  apiOnline: boolean;
  ready: boolean;
  readyReasons: string[];
  apiVersion: string | null;
  activeModel: string | null;
  schemaHash: string | null;
  rxOnline: boolean;
  rxCount: number | null;
  rxDuplicates: number | null;
  checkedAt: string | null;
}

export interface MsResultItem {
  schema_version: string;
  processing_id: string;
  symbol: string;
  timeframe: string;
  window_end_ts: number;
  status: string;
  reason?: string | null;
  task?: string | null;
  model_version?: string | null;
  prediction?: {
    label: string;
    score?: number;
    confidence?: number;
    probabilities?: Record<string, number>;
    abstained?: boolean;
  } | null;
  latency_ms?: number;
  [k: string]: unknown;
}

export interface WindowsApiResponse {
  envelope_reason: string | null;
  results: MsResultItem[];
  items: { duplicate: boolean; reason: string | null; processing_id: string | null }[];
}

export interface RxReceivedResponse {
  count: number;
  duplicates: number;
  conflicts: number;
  rejected: number;
  items: {
    schema_version?: string;
    symbol?: string;
    status?: string;
    reason?: string | null;
    window_end_ts?: number;
    processing_id?: string;
    prediction?: { label?: string; confidence?: number } | null;
    [k: string]: unknown;
  }[];
}

// ---- W1: paper trading (web/public/data/paper.json, copied from reports/paper-trading.json) ----

export interface PaperMetrics {
  cost_bps: number;
  exposure_pct: number | null;
  hit_rate_pct: number | null;
  long_gross_bps: number | null;
  short_gross_bps: number | null;
  max_drawdown_bps: number | null;
  mean_per_day_bps: number | null;
  mean_trade_bars: number | null;
  per_day_bps: Record<string, number>;
  total_bps: number | null;
  trades: number | null;
  turnover_per_1000_bars: number | null;
}

export interface PaperPaired {
  alpha: number | null;
  block_minutes: number | null;
  ci_low_bps: number | null;
  ci_high_bps: number | null;
  daily_ci_low_bps: number | null;
  daily_ci_high_bps: number | null;
  mean_daily_diff_bps: number | null;
  n_blocks: number | null;
  n_boot: number | null;
  n_days: number | null;
  total_diff_bps: number | null;
}

/** delay -> strategy -> cost -> value */
export type PaperByDelay<T> = Record<string, Record<string, Record<string, T>>>;

export interface PaperPart {
  window: { start: string; end: string };
  days: string[];
  symbols: number;
  bars: number;
  prediction_rows: number;
  step_min: number;
  ts_ms: number[];
  curves: PaperByDelay<number[]>;
  results: PaperByDelay<PaperMetrics>;
  paired: Record<string, { model_vs_buy_and_hold: PaperPaired; model_vs_flat: PaperPaired }>;
  rule_based: { included: boolean; reason: string | null };
  per_symbol_bps: Record<string, Record<string, Record<string, number>>>;
}

export interface PaperData {
  disclaimer: string;
  config: {
    cost_grid_bps: number[];
    entry_delay_bars: number[];
    fee_bps: number;
    slippage_bps: number;
    alpha: number;
  };
  config_sha256: string;
  parts: Record<"val" | "test", PaperPart>;
}

// ---- W2: live worker status (/live/status, /live/recent, /live/paper) ----

export interface LiveAgeStats {
  n: number;
  median_ms: number | null;
  p95_ms: number | null;
  max_ms: number | null;
  share_over_15min: number | null;
}

export interface LiveStatus {
  source: string;
  api_host: string | null;
  model_version: string | null;
  uptime_s: number;
  now_ms: number;
  last_envelope_ms: number | null;
  envelopes: number;
  envelopes_rejected: Record<string, number>;
  items_by_state: Record<string, number>;
  warmup_reasons: Record<string, number>;
  results: Record<string, number>;
  age_from_close: LiveAgeStats;
  poll: {
    last_poll_ts_ms: number | null;
    last_http_status: number | null;
    last_latency_ms: number | null;
    polls_ok: number;
    polls_failed: number;
    auth_ok: boolean | null;
  } | null;
}

export interface LiveRecentItem {
  symbol: string;
  window_end_ts: number | null;
  receive_ts: number;
  age_from_close_ms: number | null;
  status: string;
  reason: string | null;
  label: string | null;
  probabilities: Record<string, number> | null;
  confidence: number | null;
}

export interface LivePaper {
  source: string;
  disclaimer: string;
  entry_rule: string;
  generated_at_ms: number;
  cost_bps_per_side: number | null;
  symbols: number | null;
  bars: number | null;
  settled_bars: number | null;
  pending_signals: number | null;
  portfolio: {
    total_bps: number | null;
    gross_bps: number | null;
    cost_bps: number | null;
    trades: number | null;
    exposure_pct: number | null;
    equity: { step_min: number; ts_ms: number[]; bps: (number | null)[] };
  };
  per_symbol: Record<string, { pnl_bps: number | null; trades: number }>;
  positions: Record<string, { position: number; signal_window_end_ts: number | null }>;
}

export type LivePillKind = "ok" | "warn" | "err" | "off" | "mock";

export interface LiveBundle {
  reachable: boolean;
  status: LiveStatus | null;
  recent: LiveRecentItem[];
  paper: LivePaper | null;
  /** false until the first /live fetch round has finished */
  loaded: boolean;
  checkedAt: string | null;
}
