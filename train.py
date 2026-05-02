"""
vwap_wave full-strategy experiment script.

Replaces the LLM training loop with vwap_wave NautilusTrader backtests.
The agent modifies the CONFIG section to tune the 4 Drysdale trading setups.
Each evaluation runs one 30-trading-day all-setups TopstepX backtest.

Usage: python3 train.py
"""

from __future__ import annotations

# ruff: noqa: E402

# ============================================================
# CONFIG — agent modifies this section.
# All defaults match ~/projects/vwap_wave/config/default.yaml.
# ============================================================

# Setup scores: minimum signal score required to take a trade.
SETUP_1_BASE_SCORE: int = 80# Discovery Continuation
SETUP_2_BASE_SCORE: int = 85# Fade Value Area Extremes
SETUP_3_BASE_SCORE: int = 80# Return to Value
SETUP_4_BASE_SCORE: int = 80# VWAP Bounce

# Per-setup enablement — disable losing setups to prevent MLL breaches.
# S1 (Discovery Continuation) is the profit engine (+$1,465 on 57 trades).
# S2/S3/S4 are suppressed because they drag combined PnL and cause MLL breaches.
SETUP_1_ENABLED: bool = True
SETUP_2_ENABLED: bool = False
SETUP_3_ENABLED: bool = False
SETUP_4_ENABLED: bool = False

# Shared setup parameters
STOP_DISTANCE_SETUP_1: float = 4.5
STOP_DISTANCE_SETUP_2: float = 5.0
STOP_DISTANCE_SETUP_3: float = 4.5
STOP_DISTANCE_SETUP_4: float = 4.0
FIRST_TOUCH_ONLY: bool = True
RR_BONUS_FLOOR: float = 2.0
RR_BONUS_POINTS_PER_RR: int = 5
RR_BONUS_MAX: int = 10

# Per-setup min RR (floor for each setup; global MIN_RR is the risk-engine floor)
MIN_RR_SETUP_1: float = 2.0
MIN_RR_SETUP_2: float = 2.5
MIN_RR_SETUP_3: float = 3.0
MIN_RR_SETUP_4: float = 2.0

# Setup 1: Discovery Continuation (hardening gates)
SETUP_1_ENTRY_ZONE_LOWER_SIGMA: float = 0.9
SETUP_1_ENTRY_ZONE_UPPER_SIGMA: float = 1.1
SETUP_1_REQUIRE_BAND_PIERCE: bool = False
SETUP_1_MIN_BODY_RATIO: float = 0.0
SETUP_1_MIN_CLOSE_RATIO: float = 0.0
SETUP_1_MIN_VWAP_SLOPE: float = 0.0
SETUP_1_TWO_BAR_CONFIRM: bool = False

# Setup 2: Fade Value Area Extremes
SETUP_2_MAX_VWAP_SLOPE: float = 0.2
SETUP_2_ATR_PROXIMITY_FALLBACK: float = 2.0
SETUP_2_ALLOW_FAILED_REGIMES: bool = False
SETUP_2_TARGET_OPPOSITE_VALUE_AREA: bool = False
SETUP_2_MIN_REJECT_WICK_RATIO: float = 0.21
SETUP_2_REQUIRE_PRIOR_BAND_TOUCH: bool = True

# Setup 3: Return to Value
SETUP_3_REQUIRE_RETEST: bool = False
SETUP_3_COOLDOWN_BARS: int = 0
SETUP_3_REQUIRE_CLOSE_INSIDE: bool = True
SETUP_3_ENTRY_ZONE_LOWER_SIGMA: float = 0.0
SETUP_3_ENTRY_ZONE_UPPER_SIGMA: float = 2.0
SETUP_3_USE_WICK_STOP: bool = False
SETUP_3_MIN_BODY_RATIO: float = 0.0
SETUP_3_MIN_CLOSE_RATIO: float = 0.0
SETUP_3_MAX_TRADES_PER_DAY: int = 5

# Setup 4: VWAP Bounce (most restrictive)
SETUP_4_MIN_DISCOVERY_BARS: int = 3
SETUP_4_MIN_SLOPE: float = 0.3
SETUP_4_MIN_WICK_RATIO: float = 0.4
SETUP_4_VWAP_PROXIMITY_FALLBACK: float = 2.0
SETUP_4_REQUIRE_PRIOR_BREAK: bool = False
SETUP_4_SEQUENCE_LENGTH: int = 2

# Regime acceptance
ACCEPTANCE_TIME_BARS_1M: int = 3
ACCEPTANCE_DISTANCE_ATR_MULT: float = 0.30
REGIME_PERSISTENCE_BARS: int = 2

# Risk
MIN_RR: float = 2.0
CUSHION_RISK_FRACTION: float = 0.50
PER_TRADE_RISK_USD: int = 150
MAX_OPEN_POSITIONS: int = 1
MAX_POSITION_CONTRACTS: int = 5
MAX_RISK_FRACTION_OF_DAILY_LOSS: float = 0.80
DAILY_PROFIT_THROTTLE_USD: int = 500

# Viability rescue — when backtests produce 0 trades, loosen gates
# in these steps until at least _MIN_VIABLE_TRADES appear.
_MAX_VIABILITY_RESCUES: int = 5
_MIN_VIABLE_TRADES: int = 1
# Each rescue step is applied cumulatively: step 0 starts from baseline CONFIG,
# step 1 adds on top of step 0, etc. After all steps exhausted, give up.
# NOTE: MIN_RR has a Pydantic floor of 2.0 (contracts/events.py:685) — cannot go lower.
# Rescue instead reduces stop distances to make the 2.0 RR gate easier to satisfy.
_RESCUE_STEPS: list[dict[str, object]] = [
    # Step 1: Allow Setup 3 to trade (the biggest signal source)
    {"SETUP_3_MAX_TRADES_PER_DAY": 5},
    # Step 2: Reduce stop distances — tighter stops = easier to find 2.0 RR targets
    {"STOP_DISTANCE_SETUP_1": 3.5, "STOP_DISTANCE_SETUP_2": 3.0,
     "STOP_DISTANCE_SETUP_3": 4.5, "STOP_DISTANCE_SETUP_4": 4.0},
    # Step 3: Widen Setup 1 entry zone
    {"SETUP_1_ENTRY_ZONE_LOWER_SIGMA": 0.5, "SETUP_1_ENTRY_ZONE_UPPER_SIGMA": 2.0},
    # Step 4: Loosen Setup 1 confirm candle gates
    {"SETUP_1_MIN_BODY_RATIO": 0.0, "SETUP_1_MIN_CLOSE_RATIO": 0.0},
    # Step 5: Kill-shot — max signal volume, tight stops, wide gates
    # NOTE: entry_zone_lower_sigma must be >0 (gt=0, not ge=0). Use 0.01 minimum.
    {"SETUP_3_MAX_TRADES_PER_DAY": 99,
     "STOP_DISTANCE_SETUP_1": 2.5, "STOP_DISTANCE_SETUP_2": 2.0,
     "STOP_DISTANCE_SETUP_3": 3.0, "STOP_DISTANCE_SETUP_4": 3.0,
     "SETUP_1_ENTRY_ZONE_LOWER_SIGMA": 0.01, "SETUP_1_ENTRY_ZONE_UPPER_SIGMA": 3.0,
     "SETUP_1_MIN_BODY_RATIO": 0.0, "SETUP_1_MIN_CLOSE_RATIO": 0.0},
]

# ============================================================
# HARNESS — do not modify below this line.
# ============================================================

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import median, pstdev

_VWAP_ROOT = Path.home() / "projects" / "vwap_wave"
_VWAP_PYTHON = _VWAP_ROOT / ".venv" / "bin" / "python"
_BACKTEST = _VWAP_ROOT / "spikes" / "backtest_runner.py"
_CONFIG = _VWAP_ROOT / "config" / "default.yaml"
_SYMBOLS = ["MGC"]
_FOLD_SIZE_TRADING_DAYS = 10
_NUM_FOLDS = 3
_MIN_TOTAL_TRADES = 15
_MIN_FOLD_TRADES = 3
_MAX_BEST_DAY_SHARE = 0.50
_SLIPPAGE_STRESS_ARGS = ["--slippage-ticks", "2", "--fee-per-contract-side", "2.00"]
_NEIGHBORHOOD_PARAM = "STOP_DISTANCE_SETUP_1"
_NEIGHBORHOOD_STEP = 0.50

# Forbidden fields — the agent must never change these; they are locked here.
_STARTING_BALANCE = "50000"
_MONTE_CARLO_ITERATIONS = 500


def _b(v: bool) -> str:
    return "true" if v else "false"


def _write_config(overrides: dict[str, object] | None = None) -> None:
    """Regenerate vwap_wave/config/default.yaml from the current CONFIG constants.

    This file is overwritten on every run so the config always matches train.py.
    Restore original with: git -C ~/projects/vwap_wave checkout -- config/default.yaml
    """
    if overrides:
        previous: dict[str, object] = {}
        for key, value in overrides.items():
            if key not in globals():
                raise KeyError(f"Unknown CONFIG override: {key}")
            previous[key] = globals()[key]
            globals()[key] = value
        try:
            _write_config()
        finally:
            for key, value in previous.items():
                globals()[key] = value
        return

    _CONFIG.write_text(f"""\
# Written by autoresearch/train.py — do not edit manually.
# Restore with: git -C ~/projects/vwap_wave checkout -- config/default.yaml
execution_mode: signal_only
account_type: combine
account_size: "50K"

enabled_instruments: ["MES", "MNQ", "MGC"]
allow_minis: false

timezone_trading: "America/New_York"
timezone_flatten: "America/Chicago"
trade_start_et: "09:30"
trade_end_et: "16:00"
flatten_time_ct: "15:00"

max_open_positions_total: {MAX_OPEN_POSITIONS}
max_position_contracts: {MAX_POSITION_CONTRACTS}
max_trades_per_day: 99
per_trade_risk_usd: "{PER_TRADE_RISK_USD}"
personal_daily_loss_lock_usd: "200"
daily_profit_throttle_usd: "{DAILY_PROFIT_THROTTLE_USD}"
safety_buffer_usd: "300"
cushion_risk_fraction: "{CUSHION_RISK_FRACTION}"
min_rr: "{MIN_RR}"
funded_min_rr: "2.5"
max_risk_fraction_of_daily_loss: "{MAX_RISK_FRACTION_OF_DAILY_LOSS}"
max_consecutive_losses: 2

acceptance_time_bars_1m: {ACCEPTANCE_TIME_BARS_1M}
acceptance_time_bars_5m: 1
acceptance_distance_atr_mult: "{ACCEPTANCE_DISTANCE_ATR_MULT}"
regime_persistence_bars: {REGIME_PERSISTENCE_BARS}
first_touch_only: {_b(FIRST_TOUCH_ONLY)}

stop_buffer_atr_mult: "0.10"
max_slippage_ticks: 2
slippage_reserve_usd: "10"
fees_reserve_usd: "5"

setup_enabled:
  setup_1: {_b(SETUP_1_ENABLED)}
  setup_2: {_b(SETUP_2_ENABLED)}
  setup_3: {_b(SETUP_3_ENABLED)}
  setup_4: {_b(SETUP_4_ENABLED)}

news_filter_enabled: true
news_block_windows:
  - name: FOMC
    start_et: "13:45"
    end_et: "14:15"
    enabled: true
fake_cvd_from_candles: false
volume_climax_mult: "1.25"
use_cvd_if_available: true

compliance_confirmed: false
live_trading: false

strategy:
  symbol: MES
  nautilus_instrument_id: MESM6.SIM
  bar_timeframe: 1m
  bar_aggregation_minutes: 1
  signal_expiry_minutes: 1
  recent_bar_window: 10

setups:
  enabled:
    setup_1: {_b(SETUP_1_ENABLED)}
    setup_2: {_b(SETUP_2_ENABLED)}
    setup_3: {_b(SETUP_3_ENABLED)}
    setup_4: {_b(SETUP_4_ENABLED)}
  evaluation_priority: [setup_2, setup_3, setup_1, setup_4]
  stop_distance_points_setup_1: "{STOP_DISTANCE_SETUP_1}"
  stop_distance_points_setup_2: "{STOP_DISTANCE_SETUP_2}"
  stop_distance_points_setup_3: "{STOP_DISTANCE_SETUP_3}"
  stop_distance_points_setup_4: "{STOP_DISTANCE_SETUP_4}"
  min_rr_setup_1: "{MIN_RR_SETUP_1}"
  min_rr_setup_2: "{MIN_RR_SETUP_2}"
  min_rr_setup_3: "{MIN_RR_SETUP_3}"
  min_rr_setup_4: "{MIN_RR_SETUP_4}"
  base_scores:
    setup_1: {SETUP_1_BASE_SCORE}
    setup_2: {SETUP_2_BASE_SCORE}
    setup_3: {SETUP_3_BASE_SCORE}
    setup_4: {SETUP_4_BASE_SCORE}
  rr_bonus_floor: "{RR_BONUS_FLOOR}"
  rr_bonus_points_per_rr: "{RR_BONUS_POINTS_PER_RR}"
  rr_bonus_max: {RR_BONUS_MAX}
  first_touch_only: {_b(FIRST_TOUCH_ONLY)}
  # Setup 1 hardening
  setup_1_entry_zone_lower_sigma: "{SETUP_1_ENTRY_ZONE_LOWER_SIGMA}"
  setup_1_entry_zone_upper_sigma: "{SETUP_1_ENTRY_ZONE_UPPER_SIGMA}"
  setup_1_require_band_pierce: {_b(SETUP_1_REQUIRE_BAND_PIERCE)}
  setup_1_min_body_ratio: "{SETUP_1_MIN_BODY_RATIO}"
  setup_1_min_close_ratio: "{SETUP_1_MIN_CLOSE_RATIO}"
  setup_1_min_vwap_slope: "{SETUP_1_MIN_VWAP_SLOPE}"
  setup_1_two_bar_confirm: {_b(SETUP_1_TWO_BAR_CONFIRM)}
  # Setup 2
  setup_2_max_vwap_slope: "{SETUP_2_MAX_VWAP_SLOPE}"
  setup_2_atr_proximity_fallback: "{SETUP_2_ATR_PROXIMITY_FALLBACK}"
  setup_2_allow_failed_regimes: {_b(SETUP_2_ALLOW_FAILED_REGIMES)}
  setup_2_target_opposite_value_area: {_b(SETUP_2_TARGET_OPPOSITE_VALUE_AREA)}
  setup_2_min_reject_wick_ratio: "{SETUP_2_MIN_REJECT_WICK_RATIO}"
  setup_2_require_prior_band_touch: {_b(SETUP_2_REQUIRE_PRIOR_BAND_TOUCH)}
  # Setup 3
  setup_3_require_retest: {_b(SETUP_3_REQUIRE_RETEST)}
  setup_3_cooldown_bars: {SETUP_3_COOLDOWN_BARS}
  setup_3_require_close_inside: {_b(SETUP_3_REQUIRE_CLOSE_INSIDE)}
  setup_3_entry_zone_lower_sigma: "{SETUP_3_ENTRY_ZONE_LOWER_SIGMA}"
  setup_3_entry_zone_upper_sigma: "{SETUP_3_ENTRY_ZONE_UPPER_SIGMA}"
  setup_3_use_wick_stop: {_b(SETUP_3_USE_WICK_STOP)}
  setup_3_min_body_ratio: "{SETUP_3_MIN_BODY_RATIO}"
  setup_3_min_close_ratio: "{SETUP_3_MIN_CLOSE_RATIO}"
  setup_3_max_trades_per_day: {SETUP_3_MAX_TRADES_PER_DAY}
  # Setup 4
  setup_4_min_discovery_bars: {SETUP_4_MIN_DISCOVERY_BARS}
  setup_4_min_slope: "{SETUP_4_MIN_SLOPE}"
  setup_4_min_wick_ratio: "{SETUP_4_MIN_WICK_RATIO}"
  setup_4_vwap_proximity_fallback: "{SETUP_4_VWAP_PROXIMITY_FALLBACK}"
  setup_4_require_prior_break: {_b(SETUP_4_REQUIRE_PRIOR_BREAK)}
  setup_4_sequence_length: {SETUP_4_SEQUENCE_LENGTH}

scoring:
  enabled: false
  min_scores:
    setup_1: {SETUP_1_BASE_SCORE}
    setup_2: {SETUP_2_BASE_SCORE}
    setup_3: {SETUP_3_BASE_SCORE}
    setup_4: {SETUP_4_BASE_SCORE}
  dimension_cap: 25
  rr_min_for_points: "2.0"
  rr_perfect: "5.0"
  unknown_first_touch_points: 6
  unknown_orderflow_points: 10

regime:
  acceptance_time_bars_1m: {ACCEPTANCE_TIME_BARS_1M}
  acceptance_time_bars_5m: 1
  acceptance_distance_atr_mult: "{ACCEPTANCE_DISTANCE_ATR_MULT}"
  volume_confirmation_multiplier: "0.8"
  volume_window: 20
  atr_window: 14
  failure_persistence_bars: 1
  balance_persistence_bars: 1
  auto_reset_on_session: true

orderflow:
  volume_climax_window: 20
  volume_climax_min_history: 5
  volume_climax_threshold: "1.25"
  use_cvd_if_available: true
  fake_cvd_from_candles: false

levels:
  profile_tick_size: "0.25"
  value_area_fraction: "0.70"
  ib_start_et: "09:30"
  ib_minutes: 60
  include_prior_high_low: true
  include_prior_close: true
  include_ib_extensions: true
  ib_extension_multipliers: ["1", "1.5", "2"]

risk:
  stale_account_threshold_s: "5.0"
  min_stop_distance_ticks: "1"
  max_stop_distance_ticks: "160"
  safety_buffer_per_trade_mult: "3"
  safety_buffer_mll_mult: "0.10"
  enforce_trade_window: false
  enforce_max_trades_per_day: false
  enforce_flatten_time: true

execution:
  order_time_in_force: DAY
  client_tag_prefix: VWAPWAVE

backtest:
  starting_balance: "{_STARTING_BALANCE}"
  slippage_ticks: "1"
  fee_per_contract_side: "1.34"
  synthetic_start_price: "5260.0"
  synthetic_num_bars: 120
  synthetic_seed: 42
  monte_carlo_iterations: {_MONTE_CARLO_ITERATIONS}
""")


def _load_env() -> dict[str, str]:
    env = os.environ.copy()
    env_file = _VWAP_ROOT / ".env"
    if env_file.exists():
        for raw in env_file.read_text().splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                env[key.strip()] = val.strip().strip('"').strip("'")
    return env


@dataclass(frozen=True)
class SymbolResult:
    symbol: str
    output: str
    net_pnl: float
    mll_breached: bool
    total_trades: int
    setup_perf: dict[str, tuple[int, float]]


@dataclass(frozen=True)
class EvaluationResult:
    net_pnl: float
    mll_breached: bool
    total_trades: int
    setup_perf: dict[str, tuple[int, float]]
    symbols: list[SymbolResult]


@dataclass(frozen=True)
class RobustDiagnostics:
    robust_score: float
    candidate_status: str
    gates_passed: bool
    gates_failed: tuple[str, ...]
    median_fold_pnl: float
    worst_fold_pnl: float
    fold_pnl_stddev: float
    min_fold_trades: int
    zero_trade_folds: int
    best_day_pnl: float
    best_day_share: float
    remove_best_day_pnl: float
    monte_carlo_breach_probability: float
    topstep_pass_proxy: float


@dataclass(frozen=True)
class StressResult:
    name: str
    net_pnl: float
    robust_score: float
    gates_passed: bool
    mll_breached: bool
    total_trades: int


@dataclass(frozen=True)
class NeighborhoodResult:
    param: str
    value: float
    net_pnl: float
    robust_score: float
    gates_passed: bool
    min_fold_trades: int


@dataclass(frozen=True)
class CascadeReport:
    diagnostics: RobustDiagnostics
    slippage: StressResult | None
    neighborhood: tuple[NeighborhoodResult, ...]
    promotion_ready: bool


@dataclass(frozen=True)
class FoldResult:
    name: str
    start: str
    end: str
    result: SymbolResult


def _iso_day_start(day: date) -> str:
    return f"{day.isoformat()}T00:00:00Z"


def _iso_day_end(day: date) -> str:
    return f"{day.isoformat()}T23:59:59Z"


def _trading_days_ending(as_of: date, count: int) -> list[date]:
    days: list[date] = []
    cur = as_of
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur -= timedelta(days=1)
    return list(reversed(days))


def _build_mes_fold_windows(as_of: date) -> list[tuple[str, str, str]]:
    days = _trading_days_ending(as_of, _FOLD_SIZE_TRADING_DAYS * _NUM_FOLDS)
    folds: list[tuple[str, str, str]] = []
    for idx in range(_NUM_FOLDS):
        chunk = days[idx * _FOLD_SIZE_TRADING_DAYS: (idx + 1) * _FOLD_SIZE_TRADING_DAYS]
        folds.append((f"fold_{idx + 1}", _iso_day_start(chunk[0]), _iso_day_end(chunk[-1])))
    return folds


def _latest_available_mes_date() -> date:
    dates: list[date] = []
    data_dir = _VWAP_ROOT / "data"
    for path in data_dir.glob("topstepx_CON_F_US_MES*_1m_*.raw.jsonl"):
        if path.stat().st_size == 0:
            continue
        match = re.search(r"_(\d{4}-\d{2}-\d{2})\.raw\.jsonl$", path.name)
        if match:
            dates.append(date.fromisoformat(match.group(1)))
    if not dates:
        raise RuntimeError("No cached MES TopstepX raw files found")
    return max(dates)


def _run(
    env: dict[str, str],
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    extra_args: list[str] | None = None,
) -> str:
    cmd = [
        str(_VWAP_PYTHON),
        str(_BACKTEST),
        "--source",
        "topstepx",
        "--symbol",
        symbol,
        "--max-signal-details",
        "0",
    ]
    # Build --setups from CONFIG per-setup enablement booleans
    enabled_setups = []
    for s in ("SETUP_1_ENABLED", "SETUP_2_ENABLED", "SETUP_3_ENABLED", "SETUP_4_ENABLED"):
        if globals().get(s, True):
            enabled_setups.append(s.replace("_ENABLED", "").lower())
    if enabled_setups:
        cmd += ["--setups", ",".join(enabled_setups)]
    if start and end:
        cmd += ["--start", start, "--end", end]
    else:
        cmd += ["--days", "30"]
    if extra_args:
        cmd += extra_args
    r = subprocess.run(
        cmd, capture_output=True, text=True, env=env,
        cwd=str(_VWAP_ROOT), timeout=300,
    )
    return r.stdout + r.stderr


def _parse_setup(output: str, setup_id: str) -> tuple[int, float]:
    for line in output.splitlines():
        if f"    {setup_id}: trades=" in line:
            t = re.search(r"trades=(\d+)", line)
            p = re.search(r"net=\$(-?[\d.]+)", line)
            return (int(t.group(1)) if t else 0), (float(p.group(1)) if p else 0.0)
    return 0, 0.0


def _parse_combined(output: str) -> tuple[float, bool, int]:
    pnl = 0.0
    total_trades = 0
    money_pattern = r"\$(-?[\d,]+(?:\.\d+)?)"
    for line in output.splitlines():
        if "  Net PnL:" in line:
            m = re.search(money_pattern, line)
            if m:
                pnl = float(m.group(1).replace(",", ""))
        elif "  Simulated trades:" in line or "  Nautilus trades:" in line:
            m = re.search(r"(\d+)", line)
            if m:
                total_trades = int(m.group(1))
    return pnl, "MLL breached:        True" in output, total_trades


def _parse_daily_pnl(output: str) -> dict[str, float]:
    daily: dict[str, float] = {}
    in_block = False
    for line in output.splitlines():
        if line.strip() == "Daily PnL:":
            in_block = True
            continue
        if in_block:
            if not line.strip():
                break
            m = re.search(r"(\d{4}-\d{2}-\d{2}):\s+\$(-?[\d.]+)", line)
            if m:
                daily[m.group(1)] = float(m.group(2))
    return daily


def _parse_percent_line(output: str, label: str) -> float | None:
    for line in output.splitlines():
        if label in line:
            m = re.search(r"(-?[\d.]+)%", line)
            if m:
                return float(m.group(1)) / 100.0
    return None


def _aggregate_daily_pnl(folds: list[FoldResult]) -> dict[str, float]:
    daily: dict[str, float] = {}
    for fold in folds:
        for day, pnl in _parse_daily_pnl(fold.result.output).items():
            daily[day] = daily.get(day, 0.0) + pnl
    return daily


def calculate_robust_diagnostics(result: EvaluationResult, folds: list[FoldResult]) -> RobustDiagnostics:
    fold_pnls = [fold.result.net_pnl for fold in folds]
    fold_trades = [fold.result.total_trades for fold in folds]
    min_fold_trades = min(fold_trades) if fold_trades else 0
    zero_trade_folds = sum(1 for trades in fold_trades if trades == 0)
    median_fold_pnl = float(median(fold_pnls)) if fold_pnls else 0.0
    worst_fold_pnl = min(fold_pnls) if fold_pnls else 0.0
    fold_pnl_stddev = float(pstdev(fold_pnls)) if len(fold_pnls) > 1 else 0.0

    daily = _aggregate_daily_pnl(folds)
    best_day_pnl = max(daily.values()) if daily else 0.0
    positive_best_day = max(best_day_pnl, 0.0)
    best_day_share = positive_best_day / result.net_pnl if result.net_pnl > 0 else 0.0
    remove_best_day_pnl = result.net_pnl - positive_best_day
    monte_carlo_breach_probability = max(
        (_parse_percent_line(fold.result.output, "Monte Carlo breach") or 0.0) for fold in folds
    ) if folds else 0.0

    gates_failed: list[str] = []
    if result.mll_breached:
        gates_failed.append("mll_breached")
    if result.total_trades < _MIN_TOTAL_TRADES:
        gates_failed.append(f"total_trades_below_{_MIN_TOTAL_TRADES}")
    if min_fold_trades < _MIN_FOLD_TRADES:
        gates_failed.append(f"fold_trades_below_{_MIN_FOLD_TRADES}")
    if zero_trade_folds:
        gates_failed.append("zero_trade_fold")
    if best_day_share > _MAX_BEST_DAY_SHARE:
        gates_failed.append("best_day_dependency")
    if result.net_pnl > 0 and remove_best_day_pnl <= 0:
        gates_failed.append("best_day_removal_failure")
    if monte_carlo_breach_probability > 0.05:
        gates_failed.append("monte_carlo_breach_risk")

    low_trade_penalty = max(0, _MIN_TOTAL_TRADES - result.total_trades) * 25.0
    fold_trade_penalty = sum(max(0, _MIN_FOLD_TRADES - trades) for trades in fold_trades) * 50.0
    best_day_penalty = max(0.0, best_day_share - _MAX_BEST_DAY_SHARE) * 400.0
    mll_penalty = 1000.0 if result.mll_breached else 0.0
    breach_penalty = monte_carlo_breach_probability * 500.0
    robust_score = (
        median_fold_pnl
        + 0.5 * worst_fold_pnl
        - 0.25 * fold_pnl_stddev
        - low_trade_penalty
        - fold_trade_penalty
        - best_day_penalty
        - mll_penalty
        - breach_penalty
    )
    topstep_pass_proxy = max(0.0, min(1.0, 1.0 - monte_carlo_breach_probability - max(0.0, best_day_share - _MAX_BEST_DAY_SHARE)))
    gates_passed = not gates_failed

    return RobustDiagnostics(
        robust_score=robust_score,
        candidate_status="stage1_pass" if gates_passed else "reject",
        gates_passed=gates_passed,
        gates_failed=tuple(gates_failed),
        median_fold_pnl=median_fold_pnl,
        worst_fold_pnl=worst_fold_pnl,
        fold_pnl_stddev=fold_pnl_stddev,
        min_fold_trades=min_fold_trades,
        zero_trade_folds=zero_trade_folds,
        best_day_pnl=best_day_pnl,
        best_day_share=best_day_share,
        remove_best_day_pnl=remove_best_day_pnl,
        monte_carlo_breach_probability=monte_carlo_breach_probability,
        topstep_pass_proxy=topstep_pass_proxy,
    )


def run_cascade_validation(env: dict[str, str], result: EvaluationResult, folds: list[FoldResult]) -> CascadeReport:
    diagnostics = calculate_robust_diagnostics(result, folds)
    if not diagnostics.gates_passed:
        return CascadeReport(diagnostics=diagnostics, slippage=None, neighborhood=(), promotion_ready=False)

    stress_result, stress_folds = evaluate_mes_folds(env, extra_args=_SLIPPAGE_STRESS_ARGS)
    stress_diag = calculate_robust_diagnostics(stress_result, stress_folds)
    slippage = StressResult(
        name="slippage_2_ticks_fee_2_side",
        net_pnl=stress_result.net_pnl,
        robust_score=stress_diag.robust_score,
        gates_passed=stress_diag.gates_passed and stress_result.net_pnl >= 0,
        mll_breached=stress_result.mll_breached,
        total_trades=stress_result.total_trades,
    )
    if not slippage.gates_passed:
        return CascadeReport(diagnostics=diagnostics, slippage=slippage, neighborhood=(), promotion_ready=False)

    neighborhood: list[NeighborhoodResult] = []
    base_value = float(globals()[_NEIGHBORHOOD_PARAM])
    for value in (base_value - _NEIGHBORHOOD_STEP, base_value + _NEIGHBORHOOD_STEP):
        neighbor_result, neighbor_folds = evaluate_mes_folds(
            env,
            config_overrides={_NEIGHBORHOOD_PARAM: round(value, 2)},
        )
        neighbor_diag = calculate_robust_diagnostics(neighbor_result, neighbor_folds)
        neighborhood.append(
            NeighborhoodResult(
                param=_NEIGHBORHOOD_PARAM,
                value=round(value, 2),
                net_pnl=neighbor_result.net_pnl,
                robust_score=neighbor_diag.robust_score,
                gates_passed=neighbor_diag.gates_passed and neighbor_diag.robust_score >= 0,
                min_fold_trades=neighbor_diag.min_fold_trades,
            )
        )
    _write_config()

    promotion_ready = bool(neighborhood) and all(row.gates_passed for row in neighborhood)
    return CascadeReport(
        diagnostics=diagnostics,
        slippage=slippage,
        neighborhood=tuple(neighborhood),
        promotion_ready=promotion_ready,
    )


def evaluate_all_symbols(env: dict[str, str]) -> EvaluationResult:
    setups = ["setup_1", "setup_2", "setup_3", "setup_4"]
    symbol_results: list[SymbolResult] = []

    for symbol in _SYMBOLS:
        output = _run(env, symbol)
        setup_perf = {setup: _parse_setup(output, setup) for setup in setups}
        net_pnl, mll_breached, total_trades = _parse_combined(output)
        symbol_results.append(
            SymbolResult(
                symbol=symbol,
                output=output,
                net_pnl=net_pnl,
                mll_breached=mll_breached,
                total_trades=total_trades,
                setup_perf=setup_perf,
            )
        )

    aggregate_setup_perf: dict[str, tuple[int, float]] = {}
    for setup in setups:
        aggregate_setup_perf[setup] = (
            sum(row.setup_perf[setup][0] for row in symbol_results),
            sum(row.setup_perf[setup][1] for row in symbol_results),
        )

    return EvaluationResult(
        net_pnl=sum(row.net_pnl for row in symbol_results),
        mll_breached=any(row.mll_breached for row in symbol_results),
        total_trades=sum(row.total_trades for row in symbol_results),
        setup_perf=aggregate_setup_perf,
        symbols=symbol_results,
    )


def evaluate_mes_folds(
    env: dict[str, str],
    *,
    extra_args: list[str] | None = None,
    config_overrides: dict[str, object] | None = None,
) -> tuple[EvaluationResult, list[FoldResult]]:
    if config_overrides:
        _write_config(config_overrides)
    setups = ["setup_1", "setup_2", "setup_3", "setup_4"]
    fold_results: list[FoldResult] = []
    for name, start, end in _build_mes_fold_windows(_latest_available_mes_date()):
        output = _run(env, "MES", start, end, extra_args=extra_args)
        setup_perf = {setup: _parse_setup(output, setup) for setup in setups}
        net_pnl, mll_breached, total_trades = _parse_combined(output)
        fold_results.append(
            FoldResult(
                name=name,
                start=start,
                end=end,
                result=SymbolResult(
                    symbol="MES",
                    output=output,
                    net_pnl=net_pnl,
                    mll_breached=mll_breached,
                    total_trades=total_trades,
                    setup_perf=setup_perf,
                ),
            )
        )

    aggregate_setup_perf: dict[str, tuple[int, float]] = {}
    for setup in setups:
        aggregate_setup_perf[setup] = (
            sum(row.result.setup_perf[setup][0] for row in fold_results),
            sum(row.result.setup_perf[setup][1] for row in fold_results),
        )
    aggregate = EvaluationResult(
        net_pnl=sum(row.result.net_pnl for row in fold_results),
        mll_breached=any(row.result.mll_breached for row in fold_results),
        total_trades=sum(row.result.total_trades for row in fold_results),
        setup_perf=aggregate_setup_perf,
        symbols=[row.result for row in fold_results],
    )
    return aggregate, fold_results


def _write_score(
    result: EvaluationResult,
    cascade: CascadeReport,
    rescue_steps: int = 0,
    folds: list[FoldResult] | None = None,
    total_seconds: float | None = None,
) -> None:
    folds = folds or []
    payload: dict[str, object] = {
        "objective": "robust_score",
        "backtest_status": "dead" if cascade.diagnostics.candidate_status == "dead" else cascade.diagnostics.candidate_status,
        "rescue_steps": rescue_steps,
        "robust_score": cascade.diagnostics.robust_score,
        "candidate_status": cascade.diagnostics.candidate_status,
        "gates_passed": cascade.diagnostics.gates_passed,
        "gates_failed": list(cascade.diagnostics.gates_failed),
        "promotion_ready": cascade.promotion_ready,
        "net_pnl": result.net_pnl,
        "mll_breached": result.mll_breached,
        "total_trades": result.total_trades,
        "median_fold_pnl": cascade.diagnostics.median_fold_pnl,
        "worst_fold_pnl": cascade.diagnostics.worst_fold_pnl,
        "min_fold_trades": cascade.diagnostics.min_fold_trades,
        "best_day_pnl": cascade.diagnostics.best_day_pnl,
        "best_day_share": cascade.diagnostics.best_day_share,
        "remove_best_day_pnl": cascade.diagnostics.remove_best_day_pnl,
        "topstep_pass_proxy": cascade.diagnostics.topstep_pass_proxy,
        "slippage_stress": None if cascade.slippage is None else {
            "name": cascade.slippage.name,
            "net_pnl": cascade.slippage.net_pnl,
            "robust_score": cascade.slippage.robust_score,
            "gates_passed": cascade.slippage.gates_passed,
            "mll_breached": cascade.slippage.mll_breached,
            "total_trades": cascade.slippage.total_trades,
        },
        "neighborhood": [
            {
                "param": row.param,
                "value": row.value,
                "net_pnl": row.net_pnl,
                "robust_score": row.robust_score,
                "gates_passed": row.gates_passed,
                "min_fold_trades": row.min_fold_trades,
            }
            for row in cascade.neighborhood
        ],
        "symbols": {
            row.symbol: {
                "net_pnl": row.net_pnl,
                "total_trades": row.total_trades,
                "mll_breached": row.mll_breached,
            }
            for row in result.symbols
        },
        "folds": [
            {
                "name": fold.name,
                "window": f"{fold.start} -> {fold.end}",
                "start": fold.start,
                "end": fold.end,
                "net_pnl": fold.result.net_pnl,
                "total_trades": fold.result.total_trades,
                "mll_breached": fold.result.mll_breached,
            }
            for fold in folds
        ],
        "setups": {
            setup: {"trades": trades, "net_pnl": pnl}
            for setup, (trades, pnl) in result.setup_perf.items()
        },
        "total_seconds": total_seconds,
    }

    for fold in folds:
        payload[f"{fold.name}_window"] = f"{fold.start} -> {fold.end}"
        payload[f"{fold.name}_pnl"] = fold.result.net_pnl
        payload[f"{fold.name}_trades"] = fold.result.total_trades
        payload[f"{fold.name}_mll"] = fold.result.mll_breached

    for setup, (trades, pnl) in result.setup_perf.items():
        payload[f"{setup}_pnl"] = pnl
        payload[f"{setup}_trades"] = trades

    Path("score.json").write_text(json.dumps(payload, indent=2) + "\n")


def _is_backtest_dead(result: EvaluationResult) -> bool:
    """A backtest is 'dead' if it produced 0 trades — not rejected, broken."""
    return result.total_trades == 0


def _has_config_error(folds: list[FoldResult]) -> bool:
    """Check if any fold output contains a Pydantic/config validation error."""
    for fold in folds:
        out = fold.result.output
        if "ValidationError" in out or "pydantic_core" in out or "greater_than_equal" in out:
            return True
    return False


def _validate_config() -> bool:
    """Check that the generated default.yaml passes Pydantic validation.

    Returns False if the config cannot be loaded, which means the rescue
    step produced values that violate field constraints (e.g. gt=0 violated
    by 0.0, or ge=2.0 violated by 1.0).
    """
    try:
        from vwap_wave.config import load_config
        load_config(_CONFIG)
        return True
    except Exception:
        return False


def _apply_rescue_step(step: dict[str, object]) -> None:
    """Loosen gates by applying one rescue step to CONFIG globals."""
    for key, value in step.items():
        if key not in globals():
            print(f"  [rescue] WARNING: unknown CONFIG key {key}, skipping", file=sys.stderr)
            continue
        old = globals()[key]
        if old != value:
            globals()[key] = type(old)(value) if not isinstance(old, bool) else bool(value)
            print(f"  [rescue] {key}: {old} → {value}")


def _run_viability_rescue(env: dict[str, str]) -> tuple[EvaluationResult, list[FoldResult], int]:
    """If backtest is dead (0 trades), progressively loosen gates and retry.
    
    Returns (result, folds, rescue_steps_applied). rescue_steps_applied=0
    means the original config was already viable.
    """
    steps_applied = 0
    print("\n  === VIABILITY CHECK ===")
    
    # First, run with current (baseline) config
    _write_config()
    result, folds = evaluate_mes_folds(env)
    
    if not _is_backtest_dead(result):
        print(f"  Viability: OK ({result.total_trades} trades)")
        return result, folds, 0
    
    # Distinguish crash from genuine 0-trade
    if _has_config_error(folds):
        print(f"  Viability: CRASH (config validation error) — rescue may help")
    else:
        print(f"  Viability: DEAD (0 trades) — starting rescue...")
    
    for step_idx, step in enumerate(_RESCUE_STEPS):
        if step_idx >= _MAX_VIABILITY_RESCUES:
            print(f"  Viability: GAVE UP after {_MAX_VIABILITY_RESCUES} rescues")
            break
        
        print(f"\n  --- Rescue step {step_idx + 1}/{len(_RESCUE_STEPS)} ---")
        _apply_rescue_step(step)
        _write_config()
        
        # Guard: if the generated config is invalid, skip this step silently
        if not _validate_config():
            print(f"  [rescue] WARNING: generated config failed Pydantic validation — "
                  f"step {step_idx+1} values may violate constraints. Skipping step.")
            continue
        
        result, folds = evaluate_mes_folds(env)
        steps_applied = step_idx + 1
        
        if not _is_backtest_dead(result):
            print(f"  Viability: RESCUED! ({result.total_trades} trades after {steps_applied} step(s))")
            return result, folds, steps_applied
        
        if _has_config_error(folds):
            print(f"  [rescue] Step {step_idx+1} produced config error in backtest output")
        print(f"  Still dead ({result.total_trades} trades) — trying next step...")
    
    print(f"  Viability: FAILED — all {len(_RESCUE_STEPS)} rescue steps exhausted, still 0 trades")
    return result, folds, steps_applied


def main() -> int:
    t0 = time.time()
    env = _load_env()

    # ── Phase 1: Viability rescue ──────────────────────────────────
    # If the baseline config produces 0 trades, auto-loosen gates until
    # the backtest is actually alive (produces real trades and PnL).
    result, folds, rescue_steps = _run_viability_rescue(env)

    # ── Phase 2: Robust scoring (only if viable) ───────────────────
    if _is_backtest_dead(result):
        # Still dead after all rescue steps — nothing to score.
        cascade = CascadeReport(
            diagnostics=RobustDiagnostics(
                robust_score=-9999.0, candidate_status="dead",
                gates_passed=False, gates_failed=("backtest_dead_zero_trades",),
                median_fold_pnl=0.0, worst_fold_pnl=0.0, fold_pnl_stddev=0.0,
                min_fold_trades=0, zero_trade_folds=_NUM_FOLDS,
                best_day_pnl=0.0, best_day_share=0.0, remove_best_day_pnl=0.0,
                monte_carlo_breach_probability=0.0, topstep_pass_proxy=0.0,
            ),
            slippage=None, neighborhood=(), promotion_ready=False,
        )
        status_line = "backtest dead — 0 trades after all rescue steps"
    else:
        cascade = run_cascade_validation(env, result, folds)
        if cascade.diagnostics.gates_passed:
            status_line = f"stage1_pass ({result.total_trades} trades)"
        else:
            status_line = f"reject (gates: {','.join(cascade.diagnostics.gates_failed)})"

    elapsed = time.time() - t0
    _write_score(result, cascade, rescue_steps, folds=folds, total_seconds=elapsed)

    # ── Output ─────────────────────────────────────────────────────
    print("---")
    print("validation:       mes_3_folds")
    print("objective:        robust_score")
    print(f"backtest_status:  {status_line}")
    print(f"rescue_steps:     {rescue_steps}")
    print(f"robust_score:     {cascade.diagnostics.robust_score:.2f}")
    print(f"candidate_status: {cascade.diagnostics.candidate_status}")
    print(f"gates_passed:     {'true' if cascade.diagnostics.gates_passed else 'false'}")
    print("gates_failed:     " + (",".join(cascade.diagnostics.gates_failed) if cascade.diagnostics.gates_failed else "none"))
    print(f"net_pnl:          {result.net_pnl:.2f}")
    print(f"total_trades:     {result.total_trades}")
    print(f"median_fold_pnl:  {cascade.diagnostics.median_fold_pnl:.2f}")
    print(f"worst_fold_pnl:   {cascade.diagnostics.worst_fold_pnl:.2f}")
    print(f"min_fold_trades:  {cascade.diagnostics.min_fold_trades}")
    print(f"best_day_pnl:     {cascade.diagnostics.best_day_pnl:.2f}")
    print(f"best_day_share:   {cascade.diagnostics.best_day_share * 100:.2f}%")
    print(f"remove_best_day:  {cascade.diagnostics.remove_best_day_pnl:.2f}")
    print(f"topstep_pass_px:  {cascade.diagnostics.topstep_pass_proxy * 100:.2f}%")
    for fold in folds:
        row = fold.result
        print(f"{fold.name}_window:   {fold.start} -> {fold.end}")
        print(f"{fold.name}_pnl:      {row.net_pnl:.2f}")
        print(f"{fold.name}_trades:   {row.total_trades}")
        print(f"{fold.name}_mll:      {'true' if row.mll_breached else 'false'}")
    for setup in ["setup_1", "setup_2", "setup_3", "setup_4"]:
        trades, pnl = result.setup_perf[setup]
        print(f"{setup}_pnl:      {pnl:.2f}")
        print(f"{setup}_trades:   {trades}")
    if cascade.slippage is None:
        print("slippage_stress:  skipped")
    else:
        print(f"slippage_stress:  {'pass' if cascade.slippage.gates_passed else 'fail'}")
        print(f"slippage_pnl:     {cascade.slippage.net_pnl:.2f}")
        print(f"slippage_score:   {cascade.slippage.robust_score:.2f}")
    if cascade.neighborhood:
        for row in cascade.neighborhood:
            print(f"neighbor_{row.value:.2f}_score: {row.robust_score:.2f}")
            print(f"neighbor_{row.value:.2f}_pnl:   {row.net_pnl:.2f}")
            print(f"neighbor_{row.value:.2f}_pass:  {'true' if row.gates_passed else 'false'}")
    else:
        print("neighborhood:     skipped")
    print(f"promotion_ready:  {'true' if cascade.promotion_ready else 'false'}")
    print(f"mll_breached:     {'true' if result.mll_breached else 'false'}")
    print(f"total_seconds:    {elapsed:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
