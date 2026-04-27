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
SETUP_1_BASE_SCORE: int = 80    # Discovery Continuation
SETUP_2_BASE_SCORE: int = 85    # Fade Value Area Extremes
SETUP_3_BASE_SCORE: int = 80    # Return to Value
SETUP_4_BASE_SCORE: int = 80    # VWAP Bounce

# Shared setup parameters
STOP_DISTANCE_POINTS: float = 4.5
FIRST_TOUCH_ONLY: bool = True
RR_BONUS_FLOOR: float = 2.0
RR_BONUS_POINTS_PER_RR: int = 5
RR_BONUS_MAX: int = 10

# Setup 2: Fade Value Area Extremes
SETUP_2_MAX_VWAP_SLOPE: float = 0.3       # rejects trade if VWAP slope exceeds this
SETUP_2_ATR_PROXIMITY_FALLBACK: float = 2.0
SETUP_2_ALLOW_FAILED_REGIMES: bool = True
SETUP_2_TARGET_OPPOSITE_VALUE_AREA: bool = False

# Setup 3: Return to Value
SETUP_3_REQUIRE_RETEST: bool = True

# Setup 4: VWAP Bounce (most restrictive)
SETUP_4_MIN_DISCOVERY_BARS: int = 3       # bars of confirmed discovery required
SETUP_4_MIN_SLOPE: float = 0.3            # minimum VWAP slope magnitude
SETUP_4_MIN_WICK_RATIO: float = 0.40      # stall wick ratio at VWAP
SETUP_4_VWAP_PROXIMITY_FALLBACK: float = 2.0

# Regime acceptance
ACCEPTANCE_TIME_BARS_1M: int = 3
ACCEPTANCE_DISTANCE_ATR_MULT: float = 0.30
REGIME_PERSISTENCE_BARS: int = 2

# Risk
MIN_RR: float = 2.0
CUSHION_RISK_FRACTION: float = 0.50
PER_TRADE_RISK_USD: int = 100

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

_VWAP_ROOT = Path.home() / "projects" / "vwap_wave"
_VWAP_PYTHON = _VWAP_ROOT / ".venv" / "bin" / "python"
_BACKTEST = _VWAP_ROOT / "spikes" / "backtest_runner.py"
_CONFIG = _VWAP_ROOT / "config" / "default.yaml"
_SYMBOLS = ["MES"]
_FOLD_SIZE_TRADING_DAYS = 10
_NUM_FOLDS = 3

# Forbidden fields — the agent must never change these; they are locked here.
_STARTING_BALANCE = "50000"
_MONTE_CARLO_ITERATIONS = 500


def _b(v: bool) -> str:
    return "true" if v else "false"


def _write_config() -> None:
    """Regenerate vwap_wave/config/default.yaml from the current CONFIG constants.

    This file is overwritten on every run so the config always matches train.py.
    Restore original with: git -C ~/projects/vwap_wave checkout -- config/default.yaml
    """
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

max_open_positions_total: 1
max_trades_per_day: 99
per_trade_risk_usd: "{PER_TRADE_RISK_USD}"
personal_daily_loss_lock_usd: "250"
daily_profit_throttle_usd: "500"
safety_buffer_usd: "300"
cushion_risk_fraction: "{CUSHION_RISK_FRACTION}"
min_rr: "{MIN_RR}"
funded_min_rr: "2.5"
max_risk_fraction_of_daily_loss: "0.35"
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
  setup_1: true
  setup_2: true
  setup_3: true
  setup_4: true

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
    setup_1: true
    setup_2: true
    setup_3: true
    setup_4: true
  evaluation_priority: [setup_2, setup_3, setup_1, setup_4]
  stop_distance_points: "{STOP_DISTANCE_POINTS}"
  min_rr: "{MIN_RR}"
  base_scores:
    setup_1: {SETUP_1_BASE_SCORE}
    setup_2: {SETUP_2_BASE_SCORE}
    setup_3: {SETUP_3_BASE_SCORE}
    setup_4: {SETUP_4_BASE_SCORE}
  rr_bonus_floor: "{RR_BONUS_FLOOR}"
  rr_bonus_points_per_rr: "{RR_BONUS_POINTS_PER_RR}"
  rr_bonus_max: {RR_BONUS_MAX}
  first_touch_only: {_b(FIRST_TOUCH_ONLY)}
  setup_2_max_vwap_slope: "{SETUP_2_MAX_VWAP_SLOPE}"
  setup_2_atr_proximity_fallback: "{SETUP_2_ATR_PROXIMITY_FALLBACK}"
  setup_2_allow_failed_regimes: {_b(SETUP_2_ALLOW_FAILED_REGIMES)}
  setup_2_target_opposite_value_area: {_b(SETUP_2_TARGET_OPPOSITE_VALUE_AREA)}
  setup_3_require_retest: {_b(SETUP_3_REQUIRE_RETEST)}
  setup_4_min_discovery_bars: {SETUP_4_MIN_DISCOVERY_BARS}
  setup_4_min_slope: "{SETUP_4_MIN_SLOPE}"
  setup_4_min_wick_ratio: "{SETUP_4_MIN_WICK_RATIO}"
  setup_4_vwap_proximity_fallback: "{SETUP_4_VWAP_PROXIMITY_FALLBACK}"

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
  enforce_flatten_time: false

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


def _run(env: dict[str, str], symbol: str, start: str | None = None, end: str | None = None) -> str:
    cmd = [
        str(_VWAP_PYTHON),
        str(_BACKTEST),
        "--source",
        "topstepx",
        "--symbol",
        symbol,
        "--setups",
        "all",
        "--max-signal-details",
        "0",
    ]
    if start and end:
        cmd += ["--start", start, "--end", end]
    else:
        cmd += ["--days", "30"]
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
    for line in output.splitlines():
        if "  Net PnL:" in line:
            m = re.search(r"\$(-?[\d.]+)", line)
            if m:
                pnl = float(m.group(1))
        elif "  Simulated trades:" in line:
            m = re.search(r"(\d+)", line)
            if m:
                total_trades = int(m.group(1))
    return pnl, "MLL breached:        True" in output, total_trades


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


def evaluate_mes_folds(env: dict[str, str]) -> tuple[EvaluationResult, list[FoldResult]]:
    setups = ["setup_1", "setup_2", "setup_3", "setup_4"]
    fold_results: list[FoldResult] = []
    for name, start, end in _build_mes_fold_windows(_latest_available_mes_date()):
        output = _run(env, "MES", start, end)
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


def _write_score(result: EvaluationResult) -> None:
    Path("score.json").write_text(
        json.dumps(
            {
                "net_pnl": result.net_pnl,
                "mll_breached": result.mll_breached,
                "total_trades": result.total_trades,
                "symbols": {row.symbol: row.net_pnl for row in result.symbols},
            },
            indent=2,
        )
        + "\n"
    )


def main() -> int:
    t0 = time.time()
    _write_config()
    env = _load_env()
    result, folds = evaluate_mes_folds(env)
    _write_score(result)

    print("---")
    print("validation:       mes_3_folds")
    print(f"net_pnl:          {result.net_pnl:.2f}")
    print(f"total_trades:     {result.total_trades}")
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
    print(f"mll_breached:     {'true' if result.mll_breached else 'false'}")
    print(f"total_seconds:    {time.time() - t0:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
