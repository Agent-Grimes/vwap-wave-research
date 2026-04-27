"""
vwap_wave setup experiment script.

Replaces the LLM training loop with vwap_wave NautilusTrader backtests.
The agent modifies the CONFIG section to tune the 4 Drysdale trading setups.

Usage: uv run train.py
"""

from __future__ import annotations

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
STOP_DISTANCE_POINTS: float = 4.0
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

import os
import re
import subprocess
import time
from pathlib import Path

_VWAP_ROOT = Path.home() / "projects" / "vwap_wave"
_VWAP_PYTHON = _VWAP_ROOT / ".venv" / "bin" / "python"
_BACKTEST = _VWAP_ROOT / "spikes" / "backtest_runner.py"
_CONFIG = _VWAP_ROOT / "config" / "default.yaml"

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

enabled_instruments: ["MES", "NMQ", "MGC"]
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
  nautilus_instrument_id: ESM6.SIM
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


def _run(setup_arg: str | None, env: dict[str, str]) -> str:
    cmd = [str(_VWAP_PYTHON), str(_BACKTEST), "--source", "topstepx", "--days", "5"]
    if setup_arg:
        cmd += ["--setups", setup_arg]
    r = subprocess.run(
        cmd, capture_output=True, text=True, env=env,
        cwd=str(_VWAP_ROOT), timeout=180,
    )
    return r.stdout + r.stderr


def _parse_setup(output: str, setup_id: str) -> tuple[int, float]:
    for line in output.splitlines():
        if f"    {setup_id}: trades=" in line:
            t = re.search(r"trades=(\d+)", line)
            p = re.search(r"net=\$(-?[\d.]+)", line)
            return (int(t.group(1)) if t else 0), (float(p.group(1)) if p else 0.0)
    return 0, 0.0


def _parse_combined(output: str) -> tuple[float, bool]:
    pnl = 0.0
    for line in output.splitlines():
        if "  Net PnL:" in line:
            m = re.search(r"\$(-?[\d.]+)", line)
            if m:
                pnl = float(m.group(1))
    return pnl, "MLL breached:        True" in output


t0 = time.time()
_write_config()
_env = _load_env()

_setups = ["setup_1", "setup_2", "setup_3", "setup_4"]
_isolated: dict[str, tuple[int, float]] = {}
for _s in _setups:
    _isolated[_s] = _parse_setup(_run(_s, _env), _s)

_combined_out = _run(None, _env)
_net_pnl, _mll = _parse_combined(_combined_out)

print("---")
print(f"net_pnl:          {_net_pnl:.2f}")
for _s in _setups:
    _trades, _pnl = _isolated[_s]
    print(f"{_s}_pnl:      {_pnl:.2f}")
    print(f"{_s}_trades:   {_trades}")
print(f"mll_breached:     {'true' if _mll else 'false'}")
print(f"total_seconds:    {time.time() - t0:.1f}")
