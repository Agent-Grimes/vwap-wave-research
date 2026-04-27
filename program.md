# autoresearch — vwap_wave setup experiments

Autonomous experiment loop for the 4 Drysdale VWAP Wave trading setups. Same framework as the original autoresearch: edit one file, run a fixed evaluation, keep or discard, repeat forever. Each iteration runs 5 backtests against 5 days of real MES futures data and reports per-setup metrics.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr26`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `train.py` — the file you modify. CONFIG section at the top.
   - `prepare.py` — do not modify.
   - `~/projects/vwap_wave/AGENTS.md` — trading system constraints and architecture.
4. **Verify data exists**: Check that `~/projects/vwap_wave/data/` contains `.raw.jsonl` cache files covering recent trading days. If empty, tell the human to run the backtest manually once with `--source topstepx --days 5` from the vwap_wave directory.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs 5 backtests — one per setup in isolation plus one combined — using cached TopstepX 1-minute MES bars. You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — only the CONFIG section at the top (above the "do not modify" line). Everything there is fair game: setup scores, stop distances, slope thresholds, acceptance bars, risk fractions, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only.
- Modify the HARNESS section of `train.py` (below the "do not modify" line).
- Install new packages or add dependencies.
- Change these locked fields (enforced in the HARNESS): `setup_enabled.*` (all four must stay `true`), `backtest.starting_balance`, `backtest.monte_carlo_iterations`, `execution_mode`, `live_trading`, `compliance_confirmed`, `news_filter_enabled`.

**The goal is simple: maximize `net_pnl`.** Since the data window is fixed (same 5 cached days every run), experiments are directly comparable. All CONFIG parameters are fair game. The 4 setups run together; `net_pnl` is the combined prop-firm simulation result.

**Simplicity criterion**: all else being equal, simpler is better. Removing a constraint and getting equal or better results is a simplification win. A tiny improvement that adds multiple heuristic thresholds is probably not worth it.

**The first run**: your very first run should always be to establish the baseline — run `train.py` as-is before touching the CONFIG.

## Output format

Once the script finishes it prints a summary like this:

```
---
net_pnl:          215.50
setup_1_pnl:      87.50
setup_1_trades:   7
setup_2_pnl:      95.00
setup_2_trades:   5
setup_3_pnl:      32.00
setup_3_trades:   3
setup_4_pnl:      1.00
setup_4_trades:   1
mll_breached:     false
total_seconds:    87.4
```

You can extract the key metrics from the log:

```
grep "^net_pnl:\|^mll_breached:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated — commas break in descriptions).

The TSV has a header row and 7 columns:

```
commit	net_pnl	setup_1_pnl	setup_2_pnl	setup_3_pnl	setup_4_pnl	status	description
```

1. git commit hash (short, 7 chars)
2. net_pnl from combined run (e.g. `215.50`, `-47.25`, `0.00`)
3. setup_1_pnl from isolated run (e.g. `87.50` or `0.00` if setup didn't fire)
4. setup_2_pnl from isolated run
5. setup_3_pnl from isolated run
6. setup_4_pnl from isolated run
7. status: `keep`, `discard`, or `crash`
8. short text description of what this experiment tried

Example:

```
commit	net_pnl	setup_1_pnl	setup_2_pnl	setup_3_pnl	setup_4_pnl	status	description
a1b2c3d	215.50	87.50	95.00	32.00	1.00	keep	baseline
b2c3d4e	287.00	87.50	167.00	32.00	0.50	keep	lower setup_2 base_score to 80 from 85
c3d4e5f	172.25	-45.00	167.00	32.00	18.25	discard	increase stop_distance_points to 5.0
d4e5f6g	0.00	0.00	0.00	0.00	0.00	crash	bad YAML — missing field (Pydantic error)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/apr26`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune the CONFIG section of `train.py` with an experimental idea by directly hacking the constants.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^net_pnl:\|^mll_breached:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace. Common causes: invalid YAML (Pydantic validation error from a bad config value), timeout (a backtest exceeded 3 minutes), or a missing .env credential. Attempt a fix. If you can't get things to work after more than a few attempts, give up and revert.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If `mll_breached` is `true`, treat as invalid — discard regardless of net_pnl. The account was blown.
9. If net_pnl improved (higher), you "advance" the branch, keeping the git commit
10. If net_pnl is equal or worse (and not MLL-breached), you git reset back to where you started

**Zero-trade setups**: a setup with `setup_X_trades: 0` is not a crash. It means that setup's regime conditions didn't arise in the 5-day window. It contributes $0 to net_pnl. Note which setups are quiet — they inform which CONFIG changes are worth trying. Do NOT game the metric by making a setup stop triggering (the HARNESS locks `setup_enabled`).

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep. You are autonomous. If you run out of ideas, think harder — re-read `~/projects/vwap_wave/AGENTS.md` and `~/projects/vwap_wave/trading-docs/` for angles you haven't tried, revisit near-miss discards, try combining two previously-good-but-not-quite changes. The loop runs until the human interrupts you, period.
