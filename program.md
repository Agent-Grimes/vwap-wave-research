# autoresearch — vwap_wave setup experiments

Autonomous experiment loop for the 4 Drysdale VWAP Wave trading setups. Same framework as the original autoresearch: edit one file, run a fixed evaluation, keep or discard, repeat forever. Each iteration runs the full strategy with all four setups enabled over the last 30 trading days of real ProjectX/TopstepX micro futures data across `MES`, `MNQ`, and `MGC`. Internally, the harness runs one symbol at a time, chunks each symbol into ProjectX-safe 5-trading-day pulls when needed, then aggregates the three symbol results into one objective.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr26`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `train.py` — the file you modify. CONFIG section at the top.
   - `prepare.py` — do not modify.
   - `~/projects/vwap_wave/AGENTS.md` — trading system constraints and architecture.
4. **Verify data exists**: Check that `~/projects/vwap_wave/data/` contains `.raw.jsonl` cache files covering the intended recent 30-trading-day window for `MES`, `MNQ`, and `MGC`. If empty, tell the human to run the backtests manually once with `--source topstepx --days 30 --setups all --symbol MES`, then `MNQ`, then `MGC` from the vwap_wave directory.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs three sequential backtests — one each for `MES`, `MNQ`, and `MGC` — and every backtest is the full combined strategy with all four setups enabled. Each symbol uses cached/fetched TopstepX 1-minute bars for the latest 30 trading days available from ProjectX. The VWAP Wave runner chunks requests into 5-trading-day windows to avoid the ProjectX 20,000-bar cap, then concatenates, de-dupes, and sorts bars before one Nautilus replay per symbol. You launch the whole three-symbol evaluation simply as: `python3 train.py`.

**What you CAN do:**
- Modify `train.py` — only the CONFIG section at the top (above the "do not modify" line). Everything there is fair game: setup scores, stop distances, slope thresholds, acceptance bars, risk fractions, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only.
- Modify the HARNESS section of `train.py` (below the "do not modify" line).
- Install new packages or add dependencies.
- Change these locked fields (enforced in the HARNESS): `setup_enabled.*` (all four must stay `true`), `backtest.starting_balance`, `backtest.monte_carlo_iterations`, `execution_mode`, `live_trading`, `compliance_confirmed`, `news_filter_enabled`.

**The goal is simple: maximize aggregate `net_pnl`.** Since the 30-trading-day data window is fixed for a given run date and assembled from the same chunked ProjectX caches every run, experiments are directly comparable. All CONFIG parameters are fair game. The 4 setups run together on each symbol; final `net_pnl` is `MES + MNQ + MGC` from the three prop-firm simulation results. If any symbol reports `mll_breached: true`, the whole experiment is invalid.

**Simplicity criterion**: all else being equal, simpler is better. Removing a constraint and getting equal or better results is a simplification win. A tiny improvement that adds multiple heuristic thresholds is probably not worth it.

**The first run**: your very first run should always be to establish the baseline — run `train.py` as-is before touching the CONFIG.

## Output format

Once the script finishes it prints a summary like this:

```
---
net_pnl:          215.50
total_trades:     16
mes_pnl:          87.50
mes_trades:       7
mes_mll:          false
mnq_pnl:          95.00
mnq_trades:       5
mnq_mll:          false
mgc_pnl:          33.00
mgc_trades:       4
mgc_mll:          false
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
2. net_pnl from the aggregate three-symbol run (MES + MNQ + MGC; e.g. `215.50`, `-47.25`, `0.00`)
3. setup_1_pnl from the aggregate setup performance bucket across all three symbols (e.g. `87.50` or `0.00` if setup didn't trade)
4. setup_2_pnl from the aggregate setup performance bucket across all three symbols
5. setup_3_pnl from the aggregate setup performance bucket across all three symbols
6. setup_4_pnl from the aggregate setup performance bucket across all three symbols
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
4. Run the experiment: `python3 train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^net_pnl:\|^mll_breached:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace. Common causes: invalid YAML (Pydantic validation error from a bad config value), timeout (a backtest exceeded 3 minutes), or a missing .env credential. Attempt a fix. If you can't get things to work after more than a few attempts, give up and revert.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If `mll_breached` is `true`, treat as invalid — discard regardless of net_pnl. The account was blown.
9. If net_pnl improved (higher), you "advance" the branch, keeping the git commit
10. If net_pnl is equal or worse (and not MLL-breached), you git reset back to where you started

**Zero-trade setups**: a setup with `setup_X_trades: 0` is not a crash. It means that setup's regime conditions didn't arise in the 30-trading-day three-symbol window. It contributes $0 to net_pnl. Note which setups are quiet — they inform which CONFIG changes are worth trying. Do NOT game the metric by making a setup stop triggering (the HARNESS locks `setup_enabled`).

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep. You are autonomous. If you run out of ideas, think harder — re-read `~/projects/vwap_wave/AGENTS.md` and `~/projects/vwap_wave/trading-docs/` for angles you haven't tried, revisit near-miss discards, try combining two previously-good-but-not-quite changes. The loop runs until the human interrupts you, period.
