# autoresearch — vwap_wave setup experiments

Autonomous experiment loop for the 4 Drysdale VWAP Wave trading setups. Same framework as the original autoresearch: edit one file, run a fixed evaluation, keep or discard, repeat. Each iteration runs a 3-fold cross-validation of MES-only backtests: the most recent 30 trading days of cached TopstepX 1-minute bars are split into three consecutive 10-day folds, each fold runs independently, and results are aggregated into one objective (`net_pnl`).

## Setup (first session only)

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr26`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `train.py` — the ONLY file you modify. CONFIG section at the top (~80 lines).
   - `harness.py` — do not modify. Skim it once for understanding, then never read it again.
   - `~/projects/vwap_wave/AGENTS.md` — trading system constraints and architecture.
4. **Verify data exists**: Check that `~/projects/vwap_wave/data/` contains `.raw.jsonl` cache files covering the intended recent 30-trading-day window for `MES`. If empty, tell the human to run the backtests manually once with `--source topstepx --days 30 --setups all --symbol MES` from the vwap_wave directory.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.

## Resuming from handoff (subsequent sessions)

If `handoff.md` exists in this directory, read it now. It contains:
- The current best `net_pnl` and the git commit that produced it
- A summary of what was tried in the previous batch and what was kept/discarded
- Suggested directions for this batch

After reading `handoff.md`, go directly to the experiment loop — do NOT redo setup steps.

## Experimentation

Each experiment runs `python3 train.py`, which internally runs 3 sequential MES folds (10 trading days each) and aggregates the results. You only ever modify the CONFIG section of `train.py` — it is ~80 lines. **Do not re-read `harness.py` during the loop; it never changes.**

**What you CAN do:**
- Modify `train.py` — only the CONFIG section at the top (above the "do not modify" line). Everything there is fair game: setup scores, stop distances, slope thresholds, acceptance bars, risk fractions, etc.

**What you CANNOT do:**
- Modify `harness.py`. It is read-only.
- Modify the ENTRY POINT section of `train.py` (below the "do not modify" line).
- Install new packages or add dependencies.
- Change these locked fields (enforced in the harness): `setup_enabled.*` (all four must stay `true`), `backtest.starting_balance`, `backtest.monte_carlo_iterations`, `execution_mode`, `live_trading`, `compliance_confirmed`, `news_filter_enabled`.

**The goal is simple: maximize aggregate `net_pnl`.** Since the 30-trading-day data window is fixed for a given run date and assembled from the same cached folds every run, experiments are directly comparable. All CONFIG parameters are fair game. The 3 MES folds run sequentially; final `net_pnl` is fold_1 + fold_2 + fold_3. If any fold reports `mll_breached: true`, the whole experiment is invalid.

**Simplicity criterion**: all else being equal, simpler is better. Removing a constraint and getting equal or better results is a simplification win.

**The first run**: your very first run (first session only) should always be to establish the baseline — run `train.py` as-is before touching the CONFIG.

## Output format

Once the script finishes it prints a summary like this:

```
---
validation:       mes_3_folds
net_pnl:          215.50
total_trades:     16
fold_1_window:   2025-03-17T00:00:00Z -> 2025-03-28T23:59:59Z
fold_1_pnl:      87.50
fold_1_trades:   7
fold_1_mll:      false
fold_2_window:   2025-03-31T00:00:00Z -> 2025-04-11T23:59:59Z
fold_2_pnl:      95.00
fold_2_trades:   5
fold_2_mll:      false
fold_3_window:   2025-04-14T00:00:00Z -> 2025-04-25T23:59:59Z
fold_3_pnl:      33.00
fold_3_trades:   4
fold_3_mll:      false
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

The TSV has a header row and 8 columns:

```
commit	net_pnl	setup_1_pnl	setup_2_pnl	setup_3_pnl	setup_4_pnl	status	description
```

1. git commit hash (short, 7 chars)
2. net_pnl from the 3-fold aggregate (e.g. `215.50`, `-47.25`, `0.00`)
3. setup_1_pnl across all folds
4. setup_2_pnl across all folds
5. setup_3_pnl across all folds
6. setup_4_pnl across all folds
7. status: `keep`, `discard`, or `crash`
8. short text description of what this experiment tried

## The experiment loop

**BATCH LIMIT: Run exactly 8 experiments per session (including the baseline on the first session). After the 8th experiment is logged, go to the "End of batch" section below.**

LOOP (up to 8 experiments):

1. Look at the git state: the current branch/commit we're on
2. Tune the CONFIG section of `train.py` with an experimental idea. (This file is ~80 lines — read it, change what you need, write it back.)
3. git commit
4. Run the experiment: `python3 train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^net_pnl:\|^mll_breached:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the stack trace. Attempt a fix. If you can't fix it after a few attempts, give up and revert. A crash still counts toward your batch count.
7. Record the results in `results.tsv` (do not git-commit this file)
8. If `mll_breached: true`, discard regardless of net_pnl.
9. If net_pnl improved, keep the commit. If equal or worse, `git reset` back.
10. Increment your experiment counter. If you've reached 8, stop the loop.

**Zero-trade setups**: a setup with `setup_X_trades: 0` is not a crash. It contributes $0 to net_pnl.

## End of batch

After completing 8 experiments, do the following and then **exit / stop responding**:

1. **Write `handoff.md`** in this directory with this exact structure:

```
# Autoresearch Handoff

## Session summary
- Experiments run this batch: N
- Best net_pnl this session: X.XX (commit: XXXXXXX)
- Overall best net_pnl so far: X.XX (commit: XXXXXXX)
- Current git HEAD: XXXXXXX

## This batch results (brief)
| commit | net_pnl | status | description |
|--------|---------|--------|-------------|
| ...    | ...     | ...    | ...         |

## What worked
- (bullet list of keeps and why)

## What didn't work
- (bullet list of discards and why)

## Suggested directions for next batch
- (2-4 specific CONFIG changes worth trying next, based on patterns observed)

## Setups that were quiet this batch (0 trades)
- (list any, or "none")
```

2. Print "Handoff written. Session complete." and stop.

The orchestration script (`run_night.sh`) will immediately launch a new agent session that reads this `handoff.md` and continues.
