from __future__ import annotations

import train


def _symbol(net: float, trades: int, *, daily: dict[str, float] | None = None, mll: bool = False) -> train.SymbolResult:
    daily = daily or {"2026-04-01": net}
    output = "\n".join(
        [
            "======================================================================",
            "PROP-FIRM SIMULATION",
            "======================================================================",
            f"  Net PnL:             ${net:.2f}",
            f"  Simulated trades:    {trades}",
            f"  MLL breached:        {mll}",
            "  Lockout events:      0",
            "  Monte Carlo breach:  0.00%",
            "",
            "  Daily PnL:",
            *[f"    {day}: ${pnl:.2f}" for day, pnl in daily.items()],
            "",
            "  Consistency:",
            f"    Best day PnL:       ${max(daily.values()):.2f}",
            "    Best day share:     0.00%",
            "    Profitable days:    1",
            "    Losing days:        0",
        ]
    )
    return train.SymbolResult(
        symbol="MES",
        output=output,
        net_pnl=net,
        mll_breached=mll,
        total_trades=trades,
        setup_perf={f"setup_{i}": (0, 0.0) for i in range(1, 5)},
    )


def _fold(name: str, net: float, trades: int, *, daily: dict[str, float] | None = None, mll: bool = False) -> train.FoldResult:
    return train.FoldResult(
        name=name,
        start="2026-04-01T00:00:00Z",
        end="2026-04-10T23:59:59Z",
        result=_symbol(net, trades, daily=daily, mll=mll),
    )


def _aggregate(folds: list[train.FoldResult]) -> train.EvaluationResult:
    return train.EvaluationResult(
        net_pnl=sum(f.result.net_pnl for f in folds),
        mll_breached=any(f.result.mll_breached for f in folds),
        total_trades=sum(f.result.total_trades for f in folds),
        setup_perf={f"setup_{i}": (0, 0.0) for i in range(1, 5)},
        symbols=[f.result for f in folds],
    )


def test_robust_score_rejects_sparse_high_pnl_zero_trade_fold():
    folds = [
        _fold("fold_1", 107.91, 1, daily={"2026-03-18": 107.91}),
        _fold("fold_2", 0.00, 0, daily={"2026-04-02": 0.00}),
        _fold("fold_3", 209.46, 3, daily={"2026-04-14": 209.46}),
    ]

    diagnostics = train.calculate_robust_diagnostics(_aggregate(folds), folds)

    assert diagnostics.gates_passed is False
    assert "zero_trade_fold" in diagnostics.gates_failed
    assert "total_trades_below_15" in diagnostics.gates_failed
    assert diagnostics.zero_trade_folds == 1
    assert diagnostics.min_fold_trades == 0
    assert diagnostics.candidate_status == "reject"


def test_robust_score_accepts_balanced_three_fold_candidate():
    folds = [
        _fold("fold_1", 120.00, 7, daily={"2026-03-18": 60.00, "2026-03-19": 60.00}),
        _fold("fold_2", 80.00, 6, daily={"2026-04-02": 40.00, "2026-04-03": 40.00}),
        _fold("fold_3", 100.00, 6, daily={"2026-04-14": 50.00, "2026-04-15": 50.00}),
    ]

    diagnostics = train.calculate_robust_diagnostics(_aggregate(folds), folds)

    assert diagnostics.gates_passed is True
    assert diagnostics.gates_failed == ()
    assert diagnostics.candidate_status == "stage1_pass"
    assert diagnostics.median_fold_pnl == 100.0
    assert diagnostics.worst_fold_pnl == 80.0
    assert diagnostics.remove_best_day_pnl == 240.0
    assert diagnostics.robust_score > 0


def test_daily_pnl_parser_reads_backtest_report_block():
    output = """
  Daily PnL:
    2026-04-01: $125.50
    2026-04-02: $-25.25

  Setup performance:
    setup_1: trades=1 win_rate=100.00% net=$125.50
"""

    assert train._parse_daily_pnl(output) == {"2026-04-01": 125.50, "2026-04-02": -25.25}


def test_combined_parser_reads_nautilus_native_trade_count():
    output = """
======================================================================
NAUTILUS NATIVE BACKTEST
======================================================================
  Net PnL:             $123.45
  Nautilus trades:     7
  MLL breached:        False
"""

    assert train._parse_combined(output) == (123.45, False, 7)


def test_combined_parser_reads_comma_separated_money():
    output = """
  Net PnL:             $1,234.50
  Nautilus trades:     12
  MLL breached:        True
"""

    assert train._parse_combined(output) == (1234.50, True, 12)


def test_stress_scenarios_only_run_after_stage1_pass(monkeypatch):
    sparse_folds = [
        _fold("fold_1", 100.0, 1),
        _fold("fold_2", 0.0, 0),
        _fold("fold_3", 200.0, 3),
    ]
    base = _aggregate(sparse_folds)
    calls = []

    def fake_eval(env, **kwargs):
        calls.append(kwargs)
        return base, sparse_folds

    monkeypatch.setattr(train, "evaluate_mes_folds", fake_eval)

    report = train.run_cascade_validation({}, base, sparse_folds)

    assert report.diagnostics.gates_passed is False
    assert report.slippage is None
    assert report.neighborhood == ()
    assert calls == []


def test_cascade_runs_slippage_and_neighborhood_for_stage1_pass(monkeypatch):
    passing_folds = [
        _fold("fold_1", 120.0, 7, daily={"2026-03-18": 60.0, "2026-03-19": 60.0}),
        _fold("fold_2", 100.0, 6, daily={"2026-04-02": 50.0, "2026-04-03": 50.0}),
        _fold("fold_3", 90.0, 6, daily={"2026-04-14": 45.0, "2026-04-15": 45.0}),
    ]
    base = _aggregate(passing_folds)
    calls = []

    def fake_eval(env, **kwargs):
        calls.append(kwargs)
        return base, passing_folds

    monkeypatch.setattr(train, "evaluate_mes_folds", fake_eval)
    monkeypatch.setattr(train, "_write_config", lambda *args, **kwargs: None)

    report = train.run_cascade_validation({}, base, passing_folds)

    assert report.slippage is not None
    assert report.slippage.gates_passed is True
    assert len(report.neighborhood) == 2
    assert [row.value for row in report.neighborhood] == [4.0, 5.0]
    assert report.promotion_ready is True
    assert calls[0] == {"extra_args": train._SLIPPAGE_STRESS_ARGS}
    assert calls[1] == {"config_overrides": {"STOP_DISTANCE_SETUP_1": 4.0}}
    assert calls[2] == {"config_overrides": {"STOP_DISTANCE_SETUP_1": 5.0}}
