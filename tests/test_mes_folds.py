from datetime import date

import train


def test_build_mes_fold_windows_returns_three_ten_trading_day_ranges():
    folds = train._build_mes_fold_windows(date(2026, 4, 24))

    assert folds == [
        ("fold_1", "2026-03-16T00:00:00Z", "2026-03-27T23:59:59Z"),
        ("fold_2", "2026-03-30T00:00:00Z", "2026-04-10T23:59:59Z"),
        ("fold_3", "2026-04-13T00:00:00Z", "2026-04-24T23:59:59Z"),
    ]


def test_build_mes_fold_windows_uses_weekdays_only():
    folds = train._build_mes_fold_windows(date(2026, 4, 27))

    assert folds[0] == ("fold_1", "2026-03-17T00:00:00Z", "2026-03-30T23:59:59Z")
    assert folds[1] == ("fold_2", "2026-03-31T00:00:00Z", "2026-04-13T23:59:59Z")
    assert folds[2] == ("fold_3", "2026-04-14T00:00:00Z", "2026-04-27T23:59:59Z")
