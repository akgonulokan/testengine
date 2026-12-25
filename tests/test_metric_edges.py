from __future__ import annotations

import pandas as pd
import pytest

from src.engine.stats import daily_equity, sharpe_daily


def test_daily_equity_rejects_non_datetime_index():
    with pytest.raises(TypeError, match="DatetimeIndex"):
        daily_equity(pd.Series([1000.0, 1010.0]))


def test_sharpe_daily_requires_datetime_index():
    with pytest.raises(TypeError, match="DatetimeIndex"):
        sharpe_daily(pd.Series([1000.0, 1010.0, 1020.0]))
