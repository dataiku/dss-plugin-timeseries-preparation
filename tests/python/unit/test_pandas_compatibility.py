import numpy as np
import pandas as pd
import pytest

from dku_timeseries.timeseries_helpers import pandas_offset
from dku_timeseries.resampling import Resampler, ResamplerParams
from dku_timeseries.windowing import WindowAggregator, WindowAggregatorParams
from timeseries_preparation.preparation import TimeseriesPreparator


@pytest.mark.parametrize("alias, offset", [
    ("M", pd.offsets.MonthEnd()),
    ("3M", pd.offsets.MonthEnd(3)),
    ("Y", pd.offsets.YearEnd()),
    ("A-JUN", pd.offsets.YearEnd(month=6)),
    ("Q-DEC", pd.offsets.QuarterEnd(startingMonth=12)),
    ("H", pd.offsets.Hour()),
    ("0.5H", pd.offsets.Minute(30)),
    ("T", pd.offsets.Minute()),
    ("S", pd.offsets.Second()),
    ("L", pd.offsets.Milli()),
    ("U", pd.offsets.Micro()),
    ("N", pd.offsets.Nano()),
])
def test_saved_aliases(alias, offset):
    assert pandas_offset(alias) == offset
    assert pandas_offset(offset) == offset


@pytest.mark.parametrize("window_type", ["triang", "blackman", "hamming", "bartlett", "parzen", "gaussian"])
def test_scipy_windows(window_type):
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "value": [2.] * 5})
    params = WindowAggregatorParams(window_width=3, window_unit="days", window_type=window_type,
                                    closed_option="right", aggregation_types=["average"])
    result = WindowAggregator(params).compute(frame, "date")
    np.testing.assert_allclose(result["value_avg"].iloc[2:], 2., rtol=1e-12)


def test_resampling_string_dates_and_leap_day():
    frame = pd.DataFrame({"date": ["2024-02-28", "2024-03-01"], "value": [0., 2.], "label": ["a", "b"]})
    result = Resampler(ResamplerParams(time_unit="days", category_imputation_method="previous")).transform(frame, "date")
    assert list(result["date"]) == [pd.Timestamp(date) for date in ["2024-02-28", "2024-02-29", "2024-03-01"]]
    assert list(result["value"]) == [0., 1., 2.]
    assert list(result["label"]) == ["a", "a", "b"]


def test_sampling_retains_identifiers():
    class Config:
        time_column = "date"
        frequency = "D"
        target_columns = ["value"]
        timeseries_identifiers = ["id"]

    frame = pd.DataFrame({"date": list(pd.date_range("2024-01-01", periods=3)) * 2,
                          "value": [1.] * 6, "id": ["a"] * 3 + ["b"] * 3})
    result = TimeseriesPreparator(Config(), max_timeseries_length=2).prepare_timeseries_dataframe(frame)
    assert list(result["id"]) == ["a", "a", "b", "b"]
    assert list(result["date"]) == list(pd.date_range("2024-01-02", periods=2)) * 2
