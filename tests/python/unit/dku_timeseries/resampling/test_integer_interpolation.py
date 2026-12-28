import pandas as pd
import pytest

from dku_timeseries import Resampler, ResamplerParams


@pytest.mark.parametrize("dtype", ["int32", "int64", "Int32", "Int64"])
@pytest.mark.parametrize("grouped", [False, True])
def test_fractional_integer_interpolation(dtype, grouped):
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3),
                          "sales": pd.Series([11, 13, 14], dtype=dtype)})
    if grouped:
        frame["id"] = pd.Series([2 ** 53 + 1] * 3, dtype="Int64")
    original = frame.copy(deep=True)
    params = ResamplerParams(time_unit="hours", time_step=12)

    result = Resampler(params).transform(frame, "date", groupby_columns=["id"] if grouped else [])

    assert list(result["sales"]) == [11., 12., 13., 13.5, 14.]
    if grouped:
        assert list(result["id"]) == [2 ** 53 + 1] * 5
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("dtype", ["Int32", "Int64"])
def test_interpolate_existing_nullable_integer_gap(dtype):
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3),
                          "sales": pd.Series([11, None, 14], dtype=dtype)})
    original = frame.copy(deep=True)

    result = Resampler(ResamplerParams(time_unit="days")).transform(frame, "date")

    assert list(result["sales"]) == [11., 12.5, 14.]
    pd.testing.assert_frame_equal(frame, original)


def test_fractional_extrapolation_of_nullable_integers():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=2),
                          "sales": pd.Series([11, 14], dtype="Int32")})
    params = ResamplerParams(time_unit="hours", time_step=12, extrapolation_method="interpolation",
                             custom_start_date=pd.Timestamp("2024-01-01"),
                             custom_end_date=pd.Timestamp("2024-01-04"))

    result = Resampler(params).transform(frame, "date")

    assert list(result["sales"]) == [8., 9.5, 11., 12.5, 14., 15.5, 17.]


def test_no_interpolation_preserves_large_nullable_integers():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3),
                          "sales": pd.Series([2 ** 53 + 1, 0, 2 ** 53 + 3], dtype="Int64")})
    frame.loc[1, "sales"] = None
    params = ResamplerParams(time_unit="days", interpolation_method="none")

    result = Resampler(params).transform(frame, "date")

    assert result["sales"].iloc[0] == 2 ** 53 + 1
    assert pd.isna(result["sales"].iloc[1])
    assert result["sales"].iloc[2] == 2 ** 53 + 3
    assert str(result["sales"].dtype) == "Int64"
