import numpy as np
import pandas as pd
import polars as pl
import pytest
from statsforecast.feature_engineering import MSTL, classify_demand, mstl_decomposition
from statsforecast.models import Naive
from statsforecast.utils import generate_series
from utilsforecast.losses import smape


@pytest.fixture
def series():
    series = generate_series(10, freq="D")
    series["unique_id"] = series["unique_id"].astype("int64")
    return series


def test_mstl_decomposition(series):
    with pytest.raises(Exception) as exec:
        mstl_decomposition(series, Naive(), "D", 14)
    assert "must be an MSTL instance" in str(exec.value)


def test_mstl_other_params(series):
    horizon = 14
    model = MSTL(season_length=7)
    series = series.sample(frac=1.0)

    train_df, X_df = mstl_decomposition(series, model, "D", horizon)
    series_pl = generate_series(10, freq="D", engine="polars")
    series_pl = series_pl.with_columns(
        unique_id=pl.col("unique_id").cast(pl.String).cast(pl.Int64)
    )
    train_df_pl, X_df_pl = mstl_decomposition(series_pl, model, "1d", horizon)
    pd.testing.assert_series_equal(
        train_df.groupby("unique_id")["ds"].max() + pd.offsets.Day(),
        X_df.groupby("unique_id")["ds"].min(),
    )
    assert X_df.shape[0] == train_df["unique_id"].nunique() * horizon
    pd.testing.assert_frame_equal(train_df, train_df_pl.to_pandas())
    pd.testing.assert_frame_equal(X_df, X_df_pl.to_pandas())
    with_estimate = train_df_pl.with_columns(
        estimate=pl.col("trend") + pl.col("seasonal")
    )
    assert smape(with_estimate, models=["estimate"])["estimate"].mean() < 0.1
    model = MSTL(season_length=[7, 28])
    train_df, X_df = mstl_decomposition(series, model, "D", horizon)
    assert train_df.columns.intersection(X_df.columns).tolist() == [
        "unique_id",
        "ds",
        "trend",
        "seasonal7",
        "seasonal28",
    ]


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_classify_demand(engine):
    # Leading and trailing zero periods both count towards ADI.
    df = pd.DataFrame(
        {
            "unique_id": np.repeat(list("abcdefg"), 4),
            "ds": list(range(4)) * 7,
            "y": np.ravel(
                [
                    [2, 2, 2, 2],
                    [1, 1, 1, 5],
                    [0, 0, 5, 5],
                    [5, 5, 0, 0],
                    [1, 3, 0, 0],
                    [0, 0, 0, 0],
                    [0, 3, 0, 0],
                ]
            ),
        }
    ).sample(frac=1, random_state=0)
    if engine == "polars":
        df = pl.from_pandas(df)
    result = classify_demand(df)
    assert type(result) is type(df)
    if engine == "polars":
        result = result.to_pandas()
    expected = pd.DataFrame(
        {
            "unique_id": list("abcdefg"),
            "adi": [1, 1, 2, 2, 2, np.nan, 4],
            "cv2": [0, 1, 0, 0, 0.5, np.nan, np.nan],
            "demand_type": [
                "smooth",
                "erratic",
                "intermittent",
                "intermittent",
                "lumpy",
                "unclassified",
                "unclassified",
            ],
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_classify_demand_thresholds():
    # Positive sizes have sample variance 49 and mean 10.
    df = pd.DataFrame({"sku": "A", "week": range(6), "units": [3, 10, 17, 0, 0, 0]})
    cols = dict(id_col="sku", time_col="week", target_col="units")
    result = classify_demand(df, adi_threshold=2, **cols)
    assert result["sku"].tolist() == ["A"]
    assert result["cv2"].item() == 0.49
    assert result["demand_type"].item() == "lumpy"
    result = classify_demand(df, adi_threshold=2.1, cv2_threshold=0.5, **cols)
    assert result["demand_type"].item() == "smooth"


@pytest.mark.parametrize("constructor", [pd.DataFrame, pl.DataFrame])
def test_classify_demand_unequal_histories(constructor):
    df = constructor(
        {"counts": [2, 1, 1, 2, 1], "ds": [1, 1, 2, 2, 3], "y": [2, 2, 2, 2, 0]}
    )
    result = classify_demand(df, id_col="counts")
    assert list(result["counts"]) == [1, 2]
    assert list(result["adi"]) == [1.5, 1.0]
    assert list(result["demand_type"]) == ["intermittent", "smooth"]
    assert classify_demand(df[:0], id_col="counts").shape == (0, 4)


@pytest.mark.parametrize("name", ["unique_id", "ds"])
def test_classify_demand_missing_keys(name):
    df = pd.DataFrame({"unique_id": [1], "ds": [0], "y": [1]})
    df[name] = pd.Series([pd.NA], dtype="Int64")
    with pytest.raises(ValueError, match="missing"):
        classify_demand(df)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_classify_demand_scale(scale):
    df = pd.DataFrame({"unique_id": 1, "ds": [1, 2], "y": [scale, 3 * scale]})
    assert classify_demand(df)["cv2"].item() == pytest.approx(0.5)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_classify_demand_invalid(value):
    df = pd.DataFrame({"unique_id": [1], "ds": [0], "y": [value]})
    with pytest.raises(ValueError, match="finite and nonnegative"):
        classify_demand(df)


@pytest.mark.parametrize("name", ["adi_threshold", "cv2_threshold"])
@pytest.mark.parametrize("value", [0, np.nan, np.inf])
def test_classify_demand_invalid_threshold(name, value):
    df = pd.DataFrame({"unique_id": [1], "ds": [0], "y": [1]})
    with pytest.raises(ValueError, match=name):
        classify_demand(df, **{name: value})
