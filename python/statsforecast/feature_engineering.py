__all__ = ["classify_demand", "mstl_decomposition"]


from typing import Tuple

import numpy as np
from utilsforecast.compat import DataFrame, pl, pl_DataFrame
from utilsforecast.processing import (
    counts_by_id,
    drop_index_if_pandas,
    horizontal_concat,
    is_none,
    maybe_compute_sort_indices,
    take_rows,
    vertical_concat,
)
from utilsforecast.validation import validate_format

from . import StatsForecast
from .models import MSTL, _demand, _predict_mstl_components


def mstl_decomposition(
    df: DataFrame,
    model: MSTL,
    freq: str,
    h: int,
) -> Tuple[DataFrame, DataFrame]:
    """Decompose the series into trend and seasonal using the MSTL model.

    Args:
        df (pandas or polars DataFrame): DataFrame with columns [`unique_id`, `ds`, `y`].
        model (statsforecast MSTL): Model to use for the decomposition.
        freq (str): Frequency of the data (pandas alias).
        h (int): Forecast horizon.

    Returns:
        Tuple[DataFrame, DataFrame]: A tuple containing:
            - train_df (pandas or polars DataFrame): Original dataframe with the 'trend' and 'seasonal' columns added.
            - X_df (pandas or polars DataFrame): Future dataframe to be provided to the predict method through `X_df`.
    """
    if not isinstance(model, MSTL):
        raise ValueError(f"`model` must be an MSTL instance, got {type(model)}")
    sort_idxs = maybe_compute_sort_indices(df, "unique_id", "ds")
    if sort_idxs is not None:
        df = take_rows(df, sort_idxs)
    df = drop_index_if_pandas(df)
    sf = StatsForecast(models=[model], freq=freq)
    sf.fit(df=df)
    X_df = sf._make_future_df(h=h)
    train_features = []
    future_features = []
    df_constructor = type(df)
    seas_cols = [c for c in sf.fitted_[0, 0].model_.columns if c.startswith("seasonal")]
    for fitted_model in sf.fitted_[:, 0]:
        train_features.append(fitted_model.model_[["trend"] + seas_cols])
        seas_comp = _predict_mstl_components(
            fitted_model.model_, h, model.season_length
        )
        future_df = df_constructor(
            {
                "trend": fitted_model.trend_forecaster.predict(h)["mean"],
                **dict(zip(seas_cols, seas_comp.T)),
            }
        )
        future_features.append(future_df)
    train_features = vertical_concat(train_features, match_categories=False)
    if isinstance(df, pl_DataFrame):
        train_features = pl.from_pandas(train_features)
    train_df = horizontal_concat([df, train_features])
    future_features = vertical_concat(future_features, match_categories=False)
    X_df = horizontal_concat([X_df, future_features])
    return train_df, X_df


def classify_demand(
    df: DataFrame,
    *,
    adi_threshold: float = 1.32,
    cv2_threshold: float = 0.49,
    id_col: str = "unique_id",
    time_col: str = "ds",
    target_col: str = "y",
) -> DataFrame:
    """Classify each series by demand frequency and variability.

    The average demand interval (ADI) is the number of observed periods
    divided by the number with positive demand. Leading and trailing zeros
    count towards the observation window. CV² is the sample variance of
    positive demand sizes divided by their squared mean.

    Args:
        df (pandas or polars DataFrame): One row per series and regular period.
            Include zero-demand periods explicitly. Missing dates are not filled.
        adi_threshold (float): ADI at or above which demand is infrequent.
        cv2_threshold (float): CV² at or above which demand is variable.
        id_col (str): Series identifier column.
        time_col (str): Time column.
        target_col (str): Column of finite, nonnegative demand values.

    Returns:
        DataFrame: One row per id with `adi`, `cv2` and `demand_type`. Frequent
            demand is smooth or erratic and infrequent demand is intermittent
            or lumpy, in order of increasing variability. With fewer than two
            positive periods, CV² is NaN and the series is unclassified.
            With no positive demand, ADI is also NaN.

    References:
        Syntetos, Boylan and Croston (2005). [On the categorization of demand
        patterns](https://doi.org/10.1057/palgrave.jors.2601841).
    """
    if not np.isfinite(adi_threshold) or adi_threshold <= 0:
        raise ValueError("adi_threshold must be finite and positive.")
    if not np.isfinite(cv2_threshold) or cv2_threshold <= 0:
        raise ValueError("cv2_threshold must be finite and positive.")
    validate_format(df, id_col, time_col, target_col)
    if id_col in {"adi", "cv2", "demand_type"}:
        raise ValueError("id_col conflicts with an output column.")
    if is_none(df[id_col]).any() or is_none(df[time_col]).any():
        raise ValueError("Series identifiers and times cannot be missing.")
    y = df[target_col].to_numpy()
    if np.iscomplexobj(y) or is_none(df[target_col]).any():
        raise ValueError("Demand must be finite and nonnegative.")
    y = y.astype(np.float64, copy=False)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Demand must be finite and nonnegative.")

    # Keep user-defined id names separate from the helper's "counts" column.
    counts = counts_by_id(df[id_col].to_frame("unique_id"), "unique_id")
    sort_idxs = maybe_compute_sort_indices(df, id_col, time_col)
    if sort_idxs is not None:
        y = y[sort_idxs]
    adi = np.full(len(counts), np.nan)
    cv2 = np.full(len(counts), np.nan)
    labels = []
    start = 0
    for i, size in enumerate(counts["counts"].to_numpy()):
        demand = _demand(y[start : start + size])
        start += size
        if demand.size:
            adi[i] = size / demand.size
        if demand.size < 2:
            labels.append("unclassified")
            continue
        # Power-of-two scaling protects the variance from overflow/underflow
        # without rounding ordinary inputs across a classification threshold.
        _, exponent = np.frexp(demand.max())
        demand = np.ldexp(demand, -exponent)
        cv2[i] = demand.var(ddof=1) / demand.mean() ** 2
        if adi[i] >= adi_threshold:
            labels.append("lumpy" if cv2[i] >= cv2_threshold else "intermittent")
        else:
            labels.append("erratic" if cv2[i] >= cv2_threshold else "smooth")
    return type(df)(
        {
            id_col: counts["unique_id"],
            "adi": adi,
            "cv2": cv2,
            "demand_type": np.asarray(labels, dtype=str),
        }
    )
