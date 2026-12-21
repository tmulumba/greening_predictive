from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "reports/model_comparison"
EXTRACT_PATH = ROOT / "outputs/evergreen_reference_sample_recreated.parquet"
PREDICTIONS_PATH = MODEL_DIR / "xgboost_predictions.parquet"
OLS_PREDICTIONS_PATH = MODEL_DIR / "later_year_predictions.parquet"
XGB_MANIFEST_PATH = MODEL_DIR / "xgboost_manifest.json"
LOCATION_COVERAGE_PATH = MODEL_DIR / "week6_location_coverage.csv"
TILE_MONTH_COVERAGE_PATH = MODEL_DIR / "week6_tile_month_coverage.csv"
XGB_METRICS_PATH = MODEL_DIR / "xgboost_metrics.csv"

PREDICTION_COLUMNS = [
    "pixel_id",
    "year",
    "month",
    "ndvi",
    "lst",
    "pred_baseline",
    "pred_ndvi",
    "err_baseline",
    "err_ndvi",
]
KEY_COLUMNS = ["pixel_id", "year", "month"]
TRAIN_COLUMNS = ["year", "month", "ndvi", "lst", "easting_m", "northing_m"]
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
MIN_TILE_LOCATIONS = 10


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required model manifest is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def encode_test_keys(frame: pd.DataFrame) -> np.ndarray:
    years = frame["year"].to_numpy(dtype=np.int64)
    months = frame["month"].to_numpy(dtype=np.int64)
    pixels = frame["pixel_id"].to_numpy(dtype=np.int64)
    if not np.isin(years, [2023, 2024]).all() or not np.isin(months, np.arange(1, 13)).all():
        raise ValueError("Prediction keys must cover only calendar months in 2023-2024.")
    return pixels * 24 + (years - 2023) * 12 + months - 1


def score_arrays(
    observed: np.ndarray, baseline: np.ndarray, with_ndvi: np.ndarray
) -> dict[str, float]:
    baseline_error = observed - baseline
    ndvi_error = observed - with_ndvi
    baseline_mae = float(np.abs(baseline_error).mean())
    ndvi_mae = float(np.abs(ndvi_error).mean())
    baseline_rmse = float(np.sqrt(np.square(baseline_error).mean()))
    ndvi_rmse = float(np.sqrt(np.square(ndvi_error).mean()))
    return {
        "baseline_mae": baseline_mae,
        "ndvi_mae": ndvi_mae,
        "mae_gain_baseline_minus_ndvi": baseline_mae - ndvi_mae,
        "baseline_rmse": baseline_rmse,
        "ndvi_rmse": ndvi_rmse,
        "rmse_gain_baseline_minus_ndvi": baseline_rmse - ndvi_rmse,
        "baseline_mean_signed_error": float(baseline_error.mean()),
        "ndvi_mean_signed_error": float(ndvi_error.mean()),
    }


def score_frame(frame: pd.DataFrame) -> dict[str, float | int]:
    result = score_arrays(
        frame["lst"].to_numpy(dtype=np.float64),
        frame["pred_baseline"].to_numpy(dtype=np.float64),
        frame["pred_ndvi"].to_numpy(dtype=np.float64),
    )
    result.update(
        {
            "rows": int(len(frame)),
            "pixels": int(frame["pixel_id"].nunique()),
            "months": int(frame[["year", "month"]].drop_duplicates().shape[0]),
        }
    )
    return result


def time_features(
    frame: pd.DataFrame, use_ndvi: bool, center: dict[str, float]
) -> np.ndarray:
    year = frame["year"].to_numpy(dtype=np.float64)
    month = frame["month"].to_numpy(dtype=np.float64)
    columns = [
        month,
        frame["easting_m"].to_numpy(dtype=np.float64) / 1000 - center["easting"],
        frame["northing_m"].to_numpy(dtype=np.float64) / 1000 - center["northing"],
        ((year - 2013) * 12 + month - 4) / 120,
    ]
    if use_ndvi:
        columns.append(frame["ndvi"].to_numpy(dtype=np.float64))
    return np.column_stack(columns)


def fit_time_feature_models(
    dataset: ds.Dataset, manifest: dict[str, Any]
) -> tuple[XGBRegressor, XGBRegressor, int, int]:
    training = dataset.to_table(
        columns=TRAIN_COLUMNS,
        filter=(ds.field("geographic_split") == "development")
        & (ds.field("calendar_role") == "fit"),
    ).to_pandas()
    training = training.dropna(subset=["ndvi", "lst", "easting_m", "northing_m"])
    expected_rows = int(manifest["training_rows_available"])
    if len(training) != expected_rows:
        raise ValueError(
            f"XGBoost time-feature fit rows changed: expected {expected_rows:,}, "
            f"found {len(training):,}."
        )
    for column in ("ndvi", "lst", "easting_m", "northing_m"):
        if not np.isfinite(training[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(
                f"The XGBoost time-feature training data has non-finite {column} values."
            )

    sample_size = int(manifest["training_rows_sampled"])
    seed = int(manifest["random_seed"])
    training_sample = training.sample(n=sample_size, random_state=seed)
    del training
    gc.collect()

    target = training_sample["lst"].to_numpy(dtype=np.float64)
    center = manifest["coordinate_center_km"]
    models: list[XGBRegressor] = []
    for use_ndvi in (False, True):
        model = XGBRegressor(**manifest["hyperparameters"])
        features = time_features(training_sample, use_ndvi, center)
        model.fit(features, target, verbose=False)
        models.append(model)
        del features
        gc.collect()

    del training_sample, target
    gc.collect()
    return models[0], models[1], expected_rows, sample_size


def score_time_feature_models(
    dataset: ds.Dataset,
    baseline_model: XGBRegressor,
    ndvi_model: XGBRegressor,
    manifest: dict[str, Any],
    expected_month_counts: pd.Series,
    expected_pixels: int,
    fit_rows: int,
    sample_size: int,
) -> dict[str, float | int]:
    test_filter = (
        (ds.field("geographic_split") == "development")
        & (ds.field("year") >= 2023)
        & (ds.field("year") <= 2024)
    )
    scanner = dataset.scanner(
        columns=TRAIN_COLUMNS,
        filter=test_filter,
        batch_size=200_000,
    )
    totals = {
        "baseline_absolute_error": 0.0,
        "ndvi_absolute_error": 0.0,
        "baseline_squared_error": 0.0,
        "ndvi_squared_error": 0.0,
        "baseline_signed_error": 0.0,
        "ndvi_signed_error": 0.0,
    }
    month_counts = pd.Series(0, index=expected_month_counts.index, dtype=np.int64)
    rows = 0
    center = manifest["coordinate_center_km"]

    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        numeric = frame[["ndvi", "lst", "easting_m", "northing_m"]].to_numpy()
        frame = frame.loc[np.isfinite(numeric).all(axis=1)]
        if frame.empty:
            continue
        features_baseline = time_features(frame, False, center)
        features_ndvi = time_features(frame, True, center)
        actual = frame["lst"].to_numpy(dtype=np.float64)
        baseline_error = actual - baseline_model.predict(features_baseline)
        ndvi_error = actual - ndvi_model.predict(features_ndvi)

        totals["baseline_absolute_error"] += float(np.abs(baseline_error).sum())
        totals["ndvi_absolute_error"] += float(np.abs(ndvi_error).sum())
        totals["baseline_squared_error"] += float(np.square(baseline_error).sum())
        totals["ndvi_squared_error"] += float(np.square(ndvi_error).sum())
        totals["baseline_signed_error"] += float(baseline_error.sum())
        totals["ndvi_signed_error"] += float(ndvi_error.sum())

        counts = frame.groupby(["year", "month"]).size()
        month_counts = month_counts.add(counts, fill_value=0).astype(np.int64)
        rows += len(frame)

    if rows != int(expected_month_counts.sum()) or not month_counts.equals(
        expected_month_counts.astype(np.int64)
    ):
        raise ValueError(
            "The streamed source test rows do not match the saved paired XGBoost "
            "prediction counts by month."
        )

    baseline_mae = totals["baseline_absolute_error"] / rows
    ndvi_mae = totals["ndvi_absolute_error"] / rows
    baseline_rmse = float(np.sqrt(totals["baseline_squared_error"] / rows))
    ndvi_rmse = float(np.sqrt(totals["ndvi_squared_error"] / rows))
    return {
        "baseline_mae": baseline_mae,
        "ndvi_mae": ndvi_mae,
        "mae_gain_baseline_minus_ndvi": baseline_mae - ndvi_mae,
        "baseline_rmse": baseline_rmse,
        "ndvi_rmse": ndvi_rmse,
        "rmse_gain_baseline_minus_ndvi": baseline_rmse - ndvi_rmse,
        "baseline_mean_signed_error": totals["baseline_signed_error"] / rows,
        "ndvi_mean_signed_error": totals["ndvi_signed_error"] / rows,
        "rows": rows,
        "pixels": expected_pixels,
        "months": int(len(expected_month_counts)),
        "fit_rows": fit_rows,
        "training_rows_sampled": sample_size,
        "time_feature": "elapsed decades since April 2013",
    }


def main() -> None:
    for path in (
        EXTRACT_PATH,
        PREDICTIONS_PATH,
        OLS_PREDICTIONS_PATH,
        XGB_METRICS_PATH,
        LOCATION_COVERAGE_PATH,
        TILE_MONTH_COVERAGE_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input is missing: {path}. Run the Week 6 OLS cell first "
                "to generate its coverage tables."
            )

    manifest = load_json(XGB_MANIFEST_PATH)
    predictions = pd.read_parquet(PREDICTIONS_PATH, columns=PREDICTION_COLUMNS)
    if predictions.duplicated(KEY_COLUMNS).any():
        raise ValueError("The saved XGBoost predictions contain duplicate pixel-month keys.")
    if not np.isfinite(
        predictions[
            [
                "ndvi",
                "lst",
                "pred_baseline",
                "pred_ndvi",
                "err_baseline",
                "err_ndvi",
            ]
        ].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("The saved XGBoost comparison contains incomplete or non-finite values.")

    actual = predictions["lst"].to_numpy(dtype=np.float64)
    error_baseline = actual - predictions["pred_baseline"].to_numpy(dtype=np.float64)
    error_ndvi = actual - predictions["pred_ndvi"].to_numpy(dtype=np.float64)
    if not np.allclose(error_baseline, predictions["err_baseline"], rtol=0, atol=1.1e-6):
        raise ValueError("Saved XGBoost baseline residuals do not match observed minus predicted LST.")
    if not np.allclose(error_ndvi, predictions["err_ndvi"], rtol=0, atol=1.1e-6):
        raise ValueError("Saved XGBoost NDVI residuals do not match observed minus predicted LST.")

    xgb_key_codes = encode_test_keys(predictions)
    xgb_key_codes = np.sort(xgb_key_codes, kind="quicksort")
    ols_keys = pd.read_parquet(OLS_PREDICTIONS_PATH, columns=KEY_COLUMNS)
    if ols_keys.duplicated(KEY_COLUMNS).any() or len(ols_keys) != len(predictions):
        raise ValueError("The saved OLS and XGBoost test keys are not one-to-one.")
    ols_key_codes = encode_test_keys(ols_keys)
    ols_key_codes = np.sort(ols_key_codes, kind="quicksort")
    if not np.array_equal(xgb_key_codes, ols_key_codes):
        raise ValueError("The saved OLS and XGBoost predictions do not use identical test rows.")
    del ols_keys, ols_key_codes
    gc.collect()

    original_metrics = score_frame(predictions)
    saved_metrics = pd.read_csv(XGB_METRICS_PATH)
    expected_metrics = saved_metrics.loc[
        (saved_metrics["model"] == "xgboost_baseline")
        & (saved_metrics["period"] == "2023_2024")
    ]
    expected_ndvi_metrics = saved_metrics.loc[
        (saved_metrics["model"] == "xgboost_ndvi")
        & (saved_metrics["period"] == "2023_2024")
    ]
    if len(expected_metrics) != 1 or len(expected_ndvi_metrics) != 1:
        raise ValueError("The Week 4 XGBoost metrics file lacks unique 2023-2024 model rows.")
    for metric_name in ("mae", "rmse"):
        if not np.isclose(
            original_metrics[f"baseline_{metric_name}"],
            expected_metrics.iloc[0][metric_name],
            rtol=0,
            atol=5.1e-7,
        ):
            raise ValueError(f"Saved XGBoost baseline {metric_name} changed from Week 4.")
        if not np.isclose(
            original_metrics[f"ndvi_{metric_name}"],
            expected_ndvi_metrics.iloc[0][metric_name],
            rtol=0,
            atol=5.1e-7,
        ):
            raise ValueError(f"Saved XGBoost NDVI {metric_name} changed from Week 4.")
    year_metrics = {
        year: score_frame(predictions.loc[predictions["year"] == year])
        for year in (2023, 2024)
    }
    predictions["year_month"] = (
        predictions["year"].astype(np.int64) * 12 + predictions["month"]
    )
    month_values = predictions["month"].to_numpy(dtype=np.int16)
    predictions["season"] = np.select(
        [np.isin(month_values, [6, 7, 8]), np.isin(month_values, [12, 1, 2])],
        ["Summer (Jun-Aug)", "Winter (Dec-Feb)"],
        default="Other months",
    )
    season_order = ["Summer (Jun-Aug)", "Winter (Dec-Feb)", "Other months"]
    seasonal_rows = [
        {"season": season, **score_frame(predictions.loc[predictions["season"] == season])}
        for season in season_order
    ]
    seasonal_table = pd.DataFrame(seasonal_rows)
    monthly_rows = []
    for (year, month), month_frame in predictions.groupby(["year", "month"], sort=True):
        monthly_rows.append(
            {
                "year": int(year),
                "month": int(month),
                "date": pd.Timestamp(year=int(year), month=int(month), day=1),
                **score_frame(month_frame),
            }
        )
    monthly_table = pd.DataFrame(monthly_rows)

    location_coverage = pd.read_csv(LOCATION_COVERAGE_PATH)
    tile_month_coverage = pd.read_csv(TILE_MONTH_COVERAGE_PATH)
    if location_coverage["pixel_id"].duplicated().any():
        raise ValueError("The Week 6 location-coverage table contains duplicate pixel IDs.")
    if tile_month_coverage.duplicated(["tile_id", "year", "month"]).any():
        raise ValueError("The Week 6 tile-month coverage table contains duplicate keys.")

    location_coverage["tile_id"] = location_coverage["tile_id"].astype(str)
    location_coverage["block_id"] = location_coverage["block_id"].astype(str)
    tile_month_coverage["tile_id"] = tile_month_coverage["tile_id"].astype(str)
    tile_names = sorted(location_coverage["tile_id"].unique())
    block_names = sorted(location_coverage["block_id"].unique())
    tile_lookup = {name: index for index, name in enumerate(tile_names)}
    block_lookup = {name: index for index, name in enumerate(block_names)}
    location_coverage["tile_code"] = (
        location_coverage["tile_id"].map(tile_lookup).astype(np.int32)
    )
    location_coverage["block_code"] = (
        location_coverage["block_id"].map(block_lookup).astype(np.int32)
    )

    pixel_limit = int(
        max(location_coverage["pixel_id"].max(), predictions["pixel_id"].max()) + 1
    )
    training_fraction_by_pixel = np.full(pixel_limit, np.nan, dtype=np.float64)
    tile_code_by_pixel = np.full(pixel_limit, -1, dtype=np.int32)
    block_code_by_pixel = np.full(pixel_limit, -1, dtype=np.int32)
    location_ids = location_coverage["pixel_id"].to_numpy(dtype=np.int64)
    training_fraction_by_pixel[location_ids] = location_coverage[
        "paired_training_fraction"
    ].to_numpy(dtype=np.float64)
    tile_code_by_pixel[location_ids] = location_coverage["tile_code"].to_numpy(
        dtype=np.int32
    )
    block_code_by_pixel[location_ids] = location_coverage["block_code"].to_numpy(
        dtype=np.int32
    )

    tile_location_counts = (
        location_coverage.groupby("tile_id")["pixel_id"].nunique().reindex(tile_names)
    )
    tile_sizes = tile_location_counts.to_numpy(dtype=np.int32)
    tile_month_coverage["tile_code"] = (
        tile_month_coverage["tile_id"].map(tile_lookup).astype(np.int32)
    )
    tile_month_coverage["month_code"] = (
        (tile_month_coverage["year"].astype(np.int64) - 2023) * 12
        + tile_month_coverage["month"].astype(np.int64)
        - 1
    )
    if (
        len(tile_month_coverage) != len(tile_names) * 24
        or not tile_month_coverage["month_code"].between(0, 23).all()
    ):
        raise ValueError("The Week 6 tile-month coverage table is incomplete.")
    expected_tile_sizes = tile_sizes[tile_month_coverage["tile_code"].to_numpy()]
    if not np.array_equal(
        expected_tile_sizes,
        tile_month_coverage["sampled_locations"].to_numpy(dtype=np.int32),
    ):
        raise ValueError("The saved tile support counts do not match the location table.")

    availability_by_tile_month = np.full((len(tile_names), 24), np.nan, dtype=np.float64)
    tile_support_by_tile_month = np.zeros((len(tile_names), 24), dtype=bool)
    tile_codes = tile_month_coverage["tile_code"].to_numpy(dtype=np.int32)
    month_codes = tile_month_coverage["month_code"].to_numpy(dtype=np.int32)
    availability_by_tile_month[tile_codes, month_codes] = tile_month_coverage[
        "paired_availability_fraction"
    ].to_numpy(dtype=np.float64)
    tile_support_by_tile_month[tile_codes, month_codes] = tile_month_coverage[
        "tile_support_adequate"
    ].to_numpy(dtype=bool)
    if not np.isfinite(availability_by_tile_month).all():
        raise ValueError("The Week 6 tile-month table has missing availability values.")
    expected_tile_support = np.broadcast_to(
        tile_sizes[:, None] >= MIN_TILE_LOCATIONS, (len(tile_names), 24)
    )
    if not np.array_equal(tile_support_by_tile_month, expected_tile_support):
        raise ValueError(
            "The tile-month support flags do not match the Week 6 minimum support rule."
        )

    prediction_ids = predictions["pixel_id"].to_numpy(dtype=np.int64)
    prediction_tile_codes = tile_code_by_pixel[prediction_ids]
    prediction_block_codes = block_code_by_pixel[prediction_ids]
    if (prediction_tile_codes < 0).any() or (prediction_block_codes < 0).any():
        raise ValueError("A saved XGBoost test location is missing its Week 6 coverage labels.")
    prediction_month_codes = (
        (predictions["year"].to_numpy(dtype=np.int64) - 2023) * 12
        + predictions["month"].to_numpy(dtype=np.int64)
        - 1
    )
    if ((prediction_month_codes < 0) | (prediction_month_codes >= 24)).any():
        raise ValueError("The XGBoost predictions include a month outside 2023-2024.")
    location_fractions = training_fraction_by_pixel[prediction_ids]
    tile_availability = availability_by_tile_month[
        prediction_tile_codes, prediction_month_codes
    ]
    screen_tile_month = tile_support_by_tile_month[
        prediction_tile_codes, prediction_month_codes
    ]
    strict_mask = (location_fractions >= 0.80) & (
        (~screen_tile_month) | (tile_availability >= 0.80)
    )
    strict_metrics = score_arrays(
        actual[strict_mask],
        predictions.loc[strict_mask, "pred_baseline"].to_numpy(dtype=np.float64),
        predictions.loc[strict_mask, "pred_ndvi"].to_numpy(dtype=np.float64),
    )
    strict_metrics.update(
        {
            "rows": int(strict_mask.sum()),
            "pixels": int(np.unique(prediction_ids[strict_mask]).size),
            "months": int(predictions.loc[strict_mask, "year_month"].nunique()),
        }
    )
    coverage_table = pd.DataFrame(
        [
            {
                **strict_metrics,
                "screen": "Location training coverage >= 80%; supported tile-month availability >= 80%",
                "location_screen_pass_count": int(
                    (location_coverage["paired_training_fraction"] >= 0.80).sum()
                ),
                "tile_screen_rows": int(screen_tile_month.sum()),
                "sparse_tile_rows_location_screen_only": int((~screen_tile_month).sum()),
                "rows_removed": int(len(predictions) - strict_mask.sum()),
                "interpretation": "Exploratory; the 80% cutoff was selected after final outcomes were inspected.",
            }
        ]
    )
    ols_summary = pd.read_csv(MODEL_DIR / "week6_robustness_summary.csv")
    ols_coverage = ols_summary.loc[
        ols_summary["check"] == "Stricter coverage (80%)"
    ]
    if len(ols_coverage) != 1 or int(ols_coverage.iloc[0]["rows"]) != int(
        strict_mask.sum()
    ):
        raise ValueError("The XGBoost 80% screen retained a different row set size than OLS.")

    row_counts = np.bincount(prediction_ids, minlength=pixel_limit)
    baseline_abs_sums = np.bincount(
        prediction_ids, weights=np.abs(error_baseline), minlength=pixel_limit
    )
    ndvi_abs_sums = np.bincount(
        prediction_ids, weights=np.abs(error_ndvi), minlength=pixel_limit
    )
    baseline_sq_sums = np.bincount(
        prediction_ids, weights=np.square(error_baseline), minlength=pixel_limit
    )
    ndvi_sq_sums = np.bincount(
        prediction_ids, weights=np.square(error_ndvi), minlength=pixel_limit
    )
    location_errors = location_coverage[
        ["pixel_id", "tile_id", "block_id", "paired_training_fraction"]
    ].copy()
    location_errors["paired_test_months"] = row_counts[location_ids]
    location_errors = location_errors.loc[location_errors["paired_test_months"] > 0].copy()
    error_ids = location_errors["pixel_id"].to_numpy(dtype=np.int64)
    error_rows = row_counts[error_ids]
    location_errors["baseline_location_mae"] = baseline_abs_sums[error_ids] / error_rows
    location_errors["ndvi_location_mae"] = ndvi_abs_sums[error_ids] / error_rows
    location_errors["mae_gain_baseline_minus_ndvi"] = (
        location_errors["baseline_location_mae"] - location_errors["ndvi_location_mae"]
    )
    location_errors["baseline_location_rmse"] = np.sqrt(
        baseline_sq_sums[error_ids] / error_rows
    )
    location_errors["ndvi_location_rmse"] = np.sqrt(ndvi_sq_sums[error_ids] / error_rows)
    equal_location_metrics = {
        "baseline_mae": float(location_errors["baseline_location_mae"].mean()),
        "ndvi_mae": float(location_errors["ndvi_location_mae"].mean()),
        "mae_gain_baseline_minus_ndvi": float(
            location_errors["mae_gain_baseline_minus_ndvi"].mean()
        ),
        "baseline_rmse": float(location_errors["baseline_location_rmse"].mean()),
        "ndvi_rmse": float(location_errors["ndvi_location_rmse"].mean()),
        "rmse_gain_baseline_minus_ndvi": float(
            (
                location_errors["baseline_location_rmse"]
                - location_errors["ndvi_location_rmse"]
            ).mean()
        ),
        "rows": int(len(predictions)),
        "pixels": int(len(location_errors)),
        "months": int(predictions[["year", "month"]].drop_duplicates().shape[0]),
    }

    block_rows = np.bincount(
        prediction_block_codes, minlength=len(block_names)
    )
    block_gain_sums = np.bincount(
        prediction_block_codes,
        weights=np.abs(error_baseline) - np.abs(error_ndvi),
        minlength=len(block_names),
    )
    occupied_blocks = np.flatnonzero(block_rows > 0)
    if len(occupied_blocks) < 2:
        raise ValueError("Too few occupied development blocks for a paired block bootstrap.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled_blocks = rng.integers(
        0,
        len(occupied_blocks),
        size=(BOOTSTRAP_REPLICATES, len(occupied_blocks)),
    )
    selected_blocks = occupied_blocks[sampled_blocks]
    bootstrap_gains = block_gain_sums[selected_blocks].sum(axis=1) / block_rows[
        selected_blocks
    ].sum(axis=1)
    lower, upper = np.quantile(bootstrap_gains, [0.025, 0.975])
    bootstrap_table = pd.DataFrame(
        [
            {
                "estimand": "row-weighted baseline MAE minus NDVI MAE",
                "confidence_level": 0.95,
                "lower_percentile": float(lower),
                "upper_percentile": float(upper),
                "blocks_resampled": int(len(occupied_blocks)),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "seed": BOOTSTRAP_SEED,
                "review_status": "Provisional; supervisor review required",
            }
        ]
    )

    predictions["date"] = pd.to_datetime(
        {"year": predictions["year"], "month": predictions["month"], "day": 1}
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    positions = np.arange(len(season_order))
    bar_width = 0.36
    axes[0].bar(
        positions - bar_width / 2,
        seasonal_table["baseline_mae"],
        bar_width,
        label="XGBoost baseline",
    )
    axes[0].bar(
        positions + bar_width / 2,
        seasonal_table["ndvi_mae"],
        bar_width,
        label="XGBoost + NDVI",
    )
    axes[0].set_xticks(positions, season_order)
    axes[0].set_ylabel("MAE (degrees C)")
    axes[0].set_title("XGBoost paired MAE by season")
    axes[0].legend()
    axes[1].plot(
        monthly_table["date"],
        monthly_table["mae_gain_baseline_minus_ndvi"],
        marker="o",
    )
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("Baseline MAE - NDVI MAE (degrees C)")
    axes[1].set_xlabel("Month")
    axes[1].set_title("XGBoost monthly paired MAE gain; positive favours NDVI")
    fig.savefig(MODEL_DIR / "week6_xgboost_seasonal_performance.png", dpi=180)
    plt.close(fig)

    monthly_counts = predictions.groupby(["year", "month"]).size()
    monthly_counts.index = pd.MultiIndex.from_tuples(
        [(int(year), int(month)) for year, month in monthly_counts.index],
        names=["year", "month"],
    )
    del (
        predictions,
        actual,
        error_baseline,
        error_ndvi,
        xgb_key_codes,
        location_ids,
        row_counts,
        baseline_abs_sums,
        ndvi_abs_sums,
        baseline_sq_sums,
        ndvi_sq_sums,
        prediction_ids,
        prediction_tile_codes,
        prediction_block_codes,
        prediction_month_codes,
        location_fractions,
        tile_availability,
        screen_tile_month,
        strict_mask,
    )
    gc.collect()

    dataset = ds.dataset(EXTRACT_PATH, format="parquet")
    baseline_model, ndvi_model, fit_rows, sample_size = fit_time_feature_models(
        dataset, manifest
    )
    time_metrics = score_time_feature_models(
        dataset,
        baseline_model,
        ndvi_model,
        manifest,
        monthly_counts,
        int(original_metrics["pixels"]),
        fit_rows,
        sample_size,
    )

    robustness_rows = []

    def add_row(check: str, metrics: dict[str, Any], refitted: str, note: str) -> None:
        robustness_rows.append(
            {
                "check": check,
                "prediction_setting": "Known development locations; 2023-2024",
                "rows": metrics["rows"],
                "pixels": metrics["pixels"],
                "months": metrics["months"],
                "baseline_mae": metrics["baseline_mae"],
                "ndvi_mae": metrics["ndvi_mae"],
                "mae_gain_baseline_minus_ndvi": metrics[
                    "mae_gain_baseline_minus_ndvi"
                ],
                "baseline_rmse": metrics["baseline_rmse"],
                "ndvi_rmse": metrics["ndvi_rmse"],
                "rmse_gain_baseline_minus_ndvi": metrics[
                    "rmse_gain_baseline_minus_ndvi"
                ],
                "models_refitted": refitted,
                "interpretation": note,
            }
        )

    add_row("Original test", original_metrics, "No", "All original paired rows.")
    for year in (2023, 2024):
        add_row(str(year), year_metrics[year], "No", f"{year} only.")
    for row in seasonal_rows:
        add_row(
            row["season"],
            row,
            "No",
            "Season derived from numeric month; positive gain favours NDVI.",
        )
    add_row(
        "Stricter coverage (80%)",
        strict_metrics,
        "No",
        "Exploratory; tile-month screen applies where tile n >= 10.",
    )
    add_row(
        "Equal-location weighting",
        equal_location_metrics,
        "No",
        "Mean per-location MAE and RMSE; not row-weighted metrics.",
    )
    add_row(
        "Shared elapsed-time feature",
        time_metrics,
        "Yes; both fit on 2013-2021 only",
        "Tree-based time-feature sensitivity; elapsed time is not a linear trend constraint.",
    )
    robustness_table = pd.DataFrame(robustness_rows)

    outputs = {
        "week6_xgboost_robustness_summary.csv": robustness_table,
        "week6_xgboost_seasonal_metrics.csv": seasonal_table,
        "week6_xgboost_monthly_metrics.csv": monthly_table,
        "week6_xgboost_coverage_metrics.csv": coverage_table,
        "week6_xgboost_location_errors_equal_weight.csv": location_errors,
        "week6_xgboost_shared_time_feature_metrics.csv": pd.DataFrame([time_metrics]),
        "week6_xgboost_paired_block_bootstrap.csv": bootstrap_table,
    }
    for filename, table in outputs.items():
        table.to_csv(MODEL_DIR / filename, index=False)

    result_manifest = {
        "test_period": "2023-2024",
        "geographic_split": "development locations",
        "paired_rows": int(original_metrics["rows"]),
        "paired_locations": int(original_metrics["pixels"]),
        "ols_test_keys_match_exactly": True,
        "training_rows_available": fit_rows,
        "training_rows_sampled": sample_size,
        "random_seed": int(manifest["random_seed"]),
        "time_feature": "elapsed decades since April 2013",
        "time_feature_model_parameters": manifest["hyperparameters"],
        "coverage_cutoff": 0.80,
        "coverage_status": "Exploratory; cutoff selected after final outcomes were inspected.",
        "block_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "block_bootstrap_seed": BOOTSTRAP_SEED,
        "block_bootstrap_status": "Provisional; supervisor review required.",
        "outputs": list(outputs)
        + [
            "week6_xgboost_seasonal_performance.png",
            "week6_xgboost_manifest.json",
        ],
    }
    (MODEL_DIR / "week6_xgboost_manifest.json").write_text(
        json.dumps(result_manifest, indent=2) + "\n", encoding="utf-8"
    )

    print(robustness_table.round(4).to_string(index=False))
    print("\nProvisional paired block-bootstrap interval:")
    print(bootstrap_table.to_string(index=False))
    print(f"\nSaved XGBoost Week 6 outputs under {MODEL_DIR}")


if __name__ == "__main__":
    main()
