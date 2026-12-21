from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from matplotlib.colors import TwoSlopeNorm
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
EXTRACT_PATH = ROOT / "outputs/evergreen_reference_sample_recreated.parquet"
MODEL_DIR = ROOT / "reports/model_comparison"
SPATIAL_DIR = ROOT / "reports/spatial_test"
OLS_MANIFEST_PATH = MODEL_DIR / "model_manifest.json"
XGB_MANIFEST_PATH = MODEL_DIR / "xgboost_manifest.json"
WEEK5_REFERENCE_PATH = SPATIAL_DIR / "spatial_test_overall.csv"

TRAIN_COLUMNS = ["year", "month", "ndvi", "lst", "easting_m", "northing_m"]
TEST_COLUMNS = [
    "pixel_id",
    "year",
    "month",
    "ndvi",
    "lst",
    "easting_m",
    "northing_m",
    "block_id",
    "calendar_role",
]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required model manifest is missing: {path}")
    return json.loads(path.read_text())


def xgb_features(
    frame: pd.DataFrame, use_ndvi: bool, center: dict[str, float]
) -> np.ndarray:
    columns = [
        frame["month"].to_numpy(dtype=np.float64),
        frame["easting_m"].to_numpy(dtype=np.float64) / 1000 - center["easting"],
        frame["northing_m"].to_numpy(dtype=np.float64) / 1000 - center["northing"],
    ]
    if use_ndvi:
        columns.append(frame["ndvi"].to_numpy(dtype=np.float64))
    return np.column_stack(columns)


def ols_features(
    frame: pd.DataFrame, features: list[str], center: dict[str, float]
) -> np.ndarray:
    x = frame["easting_m"].to_numpy(dtype=np.float64) / 1000 - center["easting"]
    y = frame["northing_m"].to_numpy(dtype=np.float64) / 1000 - center["northing"]
    values: dict[str, np.ndarray] = {
        "intercept": np.ones(len(frame), dtype=np.float64),
        "x_km": x,
        "y_km": y,
        "x_km_sq": x**2,
        "x_y": x * y,
        "y_km_sq": y**2,
        "ndvi": frame["ndvi"].to_numpy(dtype=np.float64),
    }
    for month in range(2, 13):
        values[f"month_{month}"] = (
            frame["month"].to_numpy(dtype=np.int16) == month
        ).astype(np.float64)
    missing_features = set(features) - values.keys()
    if missing_features:
        raise ValueError(f"Unsupported OLS manifest features: {sorted(missing_features)}")
    return np.column_stack([values[name] for name in features])


def fit_xgb_models(
    dataset: ds.Dataset, manifest: dict[str, Any]
) -> tuple[dict[str, XGBRegressor], int, int]:
    training = dataset.to_table(
        columns=TRAIN_COLUMNS,
        filter=(ds.field("geographic_split") == "development")
        & (ds.field("calendar_role") == "fit"),
    ).to_pandas()
    training = training.dropna(subset=["ndvi", "lst"])
    available_rows = len(training)
    expected_rows = int(manifest["training_rows_available"])
    if available_rows != expected_rows:
        raise ValueError(
            f"Week 4 XGBoost fit rows changed: expected {expected_rows:,}, "
            f"found {available_rows:,}."
        )

    sample_size = min(int(manifest["training_rows_sampled"]), available_rows)
    training_sample = training.sample(
        n=sample_size, random_state=int(manifest["random_seed"])
    )
    del training
    gc.collect()

    models: dict[str, XGBRegressor] = {}
    target = training_sample["lst"].to_numpy(dtype=np.float64)
    center = manifest["coordinate_center_km"]
    for name, use_ndvi in (("baseline", False), ("ndvi", True)):
        model = XGBRegressor(**manifest["hyperparameters"])
        features = xgb_features(training_sample, use_ndvi, center)
        model.fit(features, target, verbose=False)
        models[name] = model
        del features
        gc.collect()

    del training_sample, target
    gc.collect()
    return models, available_rows, sample_size


def score_arrays(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = observed - predicted
    total_sum_squares = np.square(observed - observed.mean()).sum(dtype=np.float64)
    r2 = (
        1 - np.square(errors).sum(dtype=np.float64) / total_sum_squares
        if total_sum_squares > 0
        else float("nan")
    )
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "mean_signed_error": float(errors.mean()),
        "r2": float(r2),
    }


def verify_week5_recreation(
    dataset: ds.Dataset,
    models: dict[str, XGBRegressor],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if not WEEK5_REFERENCE_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot verify the recreated models; missing Week 5 reference: "
            f"{WEEK5_REFERENCE_PATH}"
        )
    expected = pd.read_csv(WEEK5_REFERENCE_PATH).set_index("Unnamed: 0")
    if "ALL_RESERVED" not in expected.index:
        expected = pd.read_csv(WEEK5_REFERENCE_PATH, index_col=0)
    reference = expected.loc["ALL_RESERVED"]
    filter_expression = (
        (ds.field("geographic_split") == "spatial_test")
        & (ds.field("year") >= 2013)
        & (ds.field("year") <= 2021)
    )
    scanner = dataset.scanner(
        columns=["pixel_id", "block_id"] + TRAIN_COLUMNS,
        filter=filter_expression,
        batch_size=250_000,
    )

    count = 0
    pixels: set[int] = set()
    stats = {
        name: {
            "absolute_error_sum": 0.0,
            "squared_error_sum": 0.0,
            "signed_error_sum": 0.0,
        }
        for name in ("baseline", "ndvi")
    }
    observed_sum = 0.0
    observed_square_sum = 0.0

    for batch in scanner.to_batches():
        frame = batch.to_pandas().dropna(subset=["ndvi", "lst"])
        if frame.empty:
            continue
        actual = frame["lst"].to_numpy(dtype=np.float64)
        observed_sum += float(actual.sum(dtype=np.float64))
        observed_square_sum += float(np.square(actual).sum(dtype=np.float64))
        count += len(frame)
        pixels.update(frame["pixel_id"].unique().tolist())

        for name, use_ndvi in (("baseline", False), ("ndvi", True)):
            predicted = models[name].predict(
                xgb_features(frame, use_ndvi, manifest["coordinate_center_km"])
            )
            errors = actual - predicted
            stats[name]["absolute_error_sum"] += float(
                np.abs(errors).sum(dtype=np.float64)
            )
            stats[name]["squared_error_sum"] += float(
                np.square(errors).sum(dtype=np.float64)
            )
            stats[name]["signed_error_sum"] += float(errors.sum(dtype=np.float64))

    if count == 0:
        raise ValueError("Week 5 reference test contains no complete paired rows.")
    mean_actual = observed_sum / count
    total_sum_squares = observed_square_sum - count * mean_actual**2
    verified: dict[str, Any] = {"rows": count, "pixels": len(pixels), "models": {}}
    for name in ("baseline", "ndvi"):
        observed_metrics = {
            "mae": stats[name]["absolute_error_sum"] / count,
            "rmse": float(np.sqrt(stats[name]["squared_error_sum"] / count)),
            "mean_signed_error": stats[name]["signed_error_sum"] / count,
            "r2": 1 - stats[name]["squared_error_sum"] / total_sum_squares,
        }
        expected_metrics = {
            "mae": float(reference[f"xgboost_{name}_mae"]),
            "rmse": float(reference[f"xgboost_{name}_rmse"]),
        }
        for metric, expected_value in expected_metrics.items():
            if not np.isclose(
                observed_metrics[metric], expected_value, rtol=0, atol=1e-4
            ):
                raise ValueError(
                    f"Recreated XGBoost {name} {metric} ({observed_metrics[metric]:.6f}) "
                    f"does not match the saved Week 5 value ({expected_value:.6f}); "
                    "stop before using this model for Week 7."
                )
        verified["models"][name] = observed_metrics
    return verified


def add_metrics_rows(
    test: pd.DataFrame, prediction_columns: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = [
        ("2023–2024", np.ones(len(test), dtype=bool)),
        ("2023", test["year"].to_numpy() == 2023),
        ("2024", test["year"].to_numpy() == 2024),
    ]
    for period, mask in groups:
        frame = test.loc[mask]
        observed = frame["lst"].to_numpy(dtype=np.float64)
        for family, (baseline_column, ndvi_column) in prediction_columns.items():
            baseline = score_arrays(
                observed, frame[baseline_column].to_numpy(dtype=np.float64)
            )
            ndvi = score_arrays(observed, frame[ndvi_column].to_numpy(dtype=np.float64))
            rows.append(
                {
                    "model_family": family,
                    "period": period,
                    "geography": "reserved spatial-test blocks",
                    "rows": len(frame),
                    "pixels": int(frame["pixel_id"].nunique()),
                    "blocks": int(frame["block_id"].nunique()),
                    "months": int(frame[["year", "month"]].drop_duplicates().shape[0]),
                    "baseline_mae": baseline["mae"],
                    "ndvi_mae": ndvi["mae"],
                    "mae_gain_baseline_minus_ndvi": baseline["mae"] - ndvi["mae"],
                    "baseline_rmse": baseline["rmse"],
                    "ndvi_rmse": ndvi["rmse"],
                    "rmse_gain_baseline_minus_ndvi": baseline["rmse"] - ndvi["rmse"],
                    "baseline_mean_signed_error": baseline["mean_signed_error"],
                    "ndvi_mean_signed_error": ndvi["mean_signed_error"],
                    "baseline_r2": baseline["r2"],
                    "ndvi_r2": ndvi["r2"],
                    "r2_gain_ndvi_minus_baseline": ndvi["r2"] - baseline["r2"],
                }
            )
    return pd.DataFrame(rows)


def block_metrics(
    test: pd.DataFrame, prediction_columns: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for block_id, frame in test.groupby("block_id", sort=True):
        observed = frame["lst"].to_numpy(dtype=np.float64)
        row: dict[str, Any] = {
            "block_id": block_id,
            "rows": len(frame),
            "pixels": int(frame["pixel_id"].nunique()),
            "easting_km": float(frame["easting_m"].mean() / 1000),
            "northing_km": float(frame["northing_m"].mean() / 1000),
        }
        for family, (baseline_column, ndvi_column) in prediction_columns.items():
            baseline_mae = score_arrays(
                observed, frame[baseline_column].to_numpy(dtype=np.float64)
            )["mae"]
            ndvi_mae = score_arrays(
                observed, frame[ndvi_column].to_numpy(dtype=np.float64)
            )["mae"]
            row[f"{family}_baseline_mae"] = baseline_mae
            row[f"{family}_ndvi_mae"] = ndvi_mae
            row[f"{family}_mae_gain_baseline_minus_ndvi"] = (
                baseline_mae - ndvi_mae
            )
        rows.append(row)
    return pd.DataFrame(rows)


def save_split_map(dataset: ds.Dataset, path: Path) -> None:
    filter_expression = (ds.field("year") == 2023) & (ds.field("month") == 1)
    locations = dataset.to_table(
        columns=["pixel_id", "easting_m", "northing_m", "geographic_split"],
        filter=filter_expression,
    ).to_pandas()
    locations = locations.drop_duplicates("pixel_id")
    fig, ax = plt.subplots(figsize=(8, 7))
    for split, label, color, size, alpha in (
        ("development", "Development locations", "#537d99", 1.1, 0.3),
        ("spatial_test", "Reserved spatial-test blocks", "#c65f42", 2.0, 0.75),
    ):
        part = locations[locations["geographic_split"] == split]
        ax.scatter(
            part["easting_m"] / 1000,
            part["northing_m"] / 1000,
            s=size,
            alpha=alpha,
            color=color,
            label=f"{label} (n={part.pixel_id.nunique():,})",
            rasterized=True,
        )
    ax.set(
        xlabel="Easting (km; UTM Zone 40N)",
        ylabel="Northing (km; UTM Zone 40N)",
        title="Geographic evaluation split",
    )
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_observed_predicted_plot(
    test: pd.DataFrame,
    prediction_columns: dict[str, tuple[str, str]],
    path: Path,
) -> None:
    observed = test["lst"].to_numpy(dtype=np.float64)
    predictions = [
        (family, label, column)
        for family, columns in prediction_columns.items()
        for label, column in zip(("Baseline", "With NDVI"), columns)
    ]
    all_values = [observed] + [
        test[column].to_numpy(dtype=np.float64) for _, _, column in predictions
    ]
    low = min(float(values.min()) for values in all_values)
    high = max(float(values.max()) for values in all_values)
    padding = (high - low) * 0.03
    low -= padding
    high += padding

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 10), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, (family, label, column) in zip(axes.flat, predictions):
        predicted = test[column].to_numpy(dtype=np.float64)
        image = ax.hexbin(
            observed,
            predicted,
            gridsize=65,
            mincnt=1,
            bins="log",
            cmap="viridis",
            linewidths=0,
        )
        ax.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1)
        ax.set(
            xlim=(low, high),
            ylim=(low, high),
            xlabel="Observed LST (°C)",
            ylabel="Predicted LST (°C)",
            title=f"{family}: {label}",
        )
    fig.colorbar(image, ax=axes, label="Log observation count")
    fig.suptitle("Week 7 combined test: reserved locations, 2023–2024")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_block_gain_map(blocks: pd.DataFrame, path: Path) -> None:
    families = ("OLS", "XGBoost")
    maximum_gain = max(
        float(blocks[f"{family}_mae_gain_baseline_minus_ndvi"].abs().max())
        for family in families
    )
    limit = max(maximum_gain, 1e-6)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 6), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, family in zip(axes, families):
        scatter = ax.scatter(
            blocks["easting_km"],
            blocks["northing_km"],
            c=blocks[f"{family}_mae_gain_baseline_minus_ndvi"],
            cmap="RdYlGn",
            norm=norm,
            s=45,
            edgecolor="black",
            linewidth=0.25,
        )
        ax.set(
            xlabel="Easting (km; UTM Zone 40N)",
            ylabel="Northing (km; UTM Zone 40N)",
            title=family.upper(),
        )
    fig.colorbar(
        scatter,
        ax=axes,
        label="Baseline MAE − NDVI-model MAE (°C); positive favors NDVI",
    )
    fig.suptitle("Week 7 paired MAE gain by reserved block")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    required_paths = (EXTRACT_PATH, OLS_MANIFEST_PATH, XGB_MANIFEST_PATH)
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError("Required Week 7 inputs are missing: " + ", ".join(missing_paths))
    SPATIAL_DIR.mkdir(parents=True, exist_ok=True)

    dataset = ds.dataset(EXTRACT_PATH, format="parquet")
    ols_manifest = load_json(OLS_MANIFEST_PATH)
    xgb_manifest = load_json(XGB_MANIFEST_PATH)
    ols_center = ols_manifest["coordinate_center_km"]
    xgb_center = xgb_manifest["coordinate_center_km"]
    if ols_center != xgb_center:
        raise ValueError("OLS and XGBoost manifests use different coordinate centers.")

    test_filter = (
        (ds.field("geographic_split") == "spatial_test")
        & (ds.field("calendar_role") == "final_evaluation")
    )
    test = dataset.to_table(columns=TEST_COLUMNS, filter=test_filter).to_pandas()
    test = test.dropna(subset=["ndvi", "lst"]).reset_index(drop=True)
    if test.empty:
        raise ValueError("No complete paired Week 7 rows found in reserved locations.")
    if set(test["year"].unique()) != {2023, 2024}:
        raise ValueError(
            f"Expected reserved final-evaluation years 2023 and 2024; "
            f"found {sorted(test.year.unique().tolist())}."
        )

    xgb_models, fit_rows, sampled_rows = fit_xgb_models(dataset, xgb_manifest)
    reference_check = verify_week5_recreation(dataset, xgb_models, xgb_manifest)

    ols_models = ols_manifest["models"]
    ols_center = ols_manifest["coordinate_center_km"]
    for name in ("baseline", "ndvi"):
        specification = ols_models[name]
        design = ols_features(test, specification["features"], ols_center)
        coefficients = np.asarray(specification["beta"], dtype=np.float64)
        if design.shape[1] != len(coefficients):
            raise ValueError(
                f"OLS {name} design has {design.shape[1]} features but manifest "
                f"contains {len(coefficients)} coefficients."
            )
        test[f"ols_{name}_prediction"] = design @ coefficients
        del design

    for name, use_ndvi in (("baseline", False), ("ndvi", True)):
        test[f"xgboost_{name}_prediction"] = xgb_models[name].predict(
            xgb_features(test, use_ndvi, xgb_center)
        )

    if not np.isfinite(
        test[
            [
                "ols_baseline_prediction",
                "ols_ndvi_prediction",
                "xgboost_baseline_prediction",
                "xgboost_ndvi_prediction",
            ]
        ].to_numpy()
    ).all():
        raise ValueError("Week 7 produced non-finite predictions.")

    prediction_columns = {
        "OLS": ("ols_baseline_prediction", "ols_ndvi_prediction"),
        "XGBoost": ("xgboost_baseline_prediction", "xgboost_ndvi_prediction"),
    }
    summary = add_metrics_rows(test, prediction_columns)
    blocks = block_metrics(test, prediction_columns)
    summary_path = SPATIAL_DIR / "week7_combined_test_metrics.csv"
    block_path = SPATIAL_DIR / "week7_combined_test_by_block.csv"
    prediction_path = SPATIAL_DIR / "week7_combined_test_predictions.parquet"
    split_map_path = SPATIAL_DIR / "week7_geographic_split_map.png"
    observed_predicted_path = SPATIAL_DIR / "week7_observed_vs_predicted.png"
    block_map_path = SPATIAL_DIR / "week7_block_mae_gain_map.png"
    manifest_path = SPATIAL_DIR / "week7_combined_test_manifest.json"

    summary.to_csv(summary_path, index=False)
    blocks.to_csv(block_path, index=False)
    prediction_columns_to_save = [
        "pixel_id",
        "year",
        "month",
        "block_id",
        "lst",
        "ndvi",
        *prediction_columns["OLS"],
        *prediction_columns["XGBoost"],
    ]
    predictions = test[prediction_columns_to_save].rename(
        columns={"lst": "observed_lst", "ndvi": "observed_ndvi"}
    )
    for column in prediction_columns_to_save[6:]:
        predictions[column.replace("_prediction", "_error")] = (
            predictions["observed_lst"] - predictions[column]
        )
    predictions.to_parquet(prediction_path, index=False, compression="zstd")

    save_split_map(dataset, split_map_path)
    save_observed_predicted_plot(test, prediction_columns, observed_predicted_path)
    save_block_gain_map(blocks, block_map_path)

    manifest = {
        "analysis": "Week 7 combined later-year and unseen-area test",
        "test_period": "2023-2024",
        "geography": "spatial_test blocks excluded from model fitting and 2022 model choice",
        "paired_rows": len(test),
        "pixels": int(test["pixel_id"].nunique()),
        "blocks_with_paired_rows": int(test["block_id"].nunique()),
        "months": int(test[["year", "month"]].drop_duplicates().shape[0]),
        "models": ["OLS baseline", "OLS + NDVI", "XGBoost baseline", "XGBoost + NDVI"],
        "training_rows_available": fit_rows,
        "xgboost_training_rows_sampled": sampled_rows,
        "xgboost_seed": int(xgb_manifest["random_seed"]),
        "week5_xgboost_reproduction_check": reference_check,
        "interpretation_notes": [
            "A positive baseline-minus-NDVI error difference favors adding NDVI.",
            "NDVI is observed in the same month as LST; this is not a forecast made before NDVI is observed or a causal cooling estimate.",
            "The reserved blocks are scattered and have no approved exclusion buffer; spatial dependence may remain.",
            "Confirm whether the combined-test outcomes were previously inspected before describing this result as confirmatory.",
        ],
        "outputs": {
            "metrics": str(summary_path.relative_to(ROOT)),
            "by_block": str(block_path.relative_to(ROOT)),
            "predictions": str(prediction_path.relative_to(ROOT)),
            "split_map": str(split_map_path.relative_to(ROOT)),
            "observed_vs_predicted": str(observed_predicted_path.relative_to(ROOT)),
            "block_gain_map": str(block_map_path.relative_to(ROOT)),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Week 5 model reproduction check passed: {reference_check['rows']:,} rows.")
    print(f"Week 7 paired test: {len(test):,} rows, {test.pixel_id.nunique():,} pixels.")
    print(summary.round(4).to_string(index=False))
    print(f"Saved Week 7 results to {SPATIAL_DIR}")


if __name__ == "__main__":
    main()
