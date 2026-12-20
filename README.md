# Greening predictive analysis

This project asks whether monthly vegetation greenness (NDVI) improves estimates
of daytime land-surface temperature (LST), beyond season and location, and whether
that improvement holds in later years and unseen areas. This is a prediction
comparison, not a causal estimate.

## Project sequence

Follow the notebooks in order; each starts with its scope, inputs, and next step:

1. [Week 1 — build and validate the eligible dataset](notebooks/week_01_data_extraction.ipynb)
2. [Week 2 — explore training data and trends](notebooks/week_02_training_exploration.ipynb)
3. [Week 3 — OLS model selection and evaluation](notebooks/week_03_ols_analysis.ipynb)
4. [Week 4 — XGBoost comparison](notebooks/week_04_xgboost_comparison.ipynb)
5. [Week 5 — reserved-location evaluation](notebooks/week_05_spatial_holdout.ipynb)
6. [Week 6 — robustness checks](notebooks/week_06_robustness_checks.ipynb)
7. [Week 7 — combined later-year and spatial test](notebooks/week_07_combined_test.ipynb)

## Source data

The private source bundle belongs in `data/source/`. It contains:

- `evergreen_locations.parquet`: one row per pixel, with `pixel_id`, longitude,
  latitude, and a full-period green-month count;
- `evergreen_monthly_2013.parquet` through `evergreen_monthly_2024.parquet`:
  annual pixel-month records with NDVI and LST; and
- source checksums and a manifest.

The annual files cover April 2013 through December 2024 (141 months) and
461,695 locations. Keep private source data read-only and do not commit it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Verify source files against the project checksums before analysis:

```bash
cd data/source
shasum -a 256 -c ../../docs/source_data_checksums.sha256
cd ../..
```

## Build the eligible extract and split labels

Run:

```bash
python scripts/recreate_reference_sample.py
```

The script:

1. Checks source schemas, keys, IDs, dates, and coordinate completeness.
2. Defines eligibility using April 2013–December 2021 only: at least three
   non-missing monthly NDVI values strictly greater than 0.2. It also records the
   number of valid NDVI months in that period.
3. Keeps every available monthly record from April 2013 through December 2024
   for eligible locations, including low or missing NDVI and missing LST.
4. Joins coordinates by `pixel_id` and projects longitude/latitude from EPSG:4326
   to UTM Zone 40N (EPSG:32640), using longitude first.
5. Assigns fixed-origin (0, 0) 1-km tiles using
   `floor(easting_m / 1000)` and `floor(northing_m / 1000)`. It assigns
   provisional 4-km blocks by grouping each 4-by-4 set of those tiles.
6. Assigns about 20% of occupied blocks to a spatial-test set with a seeded
   SHA-256 ranking of block IDs (default seed `42`). Every pixel in a block gets
   the same assignment. No NDVI or LST outcomes are used to choose the blocks.
7. Adds calendar roles: 2013–2021 `fit`, 2022 `validation`, and 2023–2024
   `final_evaluation`. The per-row `analysis_role` clarifies how geographic and
   calendar roles combine.

The full extract is written to the ignored
`outputs/evergreen_reference_sample_recreated.parquet`. This is the only output
file created by the script. Pixel eligibility, coordinates, grid labels, and
geographic/calendar roles are stored directly in the monthly Parquet; no
additional label tables or map are generated. No locations or pixel values are
sampled or averaged by tile.

The same script then validates the Parquet: it checks monthly keys and date
coverage, eligibility counts, geographic and calendar labels, and coordinate/grid
calculations. It also compares every selected raw pixel/date/NDVI/LST record
against the curated annual source Parquet files using streaming hashes, without
loading the full panel into memory. No separate source NumPy arrays are present
in this project. No zero-value filter is applied: supplied zero-as-NoData NDVI
values are already represented as missing in the curated inputs.

`notebooks/week_01_data_extraction.ipynb` runs the combined extraction and validation
script and inspects the resulting Parquet.

Use the roles carefully: only `development` pixels with `calendar_role=fit` may
be used for model fitting; development pixels in 2022 are for model choice, and
development pixels in 2023–2024 are for final later-year evaluation. Do not use
LST from `spatial_test` blocks for fitting or model choices. Those outcomes are
reserved for an unseen-area test after choices are frozen; 2023–2024 there also
supports a later-year plus unseen-area test.

The selected blocks are a seeded random set, not contiguous regions. No exclusion
buffer is applied because its distance has not been approved. The spatial block
size, scattered-block design, and buffer should be confirmed with the supervisor
at the review checkpoint before EDA or treating these labels as a final scientific
test design.

## Training-data exploration and LST trend

After creating the extract, open and run
[`notebooks/week_02_training_exploration.ipynb`](notebooks/week_02_training_exploration.ipynb)
from top to bottom. It contains the training-period coverage, distributions,
location histories, seasonal relationships, correlations, monthly paired-data
means, season-adjusted LST trend, and proposed model-comparison plan in one place.
It reads only development locations from April 2013 through December 2021; 2022
and 2023–2024 outcomes remain closed.

The notebook saves its figures under `reports/Figs/` and the 105-month trend
table to `reports/training_monthly_lst_means.csv`. The trend figure has
season-adjusted NDVI and LST panels with 12-month HAC confidence intervals; the
raw LST monthly mean and its coverage counts are saved as a separate figure.
These trends are descriptive, not causal; season adjustment is only for this
trend exercise.

## Week 3 OLS model analysis

Run [`notebooks/week_03_ols_analysis.ipynb`](notebooks/week_03_ols_analysis.ipynb)
to select the OLS spatial form using 2022 validation, evaluate paired baseline
and NDVI models on 2023–2024 development locations, and save the OLS predictions
and model manifest. These saved outputs are used by Weeks 4, 6, and 7.

## Week 4 XGBoost comparison

After Week 3, run
[`notebooks/week_04_xgboost_comparison.ipynb`](notebooks/week_04_xgboost_comparison.ipynb)
to fit the paired XGBoost models on the same training, validation, and test
periods, compare them with OLS, and save the XGBoost manifest for the spatial
evaluations.

## Week 5 reserved-location evaluation

After Week 4, run
[`notebooks/week_05_spatial_holdout.ipynb`](notebooks/week_05_spatial_holdout.ipynb)
to evaluate the frozen XGBoost models in reserved locations during 2013–2021.
This is the earlier-period spatial test, separate from the development-area
2023–2024 evaluation.

## Week 6 robustness checks

After Weeks 3 and 4, run
[`notebooks/week_06_robustness_checks.ipynb`](notebooks/week_06_robustness_checks.ipynb)
to check seasonal/year differences, coverage sensitivity, equal-location
weighting, and a shared-time-trend sensitivity on the paired OLS predictions,
then repeat the checks for XGBoost. The XGBoost runner verifies its paired test
keys against OLS and checks the Week 4 metrics before saving separate
`week6_xgboost_*` outputs. Its elapsed-time input is a feature sensitivity, not
a linear-trend constraint. The 80% availability screen is exploratory, and
both bootstrap intervals remain provisional pending supervisor review.

## Week 7 combined test

After model specifications are frozen, run
[`notebooks/week_07_combined_test.ipynb`](notebooks/week_07_combined_test.ipynb).
It invokes the reproducible runner below, checks the Week 5 model
reproduction, and presents the combined 2023–2024 results and figures. The
runner can also be called directly:

```bash
python scripts/run_week7_combined_test.py
```

The script reconstructs XGBoost from its saved manifest, checks the
reproduction against the Week 5 results, and writes metrics, predictions,
block summaries, a manifest, and figures under `reports/spatial_test/`. The
test covers 2,213,905 paired observations from 99,092 reserved locations in 46
blocks. Confirm whether anyone previously inspected these outcomes before
describing them as a confirmatory held-out result.

## Explore a pixel

To print one pixel's location details, monthly values, and NDVI/LST extremes:

```bash
python scripts/explore_pixel.py 132028
```

Replace `132028` with a `pixel_id` from the eligible labels file or the source
locations table.

## Deliverables and interpretation

- `docs/sample_recreation_report.md` records extraction methods and validation.
- `docs/data_dictionary.csv` documents fields, row units, types, ranges,
  missingness, keys, and joins.

Eligibility is based only on the training-period NDVI values through December
2021. The later records are retained for subsequent validation and evaluation;
their values do not determine inclusion or split assignment. Monthly observations
from a pixel are repeated measures, not independent locations. Geographic blocks
do not guarantee independence, especially without an exclusion buffer.
