# 24MID0009 -- EcoGrid Smart Meter Energy & Consumer Intelligence Platform

## CSI3004 -- Data Science Programming \| Case Study

This repository contains the complete implementation and supporting
files for the **EcoGrid Smart Meter Energy & Consumer Intelligence
Platform** case study.

The solution implements the three analytical techniques required by the
case study:

1.  **Linear / Time-Series Regression** -- continuous hourly
    electricity-demand forecasting.
2.  **Logistic Regression** -- critical grid-stress peak-event
    probability prediction.
3.  **K-Nearest Neighbors (KNN)** -- household energy-efficiency tier
    classification into Gold, Silver, and Bronze.

The notebook also includes data cleaning, exploratory visualization, lag
and rolling-feature engineering, model evaluation, prediction outputs,
and the proposed system architecture.

------------------------------------------------------------------------

## 1. Repository Contents

  ---------------------------------------------------------------------------------------
  File                                                Description
  --------------------------------------------------- -----------------------------------
  `24MID0009_EcoGrid_Case_Study_R_Notebook.ipynb`     Main R Jupyter/Google Colab
                                                      notebook containing the complete
                                                      analysis

  `24MID0009_EcoGrid_Case_Study.R`                    R source-code version of the
                                                      notebook

  `24MID0009_Evaluation_Metrics_Summary_Report.pdf`   Evaluation metrics summary report

  `24MID0009_demand_forecast_predictions.csv`         Demand forecasting predictions

  `24MID0009_peak_strain_predictions.csv`             Logistic Regression peak-strain
                                                      predictions

  `24MID0009_knn_efficiency_predictions.csv`          KNN household-efficiency
                                                      predictions

  `24MID0009_evaluation_summary.csv`                  Consolidated evaluation metrics

  `24MID0009_system_architecture.png`                 System architecture blueprint

  `24MID0009_README.md`                               Project documentation and execution
                                                      instructions
  ---------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 2. Case Study Objectives

The implementation addresses the following tasks:

### Linear / Time-Series Regression

Predict the exact hourly electricity demand for the upcoming 24 hours
using historical demand lags and weather metrics.

### Logistic Regression

Estimate the probability that an upcoming time block will trigger a
critical grid-stress peak event.

### KNN Classification

Classify a newly onboarded household into one of three energy-efficiency
tiers:

-   Gold
-   Silver
-   Bronze

------------------------------------------------------------------------

## 3. Data Sources

The case study identifies the following required data sources:

-   Smart meter interval logs
-   Weather telemetry
-   Calendar and temporal parameters
-   Consumer account demographics

The notebook expects variables such as:

-   `timestamp`
-   `demand_kwh`
-   `temperature`
-   `humidity`
-   `wind_speed`
-   `solar_irradiance`
-   `household_id`
-   `housing_size`
-   calendar/temporal variables

------------------------------------------------------------------------

## 4. Important Note About the Current Dataset

The supplied case-study document does **not provide the official EcoGrid
dataset, numerical regional-capacity threshold, or official
Gold/Silver/Bronze household labels**.

Therefore, the notebook contains a clearly labelled **synthetic
demonstration-data mode** so that the complete workflow can be executed
and reproduced.

The current numerical results are demonstration results and should not
be presented as official EcoGrid measurements.

When official data becomes available, the notebook should be rerun with
the official dataset and the corresponding official capacity threshold
and efficiency labels.

------------------------------------------------------------------------

## 5. Software Requirements

### Option A -- Google Colab

The notebook can be executed in Google Colab using an R kernel.

Required R packages:

``` r
install.packages(c(
  "tidyverse",
  "lubridate",
  "zoo",
  "class",
  "caret",
  "pROC"
))
```

The notebook loads these packages automatically after installation.

### Option B -- Local R / RStudio

Install:

-   R
-   RStudio (optional but recommended)

Then install the required packages:

``` r
install.packages(c(
  "tidyverse",
  "lubridate",
  "zoo",
  "class",
  "caret",
  "pROC"
))
```

The `.R` source file can then be opened and executed in RStudio.

------------------------------------------------------------------------

## 6. Running the Notebook in Google Colab

1.  Open Google Colab.
2.  Upload `24MID0009_EcoGrid_Case_Study_R_Notebook.ipynb`.
3.  Select/configure an R runtime/kernel.
4.  Run the package-loading cell.
5.  Keep:

``` r
USE_REAL_DATA <- FALSE
```

when the official EcoGrid dataset is unavailable. 6. Run the notebook
cells from top to bottom. 7. The synthetic demonstration dataset will be
generated automatically. 8. The three models will be trained and
evaluated. 9. The prediction CSV files will be created in the `outputs`
directory.

------------------------------------------------------------------------

## 7. Running With the Official Dataset

When the official dataset is available:

1.  Upload the dataset to the notebook environment.
2.  Set:

``` r
USE_REAL_DATA <- TRUE
```

3.  Set the correct path:

``` r
DATA_PATH <- "ecogrid_data.csv"
```

4.  Ensure the dataset contains the required fields.
5.  Replace the demonstration capacity threshold with the official
    regional capacity threshold.
6.  Provide official Gold/Silver/Bronze efficiency labels if available.
7.  Run the complete notebook from the beginning.
8.  Use the newly generated metrics and prediction files for the final
    report.

Do not use the synthetic demonstration metrics as official results.

------------------------------------------------------------------------

## 8. Model Workflow

The overall workflow is:

``` text
Smart Meter Data
        ↓
Weather Data
        ↓
Calendar & Consumer Data
        ↓
Data Cleaning & Validation
        ↓
Feature Engineering
        ↓
Machine Learning Models
        ↓
Linear Regression
        ↓
Demand Forecast

Logistic Regression
        ↓
Peak Grid-Stress Risk

KNN Classification
        ↓
Efficiency Tier
        ↓
Prediction Results
        ↓
Operations Dashboard
        ↓
Generation Planning + Demand Response Alerts
```

------------------------------------------------------------------------

## 9. Feature Engineering

The forecasting pipeline creates historical lag and rolling features
including:

-   Lag 1
-   Lag 2
-   Lag 3
-   Lag 24
-   Lag 48
-   Lag 168
-   Rolling 24-hour mean
-   Rolling 168-hour mean

Cyclic temporal features are also created using sine and cosine
transformations for hour and day-of-week information.

------------------------------------------------------------------------

## 10. Model Evaluation

### Linear / Time-Series Regression

Evaluation metrics:

-   MAE
-   RMSE
-   R²

Demonstration results:

-   MAE = 31.9324 kWh
-   RMSE = 39.6723 kWh
-   R² = 0.8550

### Logistic Regression

Evaluation metrics:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   ROC-AUC

Demonstration results:

-   Accuracy = 0.957
-   Precision = 0.8951
-   Recall = 0.8533
-   F1-score = 0.8737
-   ROC-AUC = 0.98777

### KNN Classification

Evaluation metrics:

-   Accuracy
-   Precision
-   Recall
-   F1-score

Demonstration results:

-   Accuracy = 0.8000
-   Precision = 0.8097
-   Recall = 0.8000
-   F1-score = 0.79909

All numerical values above are based on the synthetic demonstration
workflow.

------------------------------------------------------------------------

## 11. Generated Output Files

After successful execution, the notebook creates:

### `demand_forecast_predictions.csv`

Contains:

-   Timestamp
-   Actual demand
-   Predicted demand

### `peak_strain_predictions.csv`

Contains:

-   Timestamp
-   Demand
-   Actual peak event
-   Peak probability
-   Predicted peak event

### `knn_efficiency_predictions.csv`

Contains:

-   Household ID
-   Household features
-   Actual efficiency tier
-   Predicted efficiency tier

### `evaluation_summary.csv`

Contains consolidated evaluation metrics for:

-   Linear / Time-Series Regression
-   Logistic Regression
-   KNN Classification

------------------------------------------------------------------------

## 12. Reproducibility

A fixed random seed is used:

``` r
set.seed(42)
```

This helps make the synthetic demonstration results reproducible when
the same environment and code are used.

For reproducibility:

1.  Use the same notebook.
2.  Install the required R packages.
3.  Keep `set.seed(42)`.
4.  Keep `USE_REAL_DATA <- FALSE` for the demonstration workflow.
5.  Run all cells from top to bottom.

------------------------------------------------------------------------

## 13. R Source Code

`24MID0009_EcoGrid_Case_Study.R` contains the R source-code version of
the notebook.

The source file includes:

-   Package loading
-   Data loading
-   Synthetic data generation
-   Data cleaning
-   Exploratory visualization
-   Feature engineering
-   Linear Regression
-   Logistic Regression
-   KNN Classification
-   Evaluation metrics
-   Prediction generation
-   Output-file generation
-   System architecture documentation

------------------------------------------------------------------------

## 14. Report

`24MID0009_Evaluation_Metrics_Summary_Report.pdf` contains:

-   Introduction
-   Business problem
-   Data sources
-   Data preprocessing
-   Feature engineering
-   Linear / Time-Series Regression
-   24-hour demand forecast
-   Logistic Regression
-   KNN Classification
-   Overall evaluation summary
-   System architecture
-   Output files
-   Business applications
-   Limitations
-   Conclusion
-   Submission availability

------------------------------------------------------------------------

## 15. System Architecture

The architecture connects:

**Data Sources → Data Cleaning → Feature Engineering → Three ML Models →
Prediction Results → Operations Dashboard → Generation Planning / Demand
Response Alerts**

The architecture blueprint is provided separately as:

`24MID0009_system_architecture.png`

------------------------------------------------------------------------

## 16. Submission

The complete project is provided through the GitHub repository.

The repository contains:

-   R Jupyter/Colab notebook
-   R source code
-   Evaluation metrics summary report
-   Prediction outputs
-   Evaluation summary
-   System architecture
-   README documentation

**GitHub Repository:**\
`https://github.com/srijithramesh24/24MID0009_DSP_CASESTUDY-1`

------------------------------------------------------------------------

## 17. Student Details

**Register Number:** 24MID0009\
**Course:** CSI3004 -- Data Science Programming\
**Case Study:** EcoGrid Smart Meter Energy & Consumer Intelligence
Platform

------------------------------------------------------------------------

## 18. Final Note

The current implementation is a reproducible demonstration of the
requested EcoGrid analytical workflow. Since the official EcoGrid
dataset and official classification/threshold information were not
supplied with the case study, the current numerical results are
demonstration results.

Final official results should be generated by replacing the synthetic
data and provisional labels/threshold with the corresponding official
EcoGrid information.
