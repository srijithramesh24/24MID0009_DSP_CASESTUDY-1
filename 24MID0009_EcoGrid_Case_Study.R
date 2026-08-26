# 24MID0009 - EcoGrid Smart Meter Energy & Consumer Intelligence Platform
# CSI3004 - Data Science Programming | Case Study
# Converted from the R Jupyter notebook.

# ========================================================================
# EcoGrid Smart Energy & Consumer Intelligence Platform
# **CSI3004 – Data Science Programming | Case Study**
# This R notebook implements the three techniques requested in the case study:
# 1. **Linear / Time-Series Regression** — continuous hourly demand forecasting.
# 2. **Logistic Regression** — probability of a critical grid-stress peak event.
# 3. **K-Nearest Neighbors (KNN)** — household efficiency tiering (Gold/Silver/Bronze).
# It also includes data cleaning, lag-feature engineering, evaluation metrics, prediction outputs, and the proposed system architecture.
# > **Data note:** The supplied case-study PDF describes the required data sources but does not provide an actual dataset, a numerical regional-capacity threshold, or official efficiency labels. The notebook therefore contains a clearly labelled synthetic demonstration section. Replace it with the official data before final submission.
# ========================================================================

# ========================================================================
# 1. Load Required R Packages
# ========================================================================

# ---- Code Cell 3 ----
# Run once if needed:
# install.packages(c("tidyverse", "lubridate", "zoo", "class", "caret", "pROC"))

library(tidyverse)
library(lubridate)
library(zoo)
library(class)
library(caret)
library(pROC)

set.seed(42)

output_dir <- "outputs"
if (!dir.exists(output_dir)) dir.create(output_dir)

cat("Packages loaded successfully.\n")

# ========================================================================
# 2. Load the EcoGrid Dataset
# Expected information from the case study:
# - Smart meter hourly demand (`demand_kwh`)
# - Weather: temperature, humidity, wind speed, solar irradiance
# - Calendar/temporal information
# - Consumer demographics such as housing size
# For the real dataset, the main hourly columns should include:
# `timestamp`, `demand_kwh`, `temperature`, `humidity`, `wind_speed`, `solar_irradiance`
# KNN additionally needs `household_id` and `housing_size`; official `efficiency_tier` labels should be used if supplied.
# ========================================================================

# ---- Code Cell 5 ----
USE_REAL_DATA <- FALSE
DATA_PATH <- "ecogrid_data.csv"

if (USE_REAL_DATA) {
  ecogrid <- read_csv(DATA_PATH, show_col_types = FALSE)
  cat("Official dataset loaded:", DATA_PATH, "\n")
  print(dim(ecogrid))
} else {
  cat("No official dataset selected. Synthetic demonstration data will be generated.\n")
}

# ========================================================================
# 3. Synthetic Demonstration Data
# This cell is only for testing the complete workflow when the official EcoGrid dataset is unavailable. Do not report its metrics as official results.
# ========================================================================

# ---- Code Cell 7 ----
if (!USE_REAL_DATA) {

  n_hours <- 24 * 180
  timestamp <- seq(
    as.POSIXct("2026-01-01 00:00:00"),
    by = "hour",
    length.out = n_hours
  )

  h <- hour(timestamp)
  dow <- wday(timestamp, week_start = 1) - 1
  doy <- yday(timestamp)

  temperature <- 27 +
    4 * sin(2*pi*(h-14)/24) +
    5 * sin(2*pi*doy/365) +
    rnorm(n_hours, 0, 1.2)

  humidity <- pmin(pmax(
    72 - 0.7*(temperature-27) + rnorm(n_hours, 0, 4), 25), 98)

  wind_speed <- pmax(rnorm(n_hours, 12, 4), 0)

  solar_irradiance <- pmax(
    0, 850*sin(pi*(h-6)/12)
  ) + rnorm(n_hours, 0, 25)
  solar_irradiance <- pmax(solar_irradiance, 0)

  workday <- as.numeric(dow < 5)
  morning_peak <- exp(-((h-8)/2.5)^2)
  evening_peak <- exp(-((h-19)/3)^2)

  demand_kwh <- 520 +
    80*workday +
    145*morning_peak +
    220*evening_peak +
    7.5*pmax(temperature-24, 0) -
    0.08*solar_irradiance +
    0.4*humidity +
    rnorm(n_hours, 0, 35)

  demand_kwh <- pmax(demand_kwh, 50)

  set.seed(43)

  ecogrid <- tibble(
    timestamp = timestamp,
    demand_kwh = demand_kwh,
    temperature = temperature,
    humidity = humidity,
    wind_speed = wind_speed,
    solar_irradiance = solar_irradiance,
    is_holiday = 0,
    household_id = paste0("H", sprintf("%04d",
                                        sample(1:300, n_hours, replace=TRUE))),
    housing_size = sample(c(60,80,100,120,150,180),
                          n_hours, replace=TRUE)
  )
}

glimpse(ecogrid)

# ========================================================================
# 4. Data Cleaning
# ========================================================================

# ---- Code Cell 9 ----
ecogrid <- ecogrid %>%
  mutate(
    timestamp = as.POSIXct(timestamp),
    demand_kwh = as.numeric(demand_kwh),
    temperature = as.numeric(temperature),
    humidity = as.numeric(humidity),
    wind_speed = as.numeric(wind_speed),
    solar_irradiance = as.numeric(solar_irradiance)
  ) %>%
  arrange(timestamp) %>%
  distinct(timestamp, .keep_all=TRUE)

numeric_cols <- c(
  "demand_kwh", "temperature", "humidity",
  "wind_speed", "solar_irradiance"
)

for (col in numeric_cols) {
  x <- ecogrid[[col]]
  if (anyNA(x)) {
    ecogrid[[col]] <- na.approx(x, na.rm=FALSE, rule=2)
  }
}

if (!"is_holiday" %in% names(ecogrid)) ecogrid$is_holiday <- 0
ecogrid$is_holiday <- replace_na(as.numeric(ecogrid$is_holiday), 0)

cat("Rows:", nrow(ecogrid), "\n")
summary(ecogrid[, numeric_cols])

# ========================================================================
# 5. Exploratory Data Visualization
# ========================================================================

# ---- Code Cell 11 ----
ggplot(ecogrid, aes(timestamp, demand_kwh)) +
  geom_line() +
  labs(title="Hourly Electricity Demand",
       x="Timestamp", y="Demand (kWh)") +
  theme_minimal()

ggplot(ecogrid, aes(temperature, demand_kwh)) +
  geom_point(alpha=0.25) +
  labs(title="Temperature vs Electricity Demand",
       x="Temperature", y="Demand (kWh)") +
  theme_minimal()

# ========================================================================
# 6. Lag Feature Engineering
# Historical lags required for the forecasting pipeline:
# - 1, 2, 3 hours
# - 24 hours
# - 48 hours
# - 168 hours (one week)
# Rolling 24-hour and 168-hour demand means and cyclic temporal features are also created.
# ========================================================================

# ---- Code Cell 13 ----
ecogrid <- ecogrid %>%
  mutate(
    hour = hour(timestamp),
    day_of_week = wday(timestamp, week_start=1) - 1,
    month = month(timestamp),
    is_weekend = as.numeric(day_of_week >= 5),

    hour_sin = sin(2*pi*hour/24),
    hour_cos = cos(2*pi*hour/24),
    dow_sin = sin(2*pi*day_of_week/7),
    dow_cos = cos(2*pi*day_of_week/7),

    lag_1 = lag(demand_kwh, 1),
    lag_2 = lag(demand_kwh, 2),
    lag_3 = lag(demand_kwh, 3),
    lag_24 = lag(demand_kwh, 24),
    lag_48 = lag(demand_kwh, 48),
    lag_168 = lag(demand_kwh, 168),

    rolling_24 = lag(rollmean(demand_kwh, 24, fill=NA, align="right")),
    rolling_168 = lag(rollmean(demand_kwh, 168, fill=NA, align="right"))
  )

head(ecogrid, 10)

# ========================================================================
# 7. Model 1 — Linear / Time-Series Regression
# **Business task:** Predict the continuous electricity demand for the upcoming 24 hours using historical lags and weather metrics.
# **Evaluation metrics:** MAE, RMSE, and R².
# A chronological 80/20 split is used.
# ========================================================================

# ---- Code Cell 15 ----
reg_features <- c(
  "temperature","humidity","wind_speed","solar_irradiance",
  "hour_sin","hour_cos","dow_sin","dow_cos",
  "is_weekend","is_holiday",
  "lag_1","lag_2","lag_3","lag_24","lag_48","lag_168",
  "rolling_24","rolling_168"
)

reg_data <- ecogrid %>%
  drop_na(all_of(c(reg_features, "demand_kwh")))

split_reg <- floor(0.80*nrow(reg_data))
train_reg <- reg_data[1:split_reg,]
test_reg <- reg_data[(split_reg+1):nrow(reg_data),]

reg_formula <- as.formula(
  paste("demand_kwh ~", paste(reg_features, collapse=" + "))
)

linear_model <- lm(reg_formula, data=train_reg)
reg_pred <- predict(linear_model, newdata=test_reg)

mae_reg <- mean(abs(test_reg$demand_kwh-reg_pred))
rmse_reg <- sqrt(mean((test_reg$demand_kwh-reg_pred)^2))
r2_reg <- 1 - sum((test_reg$demand_kwh-reg_pred)^2) /
  sum((test_reg$demand_kwh-mean(test_reg$demand_kwh))^2)

regression_results <- tibble(
  Metric=c("MAE (kWh)","RMSE (kWh)","R-squared"),
  Value=c(mae_reg,rmse_reg,r2_reg)
)

summary(linear_model)
regression_results

# ---- Code Cell 16 ----
regression_predictions <- test_reg %>%
  select(timestamp,demand_kwh) %>%
  mutate(predicted_demand_kwh=reg_pred)

ggplot(tail(regression_predictions,200), aes(timestamp)) +
  geom_line(aes(y=demand_kwh, linetype="Actual")) +
  geom_line(aes(y=predicted_demand_kwh, linetype="Predicted")) +
  labs(title="Actual vs Predicted Electricity Demand",
       x="Timestamp", y="Demand (kWh)", linetype="Series") +
  theme_minimal()

write_csv(regression_predictions,
          file.path(output_dir,"demand_forecast_predictions.csv"))

# ========================================================================
# 8. 24-Hour Demand Forecast Output
# The case study asks for the upcoming 24 hours. This demonstration displays 24 forecast rows from the chronological test period.
# For the official dataset, this should be replaced by a genuine future 24-hour prediction using available future weather information and historical lag values.
# ========================================================================

# ---- Code Cell 18 ----
forecast_24h <- tail(regression_predictions,24)
forecast_24h

# ========================================================================
# 9. Model 2 — Logistic Regression for Peak Grid Strain
# **Business task:** estimate the probability that an upcoming time block will exceed the regional capacity threshold and trigger a critical grid-stress event.
# The case-study PDF does not specify a numerical threshold, so the value below is only a configurable demonstration value.
# ========================================================================

# ---- Code Cell 20 ----

if (!USE_REAL_DATA) {
  CAPACITY_THRESHOLD <- quantile(ecogrid$demand_kwh, 0.80)
} else {
  CAPACITY_THRESHOLD <- 1000
  # Replace 1000 with the official regional capacity threshold.
}

cat("Capacity threshold:", round(CAPACITY_THRESHOLD, 2), "kWh\n")

peak_features <- c(
  "temperature",
  "humidity",
  "wind_speed",
  "solar_irradiance",
  "hour_sin",
  "hour_cos",
  "dow_sin",
  "dow_cos",
  "is_weekend",
  "is_holiday",
  "lag_1",
  "lag_24",
  "rolling_24"
)

peak_data <- ecogrid %>%
  drop_na(all_of(c(peak_features, "demand_kwh"))) %>%
  mutate(
    peak_event = as.numeric(demand_kwh > CAPACITY_THRESHOLD)
  )

cat("\nOverall peak-event distribution:\n")
print(table(peak_data$peak_event))

# Chronological 80/20 split
split_peak <- floor(0.80 * nrow(peak_data))

train_peak <- peak_data[1:split_peak, ]
test_peak <- peak_data[(split_peak + 1):nrow(peak_data), ]

cat("\nTraining distribution:\n")
print(table(train_peak$peak_event))

cat("\nTesting distribution:\n")
print(table(test_peak$peak_event))

# Scale numeric predictors to improve logistic convergence
train_peak_scaled <- train_peak
test_peak_scaled <- test_peak

for (feature in peak_features) {
  center_value <- mean(train_peak[[feature]], na.rm = TRUE)
  scale_value <- sd(train_peak[[feature]], na.rm = TRUE)

  if (is.na(scale_value) || scale_value == 0) {
    scale_value <- 1
  }

  train_peak_scaled[[feature]] <-
    (train_peak[[feature]] - center_value) / scale_value

  test_peak_scaled[[feature]] <-
    (test_peak[[feature]] - center_value) / scale_value
}

log_formula <- as.formula(
  paste(
    "peak_event ~",
    paste(peak_features, collapse = " + ")
  )
)

logistic_model <- glm(
  log_formula,
  data = train_peak_scaled,
  family = binomial(link = "logit"),
  control = glm.control(maxit = 100)
)

peak_probability <- predict(
  logistic_model,
  newdata = test_peak_scaled,
  type = "response"
)

peak_prediction <- ifelse(
  peak_probability >= 0.5,
  1,
  0
)

actual_peak <- test_peak_scaled$peak_event

# Basic classification metrics
TP <- sum(actual_peak == 1 & peak_prediction == 1)
TN <- sum(actual_peak == 0 & peak_prediction == 0)
FP <- sum(actual_peak == 0 & peak_prediction == 1)
FN <- sum(actual_peak == 1 & peak_prediction == 0)

accuracy_log <- (TP + TN) / (TP + TN + FP + FN)

precision_log <- ifelse(
  TP + FP == 0,
  0,
  TP / (TP + FP)
)

recall_log <- ifelse(
  TP + FN == 0,
  0,
  TP / (TP + FN)
)

f1_log <- ifelse(
  precision_log + recall_log == 0,
  0,
  2 * precision_log * recall_log /
    (precision_log + recall_log)
)

# ROC-AUC only when both classes exist in the test set
if (length(unique(actual_peak)) == 2) {

  roc_obj <- roc(
    actual_peak,
    peak_probability,
    quiet = TRUE
  )

  auc_log <- as.numeric(auc(roc_obj))

} else {

  auc_log <- NA

  cat(
    "\nROC-AUC cannot be calculated because the test set",
    "contains only one class.\n"
  )
}

logistic_results <- tibble(
  Metric = c(
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC"
  ),
  Value = c(
    accuracy_log,
    precision_log,
    recall_log,
    f1_log,
    auc_log
  )
)

cat("\nLogistic Regression Evaluation:\n")
print(logistic_results)

# ---- Code Cell 21 ----
split_peak <- floor(0.80*nrow(peak_data))
train_peak <- peak_data[1:split_peak,]
test_peak <- peak_data[(split_peak+1):nrow(peak_data),]

log_formula <- as.formula(
  paste("peak_event ~", paste(peak_features, collapse=" + "))
)

logistic_model <- glm(
  log_formula, data=train_peak, family=binomial
)

peak_probability <- predict(
  logistic_model, newdata=test_peak, type="response"
)

peak_prediction <- ifelse(peak_probability >= 0.5,1,0)
actual_peak <- test_peak$peak_event

accuracy_log <- mean(peak_prediction==actual_peak)

cm_log <- confusionMatrix(
  factor(peak_prediction, levels=c(0,1)),
  factor(actual_peak, levels=c(0,1)),
  positive="1"
)

precision_log <- cm_log$byClass["Pos Pred Value"]
recall_log <- cm_log$byClass["Sensitivity"]
f1_log <- 2*precision_log*recall_log/(precision_log+recall_log)

roc_obj <- roc(actual_peak,peak_probability,quiet=TRUE)
auc_log <- as.numeric(auc(roc_obj))

logistic_results <- tibble(
  Metric=c("Accuracy","Precision","Recall","F1-score","ROC-AUC"),
  Value=c(accuracy_log,precision_log,recall_log,f1_log,auc_log)
)

summary(logistic_model)
logistic_results

# ---- Code Cell 22 ----
confusion_matrix_log <- matrix(
  c(TN, FP, FN, TP),
  nrow = 2,
  byrow = TRUE
)

rownames(confusion_matrix_log) <- c(
  "Actual 0",
  "Actual 1"
)

colnames(confusion_matrix_log) <- c(
  "Predicted 0",
  "Predicted 1"
)

confusion_matrix_log

peak_predictions <- test_peak %>%
  select(timestamp, demand_kwh) %>%
  mutate(
    actual_peak_event = actual_peak,
    peak_probability = peak_probability,
    predicted_peak_event = peak_prediction
  )

write_csv(
  peak_predictions,
  file.path(output_dir, "peak_strain_predictions.csv")
)

head(peak_predictions, 20)

# ========================================================================
# 10. Model 3 — K-Nearest Neighbors (KNN)
# **Business task:** classify a newly onboarded household into **Gold, Silver, or Bronze** based on feature distances and energy behaviour relative to peer households.
# The PDF does not provide official household efficiency labels. For demonstration only, provisional labels are derived from terciles of normalized consumption:
# **normalized consumption = mean household demand / housing size**
# Official labels should replace this rule if they are supplied.
# ========================================================================

# ---- Code Cell 24 ----
household_data <- ecogrid %>%
  filter(!is.na(household_id),
         !is.na(housing_size),
         housing_size > 0) %>%
  group_by(household_id) %>%
  summarise(
    mean_demand_kwh=mean(demand_kwh,na.rm=TRUE),
    peak_demand_kwh=max(demand_kwh,na.rm=TRUE),
    housing_size=first(housing_size),
    temperature=mean(temperature,na.rm=TRUE),
    humidity=mean(humidity,na.rm=TRUE),
    wind_speed=mean(wind_speed,na.rm=TRUE),
    solar_irradiance=mean(solar_irradiance,na.rm=TRUE),
    .groups="drop"
  ) %>%
  mutate(
    normalized_consumption=mean_demand_kwh/housing_size
  )

q1 <- quantile(household_data$normalized_consumption,1/3)
q2 <- quantile(household_data$normalized_consumption,2/3)

household_data <- household_data %>%
  mutate(
    efficiency_tier=case_when(
      normalized_consumption <= q1 ~ "Gold",
      normalized_consumption <= q2 ~ "Silver",
      TRUE ~ "Bronze"
    ),
    efficiency_tier=factor(
      efficiency_tier,
      levels=c("Gold","Silver","Bronze")
    )
  )

table(household_data$efficiency_tier)

# ---- Code Cell 25 ----
knn_features <- c(
  "housing_size","mean_demand_kwh","peak_demand_kwh",
  "temperature","humidity","wind_speed","solar_irradiance"
)

knn_data <- household_data %>%
  drop_na(all_of(c(knn_features,"efficiency_tier")))

set.seed(42)

train_idx <- createDataPartition(
  knn_data$efficiency_tier,
  p=0.80,
  list=FALSE
)

train_knn <- knn_data[train_idx,]
test_knn <- knn_data[-train_idx,]

x_train <- scale(train_knn[,knn_features])
x_test <- scale(
  test_knn[,knn_features],
  center=attr(x_train,"scaled:center"),
  scale=attr(x_train,"scaled:scale")
)

K <- 5

knn_prediction <- knn(
  train=x_train,
  test=x_test,
  cl=train_knn$efficiency_tier,
  k=K
)

knn_cm <- confusionMatrix(
  knn_prediction,
  test_knn$efficiency_tier
)

knn_accuracy <- as.numeric(knn_cm$overall["Accuracy"])
knn_precision <- mean(knn_cm$byClass[,"Pos Pred Value"],na.rm=TRUE)
knn_recall <- mean(knn_cm$byClass[,"Sensitivity"],na.rm=TRUE)
knn_f1 <- mean(
  2*knn_cm$byClass[,"Pos Pred Value"]*
    knn_cm$byClass[,"Sensitivity"]/
    (knn_cm$byClass[,"Pos Pred Value"]+
       knn_cm$byClass[,"Sensitivity"]),
  na.rm=TRUE
)

knn_results <- tibble(
  Metric=c("Accuracy","Mean Precision","Mean Recall","Mean F1-score"),
  Value=c(knn_accuracy,knn_precision,knn_recall,knn_f1)
)

knn_results

# ---- Code Cell 26 ----
knn_cm

knn_predictions <- test_knn %>%
  select(household_id,all_of(knn_features)) %>%
  mutate(
    actual_tier=test_knn$efficiency_tier,
    predicted_tier=knn_prediction
  )

write_csv(knn_predictions,
          file.path(output_dir,"knn_efficiency_predictions.csv"))

head(knn_predictions,20)

# ========================================================================
# 11. Evaluation Metrics Summary
# This is the consolidated evaluation table for the three required techniques. The numerical values will be generated after running the notebook with the official dataset.
# ========================================================================

# ---- Code Cell 28 ----
evaluation_summary <- tibble(
  Model=c(
    "Linear / Time-Series Regression",
    "Logistic Regression",
    "KNN Classification"
  ),
  Metric_1=c(
    paste0("MAE = ",round(mae_reg,4)),
    paste0("Accuracy = ",round(accuracy_log,4)),
    paste0("Accuracy = ",round(knn_accuracy,4))
  ),
  Metric_2=c(
    paste0("RMSE = ",round(rmse_reg,4)),
    paste0("Precision = ",round(precision_log,4)),
    paste0("Precision = ",round(knn_precision,4))
  ),
  Metric_3=c(
    paste0("R² = ",round(r2_reg,4)),
    paste0("Recall = ",round(recall_log,4)),
    paste0("Recall = ",round(knn_recall,4))
  ),
  Metric_4=c(
    "",
    paste0("F1 = ",round(f1_log,4)),
    paste0("F1 = ",round(knn_f1,4))
  )
)

evaluation_summary

write_csv(
  evaluation_summary,
  file.path(output_dir,"evaluation_summary.csv")
)

# ========================================================================
# 12. System Architecture Blueprint
# ```text
# Smart Meter Logs ─────┐
# Weather Telemetry ────┤
# Calendar / Temporal ──┤
# Consumer Demographics ┘
# |
# v
# Data Ingestion
# |
# v
# Data Cleaning & Validation
# |
# v
# Feature Engineering
# (lags + rolling + weather
# + temporal data)
# |
# +----+---------+
# |      |       |
# v      v       v
# Linear  Logistic  KNN
# Regression Regression Classifier
# |      |       |
# v      v       v
# Demand   Peak    Efficiency
# Forecast Probability Tier
# +------+-------+
# |
# v
# Prediction API / Store
# |
# v
# Operations Dashboard
# |
# +-----+------+
# |            |
# v            v
# Generation      Demand Response
# Dispatch        Alerts
# Planning
# ```
# This blueprint demonstrates how grid operators can access predictions through an operations dashboard.
# ========================================================================

# ========================================================================
# 13. Output Files
# The notebook creates:
# - `demand_forecast_predictions.csv`
# - `peak_strain_predictions.csv`
# - `knn_efficiency_predictions.csv`
# - `evaluation_summary.csv`
# These support the evaluation summary report required by the case study.
# ========================================================================

# ---- Code Cell 31 ----
cat("Generated files:\n")
print(list.files(output_dir))
cat("\nEcoGrid R analysis completed.\n")
