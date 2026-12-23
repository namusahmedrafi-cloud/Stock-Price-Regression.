# Stock Price Regression Prediction

**Name:** Namus Ahmed Rafi | **ID:** 23104019| **Course:** MIS444

## Project Overview

This project predicts the **next trading day's stock return (%)** using machine learning regression algorithms. The predicted return is then converted into an estimated next-day closing stock price.

The project compares multiple regression algorithms to identify which model performs best when predicting future stock movements.

The main objective is to investigate whether historical stock prices, trading volume, volatility and technical indicators can help predict next-day stock returns.

## Dataset

- Source: `stock_details_5_years.csv`
- Records: 602,962 stock observations (approximately five years, November 2018 to November 2023)
- Companies: 491
- Columns: 9
- Missing values: 0 in the original dataset
- Exact duplicate rows: 0
- Duplicate Company-Date combinations: 0
- Zero-volume observations: 331
- Target variable: `Target_Return` (next trading day's percentage return)
- Problem type: Regression
- Training data: 469,787 rows
- Testing data: 122,864 rows
- Train-test split: Chronological, approximately 80:20

## Methodology

### 1. Data Preprocessing

- Loaded and inspected the stock dataset.
- Converted the Date column into datetime format.
- Checked missing values and duplicate records.
- Removed duplicate company-date combinations and invalid closing prices.
- Sorted observations by company and date.
- Created the target variable using the next trading day's closing price.
- Created 14 technical and historical features.
- Removed rows with missing or infinite feature and target values.

### 2. Feature Engineering

The project created the following features:

- `ret_1d`: One-day stock return.
- `ret_1d_prev`: Previous day's return.
- `ret_5d`, `ret_10d`, `ret_20d`: Historical momentum.
- `ma5_ratio`, `ma20_ratio`: Distance from moving averages.
- `vol_10d`, `vol_20d`: Historical volatility.
- `volume_ratio`: Current volume compared with the 20-day average.
- `hl_range`: Daily high-low price range.
- `oc_gap`: Opening-to-closing price movement.
- `rsi_14`: Relative Strength Index.
- `dividend_paid`: Whether a dividend was paid.

### 3. Outlier Detection and Treatment

- Used boxplots and histograms to investigate extreme returns.
- Identified unusually large stock movements.
- Kept the original extreme observations because they may represent real market events.
- Applied winsorizing using the 1st and 99th percentiles of training data to reduce the influence of extreme values.
- Left the test target unchanged for realistic evaluation.

### 4. Exploratory Data Analysis (EDA)

Created visualizations to understand the dataset:

- Stock price growth comparison of Apple, Microsoft, Google, Amazon and Nvidia.
- Market-wide average daily returns and volatility.
- Histograms of important features.
- Correlation heatmap to investigate relationships between features and the target.
- Boxplot and histogram to examine outliers.

### 5. Feature Selection

Used three approaches:

- Correlation analysis to examine linear relationships with the target.
- Mutual Information to identify potentially useful nonlinear relationships.
- Correlation between features to remove redundant variables.

Reduced the original 14 features to 12 selected features.

Removed:

- `ma20_ratio`
- `vol_20d`

These were removed because they were highly correlated with other features (absolute correlation greater than 0.85).

### 6. Train-Test Split

- Used chronological splitting instead of random splitting.
- Training period: 31 December 2018 to 28 November 2022.
- Testing period: 29 November 2022 to 28 November 2023.
- This ensures the models learn from historical data and are evaluated on a later period.

### 7. Model Building

Trained five regression algorithms:

- Linear Regression
- Ridge Regression
- Decision Tree
- Random Forest
- Gradient Boosting (HistGradientBoostingRegressor)

A simple baseline model was also included. It assumes tomorrow's closing price will equal today's closing price, resulting in a predicted return of zero.

### 8. Model Optimization

- Used RandomizedSearchCV to optimize Random Forest and Gradient Boosting.
- Used TimeSeriesSplit with three chronological cross-validation folds.
- Used a 30,000-row sample of the training data to reduce computation time.
- Tested four randomly selected hyperparameter combinations for each model.
- Retrained the selected configurations using the full training dataset.

### 9. Model Evaluation

Evaluated model performance using:

- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)
- Directional Accuracy

Both price-based and return-based metrics were calculated. Return-based metrics were considered more meaningful because the actual objective is to predict stock movements.

## Model Performance on Test Data

### Return Prediction Results

| Model                     | Return RMSE |   Return R² |
| ------------------------- | ----------: | ----------: |
| Baseline                  |      1.9165 |     -0.0012 |
| Linear Regression         |      1.9174 |     -0.0021 |
| Ridge Regression          |      1.9174 |     -0.0021 |
| Decision Tree             |      1.9175 |     -0.0023 |
| Random Forest             |  **1.9156** | **-0.0002** |
| Gradient Boosting         |      1.9173 |     -0.0020 |
| Random Forest (tuned)     |      1.9158 |     -0.0005 |
| Gradient Boosting (tuned) |      1.9211 |     -0.0059 |

## Best Model: Random Forest

The original Random Forest model was selected because it achieved the lowest next-day return RMSE among the tested models.

### Best Model Performance

| Metric               |  Result |
| -------------------- | ------: |
| MAE (Price)          |  2.0936 |
| MAPE (Price)         | 1.3051% |
| MSE (Price)          | 39.0217 |
| RMSE (Price)         |  6.2467 |
| R² (Price)           |  0.9997 |
| RMSE (Return)        |  1.9156 |
| R² (Return)          | -0.0002 |
| Directional Accuracy |  51.33% |

### Why Was Random Forest Selected?

- It achieved the lowest return RMSE of 1.9156.
- It performed slightly better than the baseline RMSE of 1.9165.
- It can capture nonlinear relationships and interactions between features.
- Combining multiple decision trees helps reduce the instability of an individual tree.

**Important interpretation:** Although Random Forest was the best-performing tested model, its improvement over the baseline was extremely small. Its return R² was almost zero and slightly negative. Therefore, the model has very limited ability to predict next-day stock returns.

The high price R² of 0.9997 should not be interpreted as highly accurate stock movement prediction. Stock prices are already strongly related to their previous day's prices.

## Feature Importance

Permutation importance identified the following features as the most influential for the selected Random Forest model:

1. `vol_10d` – 10-day volatility.
2. `ma5_ratio` – Distance from the 5-day moving average.
3. `ret_1d_prev` – Previous day's return.
4. `ret_1d` – Current day's return.
5. `rsi_14` – Relative Strength Index.
6. `oc_gap` – Opening-to-closing price movement.

The results suggest that short-term volatility and recent price movements are more useful to the model than longer-term momentum or dividend information.

However, the importance values are very small, indicating limited predictive contribution.

## Business Insights

- Short-term volatility and recent price movements are the most influential features in the selected model.
- Historical stock prices alone provide limited information for predicting the next trading day's return.
- Random Forest slightly outperformed the simple baseline, but the improvement is too small to support independent trading decisions.
- The model could potentially be used as an additional stock-screening or ranking input, rather than as a standalone trading signal.
- Predicting future volatility may be a more realistic and useful business application for risk management, position sizing and setting risk limits.

## Limitations

- The dataset contains only historical stock prices, volume and dividend information.
- Financial news, company earnings, economic indicators and sector information are not included.
- The testing period covers only one year, so performance may differ under other market conditions.
- The dataset may contain survivorship bias because failed or delisted companies may be missing.
- Transaction costs, slippage and bid-ask spreads are not included in the evaluation.
- Hyperparameter tuning was limited to four randomized combinations per model using a 30,000-row sample.
- Extreme stock returns may represent corporate events or possible data issues.
- The model's improvement over the baseline is extremely small.

## Possible Improvements

- Include financial news, market indices and sector-level information.
- Add company financial fundamentals and economic indicators.
- Explore weekly return prediction instead of next-day return prediction.
- Investigate volatility prediction as an alternative target.
- Apply walk-forward validation across multiple testing periods.
- Explore classification models to predict whether a stock will move up or down.
- Include transaction costs when evaluating potential trading strategies.

## How to Run

1. Download `stock_regression_pipeline(1).ipynb`.
2. Download `stock_details_5_years(1).csv`.
3. Open Google Colab.
4. Upload the Jupyter Notebook.
5. Upload the CSV file into the Colab environment.
6. Ensure the CSV filename matches the filename used in the notebook.
7. Select Runtime > Run all.

## AI Usage
AI tools were used to assist with developing and explaining parts of the notebook code, understanding machine learning concepts, interpreting model results and preparing project documentation.
AI tools were used to assist with developing and explaining parts of the notebook code, understanding machine learning concepts, interpreting model results and preparing project documentation.
