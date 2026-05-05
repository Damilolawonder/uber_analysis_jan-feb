# Uber Trip Demand Analysis & Prediction

A machine learning project that analyses Uber trip patterns in New York City (January-February 2015) and builds a **Random Forest Regression** model to predict daily trip demand per dispatching base.

## Project Overview

This notebook walks through a complete data science pipeline from raw CSV ingestion to a trained predictive model using real-world Uber FOIL (Freedom of Information Law) data. The goal is to understand what drives trip volume and build a model that can accurately forecast demand.

## Dataset

| Attribute | Details |
|---|---|
| **File** | `Uber-Jan-Feb-FOIL.csv` |
| **Period** | January - February 2015 |
| **Columns** | `dispatching_base_number`, `date`, `active_vehicles`, `trips` |
| **Granularity** | Daily trip counts per dispatching base |

> **Source:** NYC Taxi & Limousine Commission (TLC) FOIL request data.

## Notebook Structure

The analysis is broken into 9 sequential tasks:

| Task | Description |
|---|---|
| **Task 1** | Import libraries (pandas, numpy, matplotlib, seaborn, scikit-learn) |
| **Task 2** | Load the dataset and inspect its structure |
| **Task 3** | Data preprocessing: parse dates, extract time features, check for nulls |
| **Task 4** | Exploratory Data Analysis (EDA): trip patterns by day, month, date, and base |
| **Task 4b** | Correlation analysis: active vehicles vs. trips, feature heatmap |
| **Task 5** | Feature engineering: one-hot encode dispatching base, define X and y |
| **Task 6** | Model building: train/test split (70/30), fit Random Forest Regressor |
| **Task 7** | Model evaluation: MSE, RMSE, and R² score |
| **Task 8** | Visualise results: actual vs. predicted, feature importance |
| **Task 9** | Residual analysis: check for random, unbiased errors |

## Tech Stack

- **Python 3**
- **pandas**: data loading and manipulation
- **numpy**: numerical operations
- **matplotlib / seaborn**: visualisation
- **scikit-learn**: machine learning (Random Forest, train/test split, metrics)

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/uber-trip-analysis.git
cd uber-trip-analysis
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 3. Add the dataset

Place the `Uber-Jan-Feb-FOIL.csv` file in the project root directory.  
Update the `file_path` variable in **Task 2** if your file is stored elsewhere:

```python
file_path = 'Uber-Jan-Feb-FOIL.csv'
```

### 4. Run the notebook

```bash
jupyter notebook uber_trip_analysis.ipynb
```

## Key Findings

- **Trip volume grows from January to February**, suggesting increasing adoption of the platform.
- **Weekday demand is higher than weekends**, with a mid-week peak.
- **Active vehicles is the strongest predictor** of trip volume, showing a clear positive linear relationship.
- **Dispatching base B02617** consistently handles the highest trip volumes.

## Model Performance

| Metric | Value |
|---|---|
| Algorithm | Random Forest Regressor (100 trees) |
| Train / Test split | 70% / 30% |
| R² Score | >= 0.95 (Excellent fit) |
| Top Predictor | Active Vehicles |

The residual distribution is approximately centred at zero with no systematic bias, indicating a well-fitted model.

## Output Files

The notebook saves the following charts automatically:

| File | Description |
|---|---|
| `eda_overview.png` | 4-panel EDA summary (trips by day, month, date trend, base) |
| `vehicles_vs_trips.png` | Scatter plot and correlation heatmap |
| `model_results.png` | Actual vs. predicted and feature importance |
| `residual_analysis.png` | Residuals vs. predicted and residual distribution |

## License

This project is for educational and analytical purposes. The underlying dataset is public FOIL data released by the NYC TLC.
