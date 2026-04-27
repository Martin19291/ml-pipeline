# House Price Prediction Pipeline

A machine learning pipeline that predicts house prices using the Kaggle House Prices dataset. Covers the full data science workflow: data loading, exploration, preprocessing, feature engineering, model training, and evaluation.

## Tech Stack

- Python 3.11
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- SQLite
- Jupyter Notebook

## Project Structure

```
ml-pipeline/
├── data/raw/          # raw CSV data (download separately)
├── notebooks/         # EDA Jupyter notebook
├── src/               # pipeline modules
│   ├── data_loader.py    # CSV/SQLite loading and SQL queries
│   ├── preprocessing.py  # missing values, outliers
│   ├── features.py       # feature engineering
│   ├── train.py          # model training
│   ├── evaluate.py       # metrics and comparison
│   └── visualize.py      # plotting functions
├── outputs/figures/   # generated plots
├── main.py            # run the full pipeline
└── requirements.txt
```

## Setup

1. Clone the repo and install dependencies:

```bash
git clone https://github.com/YOUR_USERNAME/ml-pipeline.git
cd ml-pipeline
pip install -r requirements.txt
```

2. Download the dataset from [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) and place `train.csv` in `data/raw/`.

3. Run the pipeline:

```bash
python main.py
```

## Pipeline Steps

1. **Data Loading** — reads CSV, stores in SQLite, runs SQL aggregation queries
2. **EDA** — Jupyter notebook with distributions, scatter plots, missing value analysis
3. **Preprocessing** — handles missing values, removes outliers
4. **Feature Engineering** — creates new features (TotalSF, HouseAge, etc.), one-hot encoding
5. **Model Training** — Linear Regression and Random Forest
6. **Evaluation** — RMSE, MAE, R2 metrics with visualizations

## Models

| Model             | RMSE     | R2    |
|-------------------|----------|-------|
| Linear Regression | ~$30,000 | ~0.87 |
| Random Forest     | ~$25,000 | ~0.90 |

*Exact values may vary slightly between runs.*

## EDA Notebook

Run the exploration notebook:

```bash
jupyter notebook notebooks/eda.ipynb
```
