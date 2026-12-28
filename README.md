# Student At-Risk Early Warning System

Predicting students at risk of course failure early enough to intervene, using only the first 210 days of multi-table student activity data.

## Approach
- Engineered **50 features** from 19,095 model records: click activity in 7/14/28/56-day windows, active days, recency, and submission counts/rates/delays
- **Student-level** train/validation/test split to prevent data leakage
- Preprocessing (imputation, one-hot encoding, scaling) fitted on training data only, inside pipelines
- Compared Logistic Regression, Decision Tree, and Random Forest

## Results
Selected model: Random Forest (depth 10, threshold 0.43 tuned on validation)

| Metric | Score |
|---|---|
| Test accuracy | **88.08%** |
| F1 | **80.10%** |
| Precision | 88.50% |
| Balanced accuracy | 84.26% |
| Majority baseline | 67.21% |

## Notebooks
1. `01-understanding.ipynb` — data understanding
2. `02-eda.ipynb` — exploratory data analysis
3. `03-preprocessing-feature-engineering.ipynb` — preprocessing and feature engineering
4. `04-experiments.ipynb` — model experiments
5. `05-best-model.ipynb` — final selected model

## Tech stack
Python, pandas, NumPy, machine learning classification
