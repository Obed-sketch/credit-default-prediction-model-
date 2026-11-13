# credit-default-prediction-model-
# To create a model where the target variable is the probability of default (instead of a binary classification), we need to reframe the problem as a regression task where the output is a continuous probability value between 0 and 1. This requires a different approach, including calibration of probabilities and using metrics suited for probabilistic outputs. Below is a step-by-step implementation:
# Key Differences from Classification:
# Target Variable: The target is now a continuous probability (e.g., historical default rates) instead of a binary label.

# Evaluation Metrics:

# Brier Score: Measures accuracy of probabilistic predictions (lower is better).

# RMSE: Root Mean Squared Error for regression.

# ROC AUC: Evaluates ranking of probabilities (thresholded at 0.5).

# Models:

# Use regression models (e.g., GradientBoostingRegressor) or calibrated classifiers (e.g., CalibratedClassifierCV).

# Calibration: Ensures predicted probabilities align with true frequencies (e.g., Platt scaling).

# This approach is useful for scenarios where the goal is to predict continuous default risk scores (e.g., PD for Basel III compliance).



---

## Files and how to run (added during code repair, Nov 2026)

```bash
pip install -r requirements.txt
```

Both scripts download the public **UCI German Credit** dataset
(`statlog/german/german.data`) at runtime, so they need an internet
connection. Each trains its models, prints evaluation metrics, saves a
`.pkl` model, and then starts a Flask prediction API on port 5000 (the
server blocks by design -- Ctrl+C to stop).

- `Credit default Prediction Model` -- binary classification (good/bad
  credit): SMOTE pipelines for logistic regression, random forest and
  XGBoost, each grid-searched, plus a time-series backtest.
  **Recommended rename:** add the `.py` extension
  (`Credit_default_Prediction_Model.py`) -- without it GitHub does not
  recognise the file as Python.
- `credit default model with Prob.py` -- the probability-of-default variant
  described at the top of this README: the target is a per-group historical
  default rate, modelled with a gradient-boosting regressor and a calibrated
  logistic regression.

Honest caveat on the probability variant: even after the repair that
computes the group default rates from the *training* rows only (they were
previously computed over the whole dataset -- target leakage), the target is
derived from `credit_history`, which remains an input feature. The headline
metrics are therefore optimistic by construction; treat them as a methods
demonstration, not as model performance on unseen data.
