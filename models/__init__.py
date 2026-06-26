"""Phase 2 — Forecasting Intelligence Layer.

Reusable modules:
    preprocessing.py   feature engineering, scaling, sliding windows
    lstm_model.py      PyTorch LSTM forecaster
    gru_model.py       PyTorch GRU forecaster
    xgboost_model.py   XGBoost regression forecaster
    evaluation.py      MAE / RMSE / MAPE / R^2 + plots
    train.py           CLI orchestrator + best-model selection
    utils.py           device / seeding / paths
"""
