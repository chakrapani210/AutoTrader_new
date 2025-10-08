# AR-ERLM Hybrid Forecaster

Autoregressive Integrated Moving Average – Ensemble Recurrent Light Gradient Boosting Machine.

This implementation provides a pragmatic version of the hybrid idea:
- Linear component: ARIMA (statsmodels) if available, otherwise a simple AR fallback
- Recurrent component: GRU-based residual model (optional; requires PyTorch)
- Ensemble component: LightGBM classifier over engineered features + AR/RNN signals
- Stacker: logistic regression that blends AR, RNN, and LightGBM outputs into final probabilities

Dependencies are optional and degrade gracefully:
- statsmodels (optional): enables true ARIMA; otherwise AR fallback is used
- torch (optional): enables RNN residual modeling; otherwise zeros are used
- lightgbm (optional): enables non-linear tree head; otherwise zeros are used

Basic usage:
- Fit with a DataFrame that includes a `target` column (float). Provide labels `y` (0/1) for the stacker.
- Call `predict_proba(df)` to get probabilities and `predict(df)` to get class decisions.

```
from algos.ar_erlm import ARErlmForecaster

model = ARErlmForecaster(target_column="target", arima_order=(1,0,0), use_rnn=True)
model.fit(df, y)
proba = model.predict_proba(df_new)
preds = model.predict(df_new)
```

This is a framework component; you can wire it into your training service similar to other classifiers.