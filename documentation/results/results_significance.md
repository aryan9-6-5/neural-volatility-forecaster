# Significance Tests (Wilcoxon signed-rank + Diebold-Mariano, HLN-corrected)


## SPY

| Comparison (A vs B) | Seeds sig. (DM, p<0.05) | Seed-avg DM p-value | Seed-avg Wilcoxon p-value |
|---|---|---|---|
| Hybrid (HAR+LSTM) vs HAR-RV | 5/5 | 0.0000 | 0.0000 |
| Hybrid (HAR+LSTM) vs Random Walk | 5/5 | 0.0000 | 0.0000 |
| LSTM vs HAR-RV | 1/5 | 0.0005 | 0.0008 |
| LSTM vs Random Walk | 5/5 | 0.0000 | 0.0000 |
| ConvLSTM vs HAR-RV | 4/5 | 0.0000 | 0.0000 |
| Transformer vs HAR-RV | 4/5 | 0.0004 | 0.0000 |
| HAR-RV vs Random Walk | 1/1 | 0.0000 | 0.0000 |
| Hybrid (HAR+LSTM) vs Historical Mean | 0/5 | 0.2170 | 0.4320 |
| LSTM vs Historical Mean | 0/5 | 0.9975 | 0.0000 |
| ConvLSTM vs Historical Mean | 0/5 | 0.7621 | 0.0007 |
| Transformer vs Historical Mean | 0/5 | 0.8912 | 0.0067 |
| HAR-RV vs Historical Mean | 0/1 | 1.0000 | 0.0000 |
| Historical Mean vs Random Walk | 1/1 | 0.0000 | 0.0000 |

## QQQ

| Comparison (A vs B) | Seeds sig. (DM, p<0.05) | Seed-avg DM p-value | Seed-avg Wilcoxon p-value |
|---|---|---|---|
| Hybrid (HAR+LSTM) vs HAR-RV | 3/5 | 0.0073 | 0.6459 |
| Hybrid (HAR+LSTM) vs Random Walk | 5/5 | 0.0000 | 0.0000 |
| LSTM vs HAR-RV | 0/5 | 1.0000 | 0.0000 |
| LSTM vs Random Walk | 5/5 | 0.0000 | 0.0000 |
| ConvLSTM vs HAR-RV | 1/5 | 0.9995 | 0.0000 |
| Transformer vs HAR-RV | 3/5 | 0.0000 | 0.0000 |
| HAR-RV vs Random Walk | 1/1 | 0.0000 | 0.0000 |
| Hybrid (HAR+LSTM) vs Historical Mean | 0/5 | 1.0000 | 0.0000 |
| LSTM vs Historical Mean | 0/5 | 1.0000 | 0.0000 |
| ConvLSTM vs Historical Mean | 0/5 | 1.0000 | 0.0000 |
| Transformer vs Historical Mean | 0/5 | 0.9961 | 0.0000 |
| HAR-RV vs Historical Mean | 0/1 | 1.0000 | 0.0000 |
| Historical Mean vs Random Walk | 1/1 | 0.0000 | 0.0000 |

## IWM

| Comparison (A vs B) | Seeds sig. (DM, p<0.05) | Seed-avg DM p-value | Seed-avg Wilcoxon p-value |
|---|---|---|---|
| Hybrid (HAR+LSTM) vs HAR-RV | 3/5 | 0.0000 | 0.0000 |
| Hybrid (HAR+LSTM) vs Random Walk | 5/5 | 0.0000 | 0.0000 |
| LSTM vs HAR-RV | 0/5 | 1.0000 | 0.0000 |
| LSTM vs Random Walk | 5/5 | 0.0000 | 0.0000 |
| ConvLSTM vs HAR-RV | 0/5 | 1.0000 | 0.0000 |
| Transformer vs HAR-RV | 0/5 | 1.0000 | 0.0000 |
| HAR-RV vs Random Walk | 1/1 | 0.0000 | 0.0000 |
| Hybrid (HAR+LSTM) vs Historical Mean | 0/5 | 1.0000 | 0.0000 |
| LSTM vs Historical Mean | 0/5 | 1.0000 | 0.0000 |
| ConvLSTM vs Historical Mean | 0/5 | 1.0000 | 0.0000 |
| Transformer vs Historical Mean | 0/5 | 1.0000 | 0.0000 |
| HAR-RV vs Historical Mean | 0/1 | 1.0000 | 0.0000 |
| Historical Mean vs Random Walk | 1/1 | 0.0000 | 0.0000 |