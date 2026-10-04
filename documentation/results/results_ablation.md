# Ablation: what does the smoothness/no-arbitrage loss contribute? (SPY only)

| Model | Variant | n | RMSE | AV (arbitrage) | TV (roughness) |
|---|---|---|---|---|---|
| Hybrid (HAR+LSTM) | full_loss | 5 | 0.16236 +/- 0.00174 | 14.3469% | 0.17986 |
| Hybrid (HAR+LSTM) | no_calendar | 5 | 0.16248 +/- 0.00172 | 16.2378% | 0.18582 |
| Hybrid (HAR+LSTM) | no_smoothness | 5 | 0.16214 +/- 0.00234 | 15.8528% | 0.18406 |
| ConvLSTM | full_loss | 5 | 0.16510 +/- 0.00343 | 9.1283% | 0.18857 |
| ConvLSTM | no_calendar | 5 | 0.16407 +/- 0.00151 | 8.6989% | 0.18716 |
| ConvLSTM | no_smoothness | 5 | 0.16507 +/- 0.00357 | 9.0823% | 0.18746 |