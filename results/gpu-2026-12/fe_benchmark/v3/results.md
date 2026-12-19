# FeatureForge feature-engineering benchmark

`python -m training.fe_benchmark` (5-fold CV with the pipeline fitted inside each fold, then one fit on the full train file scored on the untouched holdout file).

## churn (classification)

| variant | model | features | CV roc_auc | CV log_loss | holdout roc_auc | holdout log_loss |
|---|---|---|---|---|---|---|
| minimal | hgb | 8 | 0.7221 ± 0.0083 | 0.5525 | 0.7303 | 0.5496 |
| minimal | linear | 8 | 0.7250 ± 0.0074 | 0.5496 | 0.7370 | 0.5450 |
| clean | hgb | 13 | 0.7221 ± 0.0074 | 0.5520 | 0.7332 | 0.5482 |
| clean | linear | 13 | 0.7249 ± 0.0069 | 0.5496 | 0.7364 | 0.5455 |
| standard | hgb | 38 | 0.7229 ± 0.0073 | 0.5518 | 0.7337 | 0.5488 |
| standard | linear | 38 | 0.7134 ± 0.0047 | 0.5591 | 0.7316 | 0.5504 |
| full | hgb | 93 | 0.7220 ± 0.0058 | 0.5521 | 0.7315 | 0.5499 |
| full | linear | 93 | 0.7148 ± 0.0050 | 0.5583 | 0.7324 | 0.5501 |

## housing (regression)

| variant | model | features | CV rmse | CV r2 | holdout rmse | holdout r2 |
|---|---|---|---|---|---|---|
| minimal | hgb | 6 | 5806255.0497 ± 116379.9416 | 0.8382 | 5758253.1978 | 0.8389 |
| minimal | linear | 6 | 10104582.2144 ± 171840.5864 | 0.5098 | 10020902.1924 | 0.5120 |
| clean | hgb | 9 | 5723677.2572 ± 133407.0205 | 0.8427 | 5695568.6456 | 0.8424 |
| clean | linear | 9 | 10064496.3048 ± 154288.0147 | 0.5137 | 10012768.3900 | 0.5128 |
| standard | hgb | 33 | 4639031.3281 ± 108433.5762 | 0.8967 | 4671917.8024 | 0.8939 |
| standard | linear | 33 | 5308550.5989 ± 146927.5341 | 0.8648 | 5277791.2455 | 0.8646 |
| full | hgb | 60 | 4622004.0889 ± 96158.1827 | 0.8975 | 4702313.1119 | 0.8925 |
| full | linear | 60 | 5200946.9248 ± 134206.7339 | 0.8702 | 5198393.8696 | 0.8687 |

## transactions (classification)

| variant | model | features | CV roc_auc | CV log_loss | holdout roc_auc | holdout log_loss |
|---|---|---|---|---|---|---|
| minimal | hgb | 5 | 0.5443 ± 0.0193 | 0.0946 | 0.5582 | 0.0982 |
| minimal | linear | 5 | 0.5324 ± 0.0179 | 0.0946 | 0.5434 | 0.0982 |
| clean | hgb | 7 | 0.5549 ± 0.0276 | 0.0946 | 0.5654 | 0.0980 |
| clean | linear | 7 | 0.5414 ± 0.0165 | 0.0945 | 0.5549 | 0.0981 |
| standard | hgb | 42 | 0.6564 ± 0.0113 | 0.0918 | 0.6667 | 0.0938 |
| standard | linear | 42 | 0.6465 ± 0.0112 | 0.0919 | 0.6545 | 0.0952 |
| full | hgb | 43 | 0.6564 ± 0.0095 | 0.0919 | 0.6660 | 0.0938 |
| full | linear | 43 | 0.6466 ± 0.0107 | 0.0919 | 0.6552 | 0.0952 |
