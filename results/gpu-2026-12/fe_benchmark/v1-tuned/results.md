# FeatureForge feature-engineering benchmark

`python -m training.fe_benchmark` (5-fold CV with the pipeline fitted inside each fold, then one fit on the full train file scored on the untouched holdout file).

## churn (classification)

| variant | model | features | CV roc_auc | CV log_loss | holdout roc_auc | holdout log_loss |
|---|---|---|---|---|---|---|
| minimal | hgb | 8 | 0.7237 ± 0.0085 | 0.5512 | 0.7352 | 0.5473 |
| minimal | linear | 8 | 0.7250 ± 0.0074 | 0.5496 | 0.7370 | 0.5450 |
| clean | hgb | 11 | 0.7233 ± 0.0085 | 0.5515 | 0.7345 | 0.5481 |
| clean | linear | 11 | 0.7248 ± 0.0072 | 0.5497 | 0.7365 | 0.5456 |
| standard | hgb | 38 | 0.7244 ± 0.0079 | 0.5512 | 0.7368 | 0.5476 |
| standard | linear | 38 | 0.7134 ± 0.0047 | 0.5591 | 0.7316 | 0.5504 |
| full | hgb | 93 | 0.7242 ± 0.0070 | 0.5510 | 0.7362 | 0.5470 |
| full | linear | 93 | 0.7148 ± 0.0050 | 0.5583 | 0.7324 | 0.5501 |

## housing (regression)

| variant | model | features | CV rmse | CV r2 | holdout rmse | holdout r2 |
|---|---|---|---|---|---|---|
| minimal | hgb | 6 | 5524851.3216 ± 90479.9305 | 0.8381 | 12640073.1534 | 0.1599 |
| minimal | linear | 6 | 9523965.2957 ± 168902.7505 | 0.5190 | 10476678.6749 | 0.4229 |
| clean | hgb | 7 | 9646802.8807 ± 146878.5647 | 0.5065 | 10300119.6742 | 0.4422 |
| clean | linear | 7 | 9628955.5523 ± 149820.8279 | 0.5083 | 10311935.9421 | 0.4409 |
| standard | hgb | 33 | 4399669.4895 ± 85366.7736 | 0.8973 | 12558437.0145 | 0.1708 |
| standard | linear | 33 | 5060974.8231 ± 99685.7620 | 0.8641 | 12441280.9989 | 0.1862 |
| full | hgb | 56 | 4372203.3282 ± 85366.0355 | 0.8986 | 12559851.7512 | 0.1706 |
| full | linear | 56 | 4968310.9616 ± 81870.1098 | 0.8690 | 12470734.3872 | 0.1823 |

## transactions (classification)

| variant | model | features | CV roc_auc | CV log_loss | holdout roc_auc | holdout log_loss |
|---|---|---|---|---|---|---|
| minimal | hgb | 5 | 0.6137 ± 0.0195 | 0.1065 | 0.5397 | 0.1128 |
| minimal | linear | 5 | 0.5543 ± 0.0143 | 0.1086 | 0.5282 | 0.1128 |
| clean | hgb | 3 | 0.5657 ± 0.0179 | 0.1084 | 0.5320 | 0.1129 |
| clean | linear | 3 | 0.5677 ± 0.0141 | 0.1085 | 0.5613 | 0.1124 |
| standard | hgb | 42 | 0.7106 ± 0.0055 | 0.1012 | 0.6629 | 0.1096 |
| standard | linear | 42 | 0.6944 ± 0.0145 | 0.1022 | 0.6308 | 0.1115 |
| full | hgb | 41 | 0.7123 ± 0.0068 | 0.1012 | 0.6654 | 0.1098 |
| full | linear | 41 | 0.6945 ± 0.0147 | 0.1022 | 0.6311 | 0.1115 |
