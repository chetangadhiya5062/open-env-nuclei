# FeatureForge feature-engineering benchmark

`python -m training.fe_benchmark` (5-fold CV with the pipeline fitted inside each fold, then one fit on the full train file scored on the untouched holdout file).

## churn (classification)

| variant | model | features | CV roc_auc | CV log_loss | holdout roc_auc | holdout log_loss |
|---|---|---|---|---|---|---|
| minimal | hgb | 8 | 0.7221 ± 0.0083 | 0.5525 | 0.7303 | 0.5496 |
| minimal | linear | 8 | 0.7250 ± 0.0074 | 0.5496 | 0.7370 | 0.5450 |
| clean | hgb | 11 | 0.7210 ± 0.0074 | 0.5529 | 0.7315 | 0.5498 |
| clean | linear | 11 | 0.7248 ± 0.0072 | 0.5497 | 0.7365 | 0.5456 |
| standard | hgb | 38 | 0.7229 ± 0.0073 | 0.5518 | 0.7337 | 0.5488 |
| standard | linear | 38 | 0.7134 ± 0.0047 | 0.5591 | 0.7316 | 0.5504 |
| full | hgb | 93 | 0.7220 ± 0.0058 | 0.5521 | 0.7315 | 0.5499 |
| full | linear | 93 | 0.7148 ± 0.0050 | 0.5583 | 0.7324 | 0.5501 |

## housing (regression)

| variant | model | features | CV rmse | CV r2 | holdout rmse | holdout r2 |
|---|---|---|---|---|---|---|
| minimal | hgb | 6 | 5520652.2307 ± 102464.8931 | 0.8383 | 12641936.2711 | 0.1597 |
| minimal | linear | 6 | 9523965.2957 ± 168902.7505 | 0.5190 | 10476678.6749 | 0.4229 |
| clean | hgb | 7 | 9669754.4403 ± 142285.4388 | 0.5041 | 10316138.8574 | 0.4404 |
| clean | linear | 7 | 9628955.5523 ± 149820.8279 | 0.5083 | 10311935.9421 | 0.4409 |
| standard | hgb | 33 | 4417647.7590 ± 77036.6994 | 0.8964 | 12603607.9963 | 0.1648 |
| standard | linear | 33 | 5060974.8231 ± 99685.7620 | 0.8641 | 12441280.9989 | 0.1862 |
| full | hgb | 56 | 4400917.9864 ± 82656.3666 | 0.8972 | 12589204.7861 | 0.1667 |
| full | linear | 56 | 4968310.9616 ± 81870.1098 | 0.8690 | 12470734.3872 | 0.1823 |

## transactions (classification)

| variant | model | features | CV roc_auc | CV log_loss | holdout roc_auc | holdout log_loss |
|---|---|---|---|---|---|---|
| minimal | hgb | 5 | 0.6041 ± 0.0203 | 0.1070 | 0.5235 | 0.1133 |
| minimal | linear | 5 | 0.5543 ± 0.0143 | 0.1086 | 0.5282 | 0.1128 |
| clean | hgb | 3 | 0.5601 ± 0.0206 | 0.1086 | 0.5445 | 0.1127 |
| clean | linear | 3 | 0.5677 ± 0.0141 | 0.1085 | 0.5613 | 0.1124 |
| standard | hgb | 42 | 0.6994 ± 0.0104 | 0.1022 | 0.6579 | 0.1117 |
| standard | linear | 42 | 0.6944 ± 0.0145 | 0.1022 | 0.6308 | 0.1115 |
| full | hgb | 41 | 0.7051 ± 0.0121 | 0.1021 | 0.6566 | 0.1125 |
| full | linear | 41 | 0.6945 ± 0.0147 | 0.1022 | 0.6311 | 0.1115 |
