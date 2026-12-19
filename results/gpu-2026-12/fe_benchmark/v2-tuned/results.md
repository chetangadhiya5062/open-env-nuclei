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
| minimal | hgb | 6 | 5826059.3974 ± 108530.3085 | 0.8370 | 5739656.4971 | 0.8399 |
| minimal | linear | 6 | 10104582.2144 ± 171840.5864 | 0.5098 | 10020902.1924 | 0.5120 |
| clean | hgb | 7 | 10206722.5367 ± 195864.4966 | 0.4999 | 10131248.7924 | 0.5012 |
| clean | linear | 7 | 10168313.1804 ± 191853.5298 | 0.5037 | 10083492.5650 | 0.5059 |
| standard | hgb | 33 | 4611565.3076 ± 100949.7687 | 0.8980 | 4660959.4648 | 0.8944 |
| standard | linear | 33 | 5308550.5989 ± 146927.5341 | 0.8648 | 5277791.2455 | 0.8646 |
| full | hgb | 60 | 4604989.6245 ± 104388.7895 | 0.8982 | 4678772.6736 | 0.8936 |
| full | linear | 60 | 5200946.9248 ± 134206.7339 | 0.8702 | 5198393.8696 | 0.8687 |

## transactions (classification)

| variant | model | features | CV roc_auc | CV log_loss | holdout roc_auc | holdout log_loss |
|---|---|---|---|---|---|---|
| minimal | hgb | 5 | 0.5572 ± 0.0214 | 0.0945 | 0.5734 | 0.0979 |
| minimal | linear | 5 | 0.5324 ± 0.0179 | 0.0946 | 0.5434 | 0.0982 |
| clean | hgb | 3 | 0.5548 ± 0.0173 | 0.0945 | 0.5645 | 0.0979 |
| clean | linear | 3 | 0.5633 ± 0.0220 | 0.0944 | 0.5721 | 0.0980 |
| standard | hgb | 42 | 0.6601 ± 0.0115 | 0.0914 | 0.6736 | 0.0936 |
| standard | linear | 42 | 0.6465 ± 0.0112 | 0.0919 | 0.6545 | 0.0952 |
| full | hgb | 43 | 0.6604 ± 0.0108 | 0.0914 | 0.6805 | 0.0935 |
| full | linear | 43 | 0.6466 ± 0.0107 | 0.0919 | 0.6552 | 0.0952 |
