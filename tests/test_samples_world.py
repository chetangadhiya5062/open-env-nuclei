"""Train and holdout samples drawn with different seeds must come from the same data-generating world.

Before this was fixed, the housing neighbourhood effects and the transactions risky-merchant set were re-drawn from
the row seed, so a model fitted on the train file met different category effects on the holdout file (housing:
CV R² 0.84 vs holdout R² 0.16).
"""

import numpy as np
import pandas as pd

from featureforge.samples import make_dataset


def _hood_means(df: pd.DataFrame) -> pd.Series:
    return df.assign(h=df["neighborhood"].str.lower(), lp=np.log(df["price"])).groupby("h")["lp"].mean()


def test_housing_neighbourhood_effects_shared_across_seeds():
    a = _hood_means(make_dataset("housing", 6000, seed=1))
    b = _hood_means(make_dataset("housing", 6000, seed=2))
    joined = pd.concat([a, b], axis=1).dropna()
    assert len(joined) >= 35
    assert joined.corr().iloc[0, 1] > 0.9


def test_transactions_merchant_popularity_shared_across_seeds():
    top_a = make_dataset("transactions", 8000, seed=1)["merchant"].value_counts().head(20).index
    top_b = make_dataset("transactions", 8000, seed=2)["merchant"].value_counts().head(20).index
    assert len(set(top_a) & set(top_b)) >= 15
