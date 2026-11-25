"""Apply the development preprocessing to an external cohort (no refitting).

Replicates src/datagen/preprocessing.load_and_preprocess step by step on the
development cohort (same split, seed and estimators), keeps the fitted pieces and
applies them unchanged to an external cohort with the same 48 columns. Nothing is
fitted on the external data.
"""
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split

from src.datagen.preprocessing import MAX_MISSING_RATE


class DevelopmentPreprocessor:
    def __init__(self, dev_csv, seed=42, test_size=0.2):
        df = pd.read_csv(dev_csv)
        X_df = df.drop(columns=["mortality"])
        y = df["mortality"].values.astype(np.float32)
        self.columns = list(X_df.columns)
        miss_rate = X_df.isna().mean()
        self.high_missing = miss_rate[miss_rate > MAX_MISSING_RATE].index.tolist()
        X_tr, X_te, y_tr, y_te = train_test_split(X_df, y, test_size=test_size,
                                                  random_state=seed, stratify=y)
        self.medians = {c: X_tr[c].median() for c in self.high_missing}
        for c in self.high_missing:
            X_tr[c] = X_tr[c].fillna(self.medians[c])
            X_te[c] = X_te[c].fillna(self.medians[c])
        self.remaining = [c for c in self.columns if c not in self.high_missing]
        self.imputer = IterativeImputer(random_state=seed, max_iter=10, sample_posterior=False)
        X_tr[self.remaining] = self.imputer.fit_transform(X_tr[self.remaining])
        X_te[self.remaining] = self.imputer.transform(X_te[self.remaining])
        self.mu = X_tr.mean()
        self.sigma = X_tr.std().replace(0, 1.0)
        self.X_train = ((X_tr - self.mu) / self.sigma).clip(-1, 1).values.astype(np.float32)
        self.X_test = ((X_te - self.mu) / self.sigma).clip(-1, 1).values.astype(np.float32)
        self.y_train, self.y_test = y_tr, y_te

    def transform(self, ext_df):
        if list(ext_df.columns) != self.columns:
            raise ValueError("external cohort columns differ from the development cohort")
        X = ext_df.copy()
        for c in self.high_missing:
            X[c] = X[c].fillna(self.medians[c])
        X[self.remaining] = self.imputer.transform(X[self.remaining])
        return ((X - self.mu) / self.sigma).clip(-1, 1).values.astype(np.float32)
