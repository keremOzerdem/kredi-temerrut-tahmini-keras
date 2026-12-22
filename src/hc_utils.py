"""Shared helpers for the Home Credit deep learning project.

Used by every notebook: project paths (works both locally and on Colab),
banking metrics (AUC, Gini, KS, PR-AUC) and the Keras model builder.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

SEED = 42


# ---------------------------------------------------------------- paths
def project_root() -> Path:
    """Colab -> Drive folder, otherwise the folder above notebooks/."""
    if "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists():
        return Path("/content/drive/MyDrive/homecredit-dl")
    here = Path.cwd()
    return here.parent if here.name == "notebooks" else here


def paths() -> dict:
    root = project_root()
    p = {
        "root": root,
        "raw": root / "data" / "raw",
        "turkey": root / "data" / "turkey",
        "processed": root / "data" / "processed",
        "models": root / "models",
        "figures": root / "reports" / "figures",
        "reports": root / "reports",
    }
    for k in ("processed", "models", "figures"):
        p[k].mkdir(parents=True, exist_ok=True)
    return p


# -------------------------------------------------------------- metrics
def ks_stat(y_true, y_score) -> float:
    """Kolmogorov-Smirnov: max distance between TPR and FPR curves."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def credit_metrics(y_true, y_score) -> dict:
    auc = roc_auc_score(y_true, y_score)
    return {
        "AUC": round(float(auc), 4),
        "Gini": round(float(2 * auc - 1), 4),
        "KS": round(ks_stat(y_true, y_score), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_score)), 4),
    }


def save_metrics(name: str, metrics: dict, path: Path) -> None:
    """Append/replace one model's metrics in a shared JSON file."""
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = metrics
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ---------------------------------------------------------- scorecard
def pd_to_score(pd_, base_score=600, base_odds=50, pdo=20):
    """Probability of default -> credit score.

    base_score points correspond to good:bad odds of base_odds,
    and every `pdo` points the odds double.
    """
    pd_ = np.clip(pd_, 1e-6, 1 - 1e-6)
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return offset + factor * np.log((1 - pd_) / pd_)


# ------------------------------------------------------ preprocessing
class TabularPrep:
    """Fit on train only, then transform any split (no leakage).

    numeric : clip to train 0.5-99.5 percentiles, signed log1p for heavy tails,
              median imputation, + missing-indicator columns (if >5% missing)
    category: 'MISSING' for NaN, train vocabulary -> 1..n, unseen -> 0
    """

    def __init__(self, num_cols, cat_cols, flag_threshold=0.05):
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)
        self.flag_threshold = flag_threshold

    def fit(self, df):
        X = df[self.num_cols].astype("float64")
        self.lo_, self.hi_ = X.quantile(0.005), X.quantile(0.995)
        Xc = X.clip(self.lo_, self.hi_, axis=1)
        skew = Xc.skew().abs()
        self.log_cols_ = [c for c in self.num_cols if skew[c] > 2 and Xc[c].nunique() > 10]
        Xc = self._log(Xc)
        self.median_ = Xc.median()
        miss = X.isna().mean()
        self.flag_cols_ = [c for c in self.num_cols if miss[c] > self.flag_threshold]
        self.vocab_ = {}
        for c in self.cat_cols:
            vals = df[c].astype("object").fillna("MISSING").value_counts().index.tolist()
            self.vocab_[c] = {v: i + 1 for i, v in enumerate(vals)}
        return self

    def _log(self, X):
        X = X.copy()
        for c in self.log_cols_:
            X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
        return X

    @property
    def num_feature_names(self):
        return self.num_cols + [f"{c}__isna" for c in self.flag_cols_]

    @property
    def cardinalities(self):
        return {c: len(v) for c, v in self.vocab_.items()}

    def transform(self, df):
        X = df[self.num_cols].astype("float64")
        flags = X[self.flag_cols_].isna().astype("float32").to_numpy()
        X = self._log(X.clip(self.lo_, self.hi_, axis=1)).fillna(self.median_)
        X_num = np.hstack([X.to_numpy(dtype="float32"), flags])
        X_cat = np.column_stack([
            df[c].astype("object").fillna("MISSING").map(self.vocab_[c]).fillna(0).astype("int32").to_numpy()
            for c in self.cat_cols
        ]) if self.cat_cols else np.zeros((len(df), 0), dtype="int32")
        return X_num, X_cat


def load_features(P):
    """features.parquet + split + column lists produced by notebook 01."""
    import pandas as pd
    df = pd.read_parquet(P["processed"] / "features.parquet")
    split = pd.read_parquet(P["processed"] / "split.parquet")["split"].to_numpy()
    cols = json.loads((P["processed"] / "columns.json").read_text())
    return df, split, cols["num_cols"], cols["cat_cols"]


# --------------------------------------------------------- keras model
def build_mlp(num_features: int,
              cat_cardinalities: dict[str, int],
              norm_layer=None,
              units=(256, 128, 64),
              dropout=0.3,
              l2=1e-5,
              emb_dim_max=16,
              learning_rate=1e-3,
              loss="binary_crossentropy",
              name="credit_mlp"):
    """Functional-API MLP with one numeric input and one input per categorical.

    numeric  -> Normalization (adapted on train) -> concat
    category -> Embedding(dim = min(emb_dim_max, (n+1)//2)) -> Flatten -> concat
    concat   -> [Dense -> BatchNorm -> ReLU -> Dropout] x len(units) -> sigmoid
    """
    import keras
    from keras import layers, regularizers

    num_in = keras.Input(shape=(num_features,), name="num")
    x_num = norm_layer(num_in) if norm_layer is not None else num_in

    cat_inputs, cat_embs = [], []
    for col, card in cat_cardinalities.items():
        inp = keras.Input(shape=(1,), name=f"cat_{col}", dtype="int32")
        dim = int(min(emb_dim_max, (card + 1) // 2))
        emb = layers.Embedding(card + 1, dim, name=f"emb_{col}")(inp)
        cat_inputs.append(inp)
        cat_embs.append(layers.Flatten()(emb))

    x = layers.Concatenate(name="concat")([x_num, *cat_embs]) if cat_embs else x_num
    for i, u in enumerate(units):
        x = layers.Dense(u, kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        x = layers.Dropout(dropout, name=f"drop_{i}")(x)
    out = layers.Dense(1, activation="sigmoid", name="pd")(x)

    model = keras.Model([num_in, *cat_inputs], out, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=loss,
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def to_inputs(X_num: np.ndarray, X_cat: np.ndarray, cat_cols: list[str]) -> dict:
    """Pack numpy arrays into the dict the multi-input model expects."""
    d = {"num": X_num.astype("float32")}
    for i, c in enumerate(cat_cols):
        d[f"cat_{c}"] = X_cat[:, i:i + 1].astype("int32")
    return d


def standard_callbacks(ckpt_path: Path, patience=5):
    import keras
    return [
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5,
                                          patience=2, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_auc", mode="max",
                                        save_best_only=True),
    ]
