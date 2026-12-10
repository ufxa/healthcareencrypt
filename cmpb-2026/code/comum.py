"""Funções comuns aos experimentos locais da CMPB (etapa 03b). Só leitura no repositório do Artigo 14.

Importa, sem alterar, o código do repositório "Artigo 14 - JBHI" (variável A14_ROOT; padrão: pasta irmã).
Ver PROTOCOLO.md.
"""
import contextlib
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
A14 = Path(os.environ.get("A14_ROOT", HERE.parents[1] / "Artigo 14 - JBHI"))
if not (A14 / "src/experiments/run_m1.py").is_file():
    raise SystemExit(f"A14_ROOT inválido: {A14}")
sys.path.insert(0, str(A14))
sys.path.insert(0, str(A14 / "scripts"))
# src.he_inference importa TenSEAL no topo; aqui só se usam funções numpy dele.
sys.modules.setdefault("tenseal", types.ModuleType("tenseal"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

import clinical_utility as cu  # noqa: E402,F401  (Platt, calibração, NB: mesmas funções da campanha)
import sensibilidade_preproc as sp  # noqa: E402
from src.experiments import run_m1  # noqa: E402
from src.experiments import run_replications as rr  # noqa: E402
from src.train_plaintext import train_one_run  # noqa: E402

# Caminhos dos dados; no pacote público, apontar para plosone-2026/cohorts/ e para a coorte eICU reconstruída.
DATA = Path(os.environ.get("PHYSIONET_CSV", A14 / "data/processed/physionet2012.csv"))
EICU = Path(os.environ.get("EICU_CSV", A14 / "data/processed/eicu_demo.csv"))
EICU_PATIENT = Path(os.environ.get("EICU_PATIENT_CSV", A14 / "data/raw/eicu_demo/patient.csv.gz"))
RES = HERE / "resultados"
DEVICE = torch.device("cpu")
CAMPAIGN_SPLIT = rr.SPLIT_SEED  # 42
SEEDS = tuple(range(42, 52))

GBDT_GRID = [(lr, leaves, iters) for lr in (0.05, 0.1) for leaves in (15, 31) for iters in (200, 500)]


# --------------------------------------------------------------------------- dados

def load_frames():
    df = pd.read_csv(DATA)
    ext = pd.read_csv(EICU)
    y_ext = ext["mortality"].values.astype(np.float32)
    ext_X = ext.drop(columns=["mortality"])
    assert list(ext_X.columns) == list(df.drop(columns=["mortality"]).columns)
    return df, ext_X, y_ext


def outer_split(df, split_seed):
    y = df["mortality"].values.astype(np.float32)
    X_df = df.drop(columns=["mortality"])
    X_tr_df, X_te_df, y_tr, y_te = train_test_split(X_df, y, test_size=0.2, random_state=split_seed, stratify=y)
    return X_df, X_tr_df, X_te_df, y_tr, y_te


def inner_val_index(y_tr, train_seed):
    """A mesma partição treino interno / validação de train_one_run e run_m1._split."""
    return train_test_split(np.arange(len(y_tr)), test_size=rr.VALIDATION_FRACTION,
                            random_state=train_seed, stratify=y_tr)


def arm_arrays(df, ext_X, split_seed, train_seed, arm):
    """Matrizes do braço ('original' ou 'isolado'): treino externo na ordem original, teste e eICU."""
    X_df, X_tr_df, X_te_df, y_tr, y_te = outer_split(df, split_seed)
    inner_idx, val_idx = inner_val_index(y_tr, train_seed)
    if arm == "original":
        high, _ = sp.high_missing_columns(X_df)
        X_train, (X_test, X_ext) = sp.preprocess_fit(X_tr_df, [X_te_df, ext_X], high)
    elif arm == "isolado":
        inner_df = X_tr_df.iloc[inner_idx]
        high, _ = sp.high_missing_columns(inner_df)
        X_inner, (X_val, X_test, X_ext) = sp.preprocess_fit(inner_df, [X_tr_df.iloc[val_idx], X_te_df, ext_X], high)
        X_train = np.empty((len(y_tr), X_inner.shape[1]), dtype=np.float32)
        X_train[inner_idx] = X_inner
        X_train[val_idx] = X_val
    else:
        raise ValueError(arm)
    raw = {"train": X_tr_df.values.astype(np.float64), "test": X_te_df.values.astype(np.float64),
           "ext": ext_X.values.astype(np.float64)}
    return {"X_train": X_train, "y_train": y_tr, "X_test": X_test, "y_test": y_te, "X_ext": X_ext,
            "val_idx": val_idx, "inner_idx": inner_idx, "high_missing": high, "raw": raw}


# --------------------------------------------------------------------------- modelos

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def relu_probs(model, X):
    # mesma conta de sp.relu_probs (versão pós-revisão), escrita aqui para rodar também com o código publicado
    return np.concatenate([rr._predict_probabilities(model, X[i:i + rr.BATCH_SIZE], sp.DEVICE)
                           for i in range(0, len(X), rr.BATCH_SIZE)]).astype(np.float64)


def poly_probs(model, X, coeffs):
    logits, max_abs = run_m1.cleartext_polynomial_logits(model, X, coeffs)
    return sigmoid(logits), float(max_abs)


@contextlib.contextmanager
def domain_bound(a):
    """Domínio [-a, a] usado pela penalidade e pela regra 'dentro do domínio' do run_m1."""
    original = run_m1._domain_bound
    run_m1._domain_bound = lambda: float(a)
    try:
        yield
    finally:
        run_m1._domain_bound = original


def m1_grid(X_train, y_train, seed, coeffs, reference_state, bound=5.0, trainer=None):
    """Grade 2x2 do run_m1 (inicialização x lambda) e seleção só na validação."""
    trainer = trainer or run_m1.train_aat
    candidates, grid = [], []
    with domain_bound(bound):
        for init in run_m1.INITS:
            for lam in run_m1.LAMBDAS:
                model, info = trainer(X_train, y_train, seed, coeffs, init, lam, reference_state, DEVICE)
                info = {k: v for k, v in info.items() if k not in ("train_wall_s", "coeffs")}
                candidates.append((model, info))
                grid.append(info)
        model, chosen, rule = run_m1.select_configuration(candidates)
    return model, {"init": chosen["init"], "lambda": chosen["lambda"], "val_auroc": chosen["val_auroc"],
                   "rule": rule}, grid


def gbdt_fit(X_train_full, y_train_full, train_seed):
    """GBDT com a grade fixa do protocolo; treino no treino interno, escolha na validação."""
    inner_idx, val_idx = inner_val_index(y_train_full, train_seed)
    X_in, y_in = X_train_full[inner_idx], y_train_full[inner_idx]
    X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]
    best, grid = None, []
    for lr, leaves, iters in GBDT_GRID:
        model = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=iters,
                                               min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
                                               random_state=train_seed)
        model.fit(X_in, y_in)
        v = float(roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
        grid.append({"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": iters, "val_auroc": v})
        if best is None or v > best[0]:
            best = (v, model, grid[-1])
    return best[1], dict(best[2]), grid


def gbdt_probs(model, X):
    return model.predict_proba(X)[:, 1].astype(np.float64)


# --------------------------------------------------------------------------- saída

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def versions():
    import sklearn
    return {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "python": sys.version.split()[0]}
