"""MLP (scikit-learn, treino epoca a epoca) e metricas."""
from __future__ import annotations

import copy
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, precision_recall_curve,
                             precision_recall_fscore_support, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.neural_network import MLPClassifier, MLPRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def random_oversample(X, y, seed=42):
    """Sobreamostragem aleatoria das classes minoritarias (SOMENTE no treino)."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max()
    idx = [rng.choice(np.where(y == c)[0], size=target, replace=True) if n < target else np.where(y == c)[0]
           for c, n in zip(classes, counts)]
    idx = rng.permutation(np.concatenate(idx))
    return X[idx], y[idx]


class MLPTrainer:
    """Treina MLP epoca a epoca (partial_fit) para registrar loss/metrica de treino e validacao.

    task: 'clf' | 'reg'. patience=None -> sem early stopping (usa a ultima epoca).
    Loss registrada: log-loss (clf) / MSE (reg), SEM o termo L2, para ser comparavel entre configuracoes.
    """

    def __init__(self, task, hidden=(64, 32), activation="relu", solver="adam", lr=1e-3, alpha=0.0,
                 batch_size=64, max_epochs=60, patience=None, momentum=0.9, seed=42, oversample=False):
        self.task, self.hidden, self.activation, self.solver = task, tuple(hidden), activation, solver
        self.lr, self.alpha, self.batch_size, self.max_epochs = lr, alpha, batch_size, max_epochs
        self.patience, self.momentum, self.seed, self.oversample = patience, momentum, seed, oversample

    def _new(self, n):
        kw = dict(hidden_layer_sizes=self.hidden, activation=self.activation, solver=self.solver,
                  learning_rate_init=self.lr, alpha=self.alpha, batch_size=int(min(self.batch_size, n)),
                  random_state=self.seed, shuffle=True, max_iter=1)
        if self.solver == "sgd":
            kw.update(momentum=self.momentum, nesterovs_momentum=True)
        return MLPClassifier(**kw) if self.task == "clf" else MLPRegressor(**kw)

    def _eval(self, X, y):
        if self.task == "clf":
            p = self.model.predict_proba(X)
            loss = log_loss(y, p, labels=self.classes_)
            return loss, f1_score(y, self.classes_[p.argmax(1)], average="macro")
        pr = self.model.predict(X)
        mse = mean_squared_error(y, pr)
        return mse, float(np.sqrt(mse))

    def fit(self, Xtr, ytr, Xva, yva):
        t0 = time.time()
        X0, y0 = Xtr, ytr
        if self.oversample and self.task == "clf":
            Xtr, ytr = random_oversample(Xtr, ytr, self.seed)
        self.classes_ = np.unique(ytr) if self.task == "clf" else None
        self.model = self._new(len(Xtr))
        self.metric_name = "f1_macro" if self.task == "clf" else "rmse"
        h = {"train_loss": [], "val_loss": [], "train_metric": [], "val_metric": []}
        best, best_ep, best_state, bad = np.inf, 0, None, 0
        for ep in range(self.max_epochs):
            if self.task == "clf":
                self.model.partial_fit(Xtr, ytr, classes=self.classes_)
            else:
                self.model.partial_fit(Xtr, ytr)
            tl, tm = self._eval(X0, y0)
            vl, vm = self._eval(Xva, yva)
            for k, v in zip(h, (tl, vl, tm, vm)):
                h[k].append(float(v))
            if vl < best - 1e-6:
                best, best_ep, bad = vl, ep, 0
                if self.patience:
                    best_state = (copy.deepcopy(self.model.coefs_), copy.deepcopy(self.model.intercepts_))
            else:
                bad += 1
                if self.patience and bad >= self.patience:
                    break
        if self.patience and best_state is not None:
            self.model.coefs_, self.model.intercepts_ = best_state
        self.history = h
        self.best_epoch = best_ep + 1
        self.n_epochs = len(h["val_loss"])
        self.fit_time = time.time() - t0
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        p = self.model.predict(X)
        return np.clip(p, 0, None) if self.task == "reg" else p


# ------------------------------- metricas ---------------------------------
def best_threshold(y, p):
    """Limiar que maximiza F1 da classe positiva NA VALIDACAO."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])]) if len(thr) else 0.5


def binary_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    out = {"threshold": float(thr), "accuracy": accuracy_score(y, pred),
           "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0), "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
           "positive_rate_true": float(np.mean(y)), "majority_baseline_accuracy": float(max(np.mean(y), 1 - np.mean(y)))}
    try:
        out["roc_auc"] = roc_auc_score(y, p)
        out["pr_auc"] = average_precision_score(y, p)
    except ValueError:
        out["roc_auc"] = out["pr_auc"] = float("nan")
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def multiclass_metrics(y, pred, names):
    labels = list(range(len(names)))
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
            "per_class": {n: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])}
                          for i, n in enumerate(names)},
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist()}


def regression_metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return {"mae": float(mean_absolute_error(y, pred)), "mse": float(mse), "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(y, pred))}


def permutation_importance(score_fn, X, y, names, n_repeats=3, seed=0, higher_is_better=True):
    """score_fn(X, y) -> escalar. Retorna queda media de desempenho ao embaralhar cada coluna."""
    rng = np.random.default_rng(seed)
    base = score_fn(X, y)
    out = {}
    for j, n in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            s = score_fn(Xp, y)
            drops.append((base - s) if higher_is_better else (s - base))
        out[n] = float(np.mean(drops))
    return out
