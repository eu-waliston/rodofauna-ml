"""Etapas 2-6: pre-processamento, classificacao, regressao, Optuna e regularizacao."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import plots
from .features import (aggregate_period, attach_cell_history, attach_record_density, build_records, make_split)
from .models import (MLPTrainer, best_threshold, binary_metrics, multiclass_metrics, permutation_importance,
                     regression_metrics)

optuna.logging.set_verbosity(optuna.logging.WARNING)
NUM_CELL = ["x_c", "y_c", "month_sin", "month_cos", "dry", "n_adj", "nbr_rate_1km", "nbr_rate_3km"]
CAT_CELL = ["uc"]
TAXA = ["birds", "mammals", "reptiles", "amphibians"]


# ------------------------------------------------------------------ helpers
def matrices(df, idx, num, cat):
    """Pre-processamento ajustado SOMENTE no treino: StandardScaler (numericas) + OneHot (categoricas)."""
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    X = {"train": pre.fit_transform(df.loc[idx["train"], num + cat])}
    for k in ("val", "test"):
        X[k] = pre.transform(df.loc[idx[k], num + cat])
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    return X, names


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(_jsonable(obj), open(path, "w"), indent=2, ensure_ascii=False)


def mlp_params_default(task):
    # (64, 32) / ReLU / Adam / lr 1e-3 / batch 128 / 60 epocas (ver README, secao 'Escolhas da MLP')
    return dict(task=task, hidden=(64, 32), activation="relu", solver="adam", lr=1e-3, alpha=1e-4,
                batch_size=128, max_epochs=60, patience=None, oversample=(task == "clf"))


def _rf_n(quick):
    return 100 if quick else 300


# ------------------------------------------------------- binario + regressao
def prepare_cell_split(grid, mode, seed):
    idx = make_split(grid, mode, seed, strat=grid["y"])
    g = attach_cell_history(grid, idx["train"])
    X, names = matrices(g, idx, NUM_CELL, CAT_CELL)
    return g, idx, X, names


def run_binary(grid, out, modes, seed, quick, epochs):
    out = Path(out)
    res = {}
    for mode in modes:
        g, idx, X, names = prepare_cell_split(grid, mode, seed)
        y = {k: g.loc[idx[k], "y"].to_numpy() for k in idx}
        r = {"n": {k: int(len(v)) for k, v in idx.items()}, "pos_rate": {k: float(v.mean()) for k, v in y.items()}}
        mp = mlp_params_default("clf")
        mp["max_epochs"] = epochs
        mlp = MLPTrainer(seed=seed, **mp).fit(X["train"], y["train"], X["val"], y["val"])
        rf = RandomForestClassifier(_rf_n(quick), min_samples_leaf=2, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=seed)
        t0 = time.time(); rf.fit(X["train"], y["train"]); rf_t = time.time() - t0
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        t0 = time.time(); lr.fit(X["train"], y["train"]); lr_t = time.time() - t0
        probs = {"MLP": (mlp.predict_proba(X["val"])[:, 1], mlp.predict_proba(X["test"])[:, 1]),
                 "RandomForest": (rf.predict_proba(X["val"])[:, 1], rf.predict_proba(X["test"])[:, 1]),
                 "LogReg": (lr.predict_proba(X["val"])[:, 1], lr.predict_proba(X["test"])[:, 1])}
        times = {"MLP": mlp.fit_time, "RandomForest": rf_t, "LogReg": lr_t}
        for name, (pv, pt) in probs.items():
            thr = best_threshold(y["val"], pv)
            r[name] = {"test": binary_metrics(y["test"], pt, thr), "val": binary_metrics(y["val"], pv, thr),
                       "test_at_0.5": binary_metrics(y["test"], pt, 0.5), "fit_time_s": times[name]}
            plots.confusion(r[name]["test"]["confusion_matrix"], ["0", "1"],
                            out / f"figures/binary/{mode}_cm_{name}.png", f"{name} - {mode} (teste)")
        r["MLP"]["epochs"], r["MLP"]["history"] = mlp.n_epochs, mlp.history
        plots.curves(mlp.history, out / f"figures/binary/{mode}_mlp_curves.png", f"MLP binaria - split {mode}", "F1 macro")
        plots.roc({k: (y["test"], v[1]) for k, v in probs.items()}, out / f"figures/binary/{mode}_roc.png",
                  f"ROC (teste) - {mode}")
        if mode == "spatial" or (mode == modes[0] and "spatial" not in modes):
            r["importance_rf"] = dict(zip(names, rf.feature_importances_.astype(float)))
            r["importance_mlp_perm_auc"] = permutation_importance(
                lambda Xa, ya: roc_auc_score(ya, mlp.predict_proba(Xa)[:, 1]), X["val"], y["val"], names)
            plots.barh(r["importance_rf"], out / "figures/binary/importance_rf.png", "Importancia RF (binario)")
            plots.barh(r["importance_mlp_perm_auc"], out / "figures/binary/importance_mlp_perm.png",
                       "Permutacao MLP - queda de AUC (validacao)")
        res[mode] = r
    return res


def run_regression(grid, out, modes, seed, quick, epochs):
    out = Path(out)
    res = {}
    for mode in modes:
        g, idx, X, names = prepare_cell_split(grid, mode, seed)
        y = {k: g.loc[idx[k], "count"].to_numpy(float) for k in idx}
        mp = mlp_params_default("reg")
        mp["max_epochs"] = epochs
        mlp = MLPTrainer(seed=seed, **mp).fit(X["train"], y["train"], X["val"], y["val"])
        rf = RandomForestRegressor(_rf_n(quick), min_samples_leaf=3, n_jobs=-1, random_state=seed)
        t0 = time.time(); rf.fit(X["train"], y["train"]); rf_t = time.time() - t0
        lin = LinearRegression(); t0 = time.time(); lin.fit(X["train"], y["train"]); lin_t = time.time() - t0
        preds = {"MLP": mlp.predict(X["test"]), "RandomForest": np.clip(rf.predict(X["test"]), 0, None),
                 "LinearReg": np.clip(lin.predict(X["test"]), 0, None)}
        r = {"n": {k: int(len(v)) for k, v in idx.items()}, "mean_count": {k: float(v.mean()) for k, v in y.items()},
             "mean_baseline": regression_metrics(y["test"], np.full(len(y["test"]), y["train"].mean()))}
        times = {"MLP": mlp.fit_time, "RandomForest": rf_t, "LinearReg": lin_t}
        for k, p in preds.items():
            r[k] = {"test": regression_metrics(y["test"], p), "fit_time_s": times[k]}
            plots.real_vs_pred(y["test"], p, out / f"figures/regression/{mode}_{k}_real_pred_resid.png", f"{k} - {mode}")
        r["MLP"]["epochs"], r["MLP"]["history"] = mlp.n_epochs, mlp.history
        plots.curves(mlp.history, out / f"figures/regression/{mode}_mlp_curves.png", f"MLP regressao - split {mode}", "RMSE")
        res[mode] = r
    return res


# ---------------------------------------------------------------- multiclasse
def run_multiclass(wild, out, modes, seed, quick, epochs):
    from sklearn.preprocessing import LabelEncoder
    out = Path(out)
    rec, kept = build_records(wild, TAXA)
    le = LabelEncoder().fit(kept)
    rec["yc"] = le.transform(rec["classe"])
    num = ["x", "y", "month_sin", "month_cos", "doy_sin", "doy_cos", "dry", "weekend", "dens_1km", "dens_3km"] + \
          [f"frac_{c}_3km" for c in kept]
    res = {"classes": kept, "n_records": int(len(rec))}
    for mode in modes:
        idx = make_split(rec, mode, seed, strat=rec["yc"])
        g = attach_record_density(rec, idx["train"], kept)
        X, names = matrices(g, idx, num, ["uc"])
        y = {k: g.loc[idx[k], "yc"].to_numpy() for k in idx}
        mp = mlp_params_default("clf")
        mp["max_epochs"] = epochs
        mlp = MLPTrainer(seed=seed, **mp).fit(X["train"], y["train"], X["val"], y["val"])
        rf = RandomForestClassifier(_rf_n(quick), min_samples_leaf=2, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=seed)
        t0 = time.time(); rf.fit(X["train"], y["train"]); rf_t = time.time() - t0
        lr = LogisticRegression(max_iter=2000, class_weight="balanced")
        t0 = time.time(); lr.fit(X["train"], y["train"]); lr_t = time.time() - t0
        preds = {"MLP": mlp.classes_[mlp.predict_proba(X["test"]).argmax(1)], "RandomForest": rf.predict(X["test"]),
                 "LogReg": lr.predict(X["test"])}
        times = {"MLP": mlp.fit_time, "RandomForest": rf_t, "LogReg": lr_t}
        r = {"n": {k: int(len(v)) for k, v in idx.items()},
             "class_share_test": {c: float((y["test"] == i).mean()) for i, c in enumerate(le.classes_)}}
        for k, p in preds.items():
            r[k] = {"test": multiclass_metrics(y["test"], p, list(le.classes_)), "fit_time_s": times[k]}
            plots.confusion(r[k]["test"]["confusion_matrix"], list(le.classes_),
                            out / f"figures/multiclass/{mode}_cm_{k}.png", f"{k} - {mode} (teste)")
        r["MLP"]["epochs"], r["MLP"]["history"] = mlp.n_epochs, mlp.history
        plots.curves(mlp.history, out / f"figures/multiclass/{mode}_mlp_curves.png",
                     f"MLP multiclasse - split {mode}", "F1 macro")
        if mode == "spatial" or (mode == modes[0] and "spatial" not in modes):
            r["importance_rf"] = dict(zip(names, rf.feature_importances_.astype(float)))
            plots.barh(r["importance_rf"], out / "figures/multiclass/importance_rf.png", "Importancia RF (multiclasse)")
        res[mode] = r
    return res


# -------------------------------------------------------------------- Optuna
def tune_mlp(kind, X, y, n_trials, seed, out, timeout=None, max_epochs_cap=120):
    """kind: 'bin' | 'reg' | 'multi'. Usa SOMENTE treino/validacao. Retorna (study, best_params)."""
    task = "reg" if kind == "reg" else "clf"
    direction = "minimize" if kind == "reg" else "maximize"

    def params_from(trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        hidden = tuple(trial.suggest_int(f"units_l{i}", 16, 128, step=16) for i in range(n_layers))
        solver = trial.suggest_categorical("optimizer", ["adam", "sgd"])
        p = dict(task=task, hidden=hidden, activation=trial.suggest_categorical("activation", ["relu", "tanh"]),
                 solver=solver, lr=trial.suggest_float("lr", 1e-4, 1e-1, log=True),
                 alpha=trial.suggest_float("alpha_l2", 1e-6, 1e-1, log=True),
                 batch_size=trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
                 max_epochs=trial.suggest_int("max_epochs", 30, max_epochs_cap, step=10), patience=10,
                 oversample=(task == "clf"))
        if solver == "sgd":
            p["momentum"] = trial.suggest_float("momentum", 0.5, 0.99)
        return p

    def score(m, Xv, yv):
        if kind == "bin":
            return roc_auc_score(yv, m.predict_proba(Xv)[:, 1])
        if kind == "multi":
            return f1_score(yv, m.classes_[m.predict_proba(Xv).argmax(1)], average="macro")
        return float(np.sqrt(np.mean((yv - m.predict(Xv)) ** 2)))

    def objective(trial):
        m = MLPTrainer(seed=seed, **params_from(trial)).fit(X["train"], y["train"], X["val"], y["val"])
        trial.set_user_attr("fit_time_s", m.fit_time)
        return score(m, X["val"], y["val"])

    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    tot = time.time() - t0
    bp = params_from(optuna.trial.FixedTrial(study.best_params))
    info = {"direction": direction, "n_trials": len(study.trials), "best_value_val": study.best_value,
            "best_params": study.best_params, "search_time_s": tot,
            "search_space": {"n_layers": "int 1-3", "units_per_layer": "int 16-128 (passo 16)",
                             "activation": "relu|tanh", "optimizer": "adam|sgd", "lr": "log 1e-4..1e-1",
                             "alpha_l2": "log 1e-6..1e-1", "batch_size": "32|64|128|256",
                             "max_epochs": f"int 30-{max_epochs_cap} (passo 10), early stopping paciencia=10",
                             "momentum (sgd)": "float 0.5-0.99"}}
    try:
        info["param_importance"] = optuna.importance.get_param_importances(study)
        plots.barh(info["param_importance"], Path(out) / f"figures/optuna/{kind}_importance.png",
                   f"Importancia dos hiperparametros (Optuna) - {kind}")
    except Exception as e:  # poucos trials
        info["param_importance"] = f"indisponivel: {e}"
    plots.optuna_history([t.value for t in study.trials if t.value is not None], direction,
                         Path(out) / f"figures/optuna/{kind}_history.png", f"Historico Optuna - {kind}")
    study.trials_dataframe().to_csv(Path(out) / f"metrics/optuna_{kind}_trials.csv", index=False)
    return info, bp


def run_optuna(grid, wild, out, mode, seed, n_trials, epochs, timeout=None, kinds=("bin", "reg", "multi")):
    out = Path(out)
    res = {"split": mode}
    for kind in kinds:
        if kind in ("bin", "reg"):
            g, idx, X, names = prepare_cell_split(grid, mode, seed)
            col = "y" if kind == "bin" else "count"
            y = {k: g.loc[idx[k], col].to_numpy(float if kind == "reg" else int) for k in idx}
        else:
            rec, kept = build_records(wild, TAXA)
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder().fit(kept); rec["yc"] = le.transform(rec["classe"])
            idx = make_split(rec, mode, seed, strat=rec["yc"])
            g = attach_record_density(rec, idx["train"], kept)
            num = ["x", "y", "month_sin", "month_cos", "doy_sin", "doy_cos", "dry", "weekend", "dens_1km", "dens_3km"] + \
                  [f"frac_{c}_3km" for c in kept]
            X, names = matrices(g, idx, num, ["uc"])
            y = {k: g.loc[idx[k], "yc"].to_numpy() for k in idx}
        info, bp = tune_mlp(kind, X, y, n_trials, seed, out, timeout)
        task = "reg" if kind == "reg" else "clf"
        base_p = mlp_params_default(task); base_p["max_epochs"] = epochs
        base = MLPTrainer(seed=seed, **base_p).fit(X["train"], y["train"], X["val"], y["val"])
        opt = MLPTrainer(seed=seed, **bp).fit(X["train"], y["train"], X["val"], y["val"])

        def ev(m):
            if kind == "bin":
                thr = best_threshold(y["val"], m.predict_proba(X["val"])[:, 1])
                return binary_metrics(y["test"], m.predict_proba(X["test"])[:, 1], thr)
            if kind == "multi":
                return multiclass_metrics(y["test"], m.classes_[m.predict_proba(X["test"]).argmax(1)], list(le.classes_))
            return regression_metrics(y["test"], m.predict(X["test"]))
        info["baseline"] = {"params": {k: v for k, v in base_p.items()}, "test": ev(base), "fit_time_s": base.fit_time,
                            "epochs": base.n_epochs}
        info["optimized"] = {"params": bp, "test": ev(opt), "fit_time_s": opt.fit_time, "epochs": opt.n_epochs,
                             "best_epoch": opt.best_epoch}
        plots.curves(opt.history, out / f"figures/optuna/{kind}_optimized_curves.png",
                     f"MLP otimizada ({kind}) - split {mode}", opt.metric_name, opt.best_epoch)
        save_json(bp, out / f"models/optuna_best_params_{kind}.json")
        res[kind] = info
    return res


# --------------------------------------------------------------- regularizacao
REG_CONFIGS = {
    "A_sem_regularizacao": dict(hidden=(128, 64, 32), alpha=0.0, patience=None),
    "B_L2": dict(hidden=(128, 64, 32), alpha=1e-1, patience=None),
    "C_early_stopping": dict(hidden=(128, 64, 32), alpha=0.0, patience=10),
    "D_L2_early_stopping": dict(hidden=(128, 64, 32), alpha=1e-1, patience=10),
    "E_menor_complexidade": dict(hidden=(16,), alpha=0.0, patience=None),
}


def run_regularization(grid, out, mode, seed, kinds=("bin", "reg"), epochs=150):
    out = Path(out)
    res = {"split": mode, "epochs_max": epochs}
    for kind in kinds:
        g, idx, X, _ = prepare_cell_split(grid, mode, seed)
        col = "y" if kind == "bin" else "count"
        y = {k: g.loc[idx[k], col].to_numpy(float if kind == "reg" else int) for k in idx}
        task = "reg" if kind == "reg" else "clf"
        rr, hists = {}, {}
        for name, cfg in REG_CONFIGS.items():
            p = mlp_params_default(task)
            p.update(cfg, max_epochs=epochs, lr=1e-3)
            m = MLPTrainer(seed=seed, **p).fit(X["train"], y["train"], X["val"], y["val"])
            h = m.history
            row = {"hidden": cfg["hidden"], "alpha": cfg["alpha"], "patience": cfg["patience"], "epochs_run": m.n_epochs,
                   "best_epoch": m.best_epoch, "final_train_loss": h["train_loss"][-1] if not cfg["patience"] else h["train_loss"][m.best_epoch - 1],
                   "final_val_loss": h["val_loss"][-1] if not cfg["patience"] else h["val_loss"][m.best_epoch - 1],
                   "min_val_loss": min(h["val_loss"]), "fit_time_s": m.fit_time}
            row["gap_val_minus_train"] = row["final_val_loss"] - row["final_train_loss"]
            if kind == "bin":
                thr = best_threshold(y["val"], m.predict_proba(X["val"])[:, 1])
                row["test"] = binary_metrics(y["test"], m.predict_proba(X["test"])[:, 1], thr)
            else:
                row["test"] = regression_metrics(y["test"], m.predict(X["test"]))
            rr[name], hists[name] = row, h
        plots.multi_curves(hists, out / f"figures/regularization/{kind}_curves.png",
                           f"Treino x validacao - {kind} (split {mode})", "loss")
        res[kind] = rr
    return res


# ----------------------------------------------- unidade temporal da regressao
def run_regression_periods(grid, out, periods=(1, 3, 12), modes=("random", "spatial", "temporal"), seed=42, quick=False,
                           epochs=60):
    """Compara a unidade da regressao: celula x mes (1), x trimestre (3), x ano de campo (12)."""
    out = Path(out)
    res = {}
    for k in periods:
        gk = aggregate_period(grid, k)
        res[f"{k}m"] = {"n_rows": int(len(gk)), "mean_count": float(gk["count"].mean()),
                        "var_over_mean": float(gk["count"].var() / max(gk["count"].mean(), 1e-9)),
                        "frac_zero": float((gk["count"] == 0).mean())}
        for mode in modes:
            idx = make_split(gk, mode, seed, strat=gk["y"])
            g = attach_cell_history(gk, idx["train"])
            X, _ = matrices(g, idx, NUM_CELL, CAT_CELL)
            y = {s: g.loc[idx[s], "count"].to_numpy(float) for s in idx}
            mp = mlp_params_default("reg"); mp["max_epochs"] = epochs; mp["batch_size"] = 64 if k > 1 else 128
            mlp = MLPTrainer(seed=seed, **mp).fit(X["train"], y["train"], X["val"], y["val"])
            mp2 = dict(mp, patience=10, alpha=1e-2)  # MLP com early stopping + L2 (versao regularizada)
            mlp_es = MLPTrainer(seed=seed, **mp2).fit(X["train"], y["train"], X["val"], y["val"])
            rf = RandomForestRegressor(_rf_n(quick), min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
            lin = LinearRegression().fit(X["train"], y["train"])
            r = {"n": {s: int(len(v)) for s, v in idx.items()},
                 "mean_baseline": regression_metrics(y["test"], np.full(len(y["test"]), y["train"].mean())),
                 "MLP": regression_metrics(y["test"], mlp.predict(X["test"])),
                 "MLP_ES_L2": regression_metrics(y["test"], mlp_es.predict(X["test"])),
                 "RandomForest": regression_metrics(y["test"], np.clip(rf.predict(X["test"]), 0, None)),
                 "LinearReg": regression_metrics(y["test"], np.clip(lin.predict(X["test"]), 0, None))}
            res[f"{k}m"][mode] = r
    return res
