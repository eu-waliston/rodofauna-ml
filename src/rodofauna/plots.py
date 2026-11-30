"""Figuras (matplotlib, backend Agg)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def curves(hist, path, title, metric_name, best_epoch=None):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    ax[0].plot(ep, hist["train_loss"], label="treino")
    ax[0].plot(ep, hist["val_loss"], label="validacao")
    if best_epoch:
        ax[0].axvline(best_epoch, ls=":", c="gray", label=f"melhor epoca ({best_epoch})")
    ax[0].set(xlabel="epoca", ylabel="loss", title="Loss")
    ax[1].plot(ep, hist["train_metric"], label="treino")
    ax[1].plot(ep, hist["val_metric"], label="validacao")
    ax[1].set(xlabel="epoca", ylabel=metric_name, title=metric_name)
    for a in ax:
        a.legend()
        a.grid(alpha=.3)
    fig.suptitle(title)
    _save(fig, path)


def confusion(cm, labels, path, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2 + 0.4 * len(labels), 3.8 + 0.3 * len(labels)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
           xlabel="previsto", ylabel="real", title=title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=.046)
    _save(fig, path)


def roc(curves_dict, path, title):
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, (y, p) in curves_dict.items():
        try:
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, label=name)
        except ValueError:
            pass
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(xlabel="FPR", ylabel="TPR", title=title)
    ax.legend()
    ax.grid(alpha=.3)
    _save(fig, path)


def real_vs_pred(y, pred, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    jit = np.random.default_rng(0).normal(0, .06, len(y))
    ax[0].scatter(np.asarray(y) + jit, pred, s=8, alpha=.35)
    m = max(np.max(y), np.max(pred))
    ax[0].plot([0, m], [0, m], "r--", lw=1)
    ax[0].set(xlabel="real (n. atropelamentos)", ylabel="previsto", title="Real x previsto")
    res = np.asarray(y) - np.asarray(pred)
    ax[1].scatter(pred, res, s=8, alpha=.35)
    ax[1].axhline(0, c="r", ls="--", lw=1)
    ax[1].set(xlabel="previsto", ylabel="residuo (real - previsto)", title="Residuos")
    for a in ax:
        a.grid(alpha=.3)
    fig.suptitle(title)
    _save(fig, path)


def barh(d, path, title, top=15):
    items = sorted(d.items(), key=lambda kv: kv[1])[-top:]
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(items) + 1.2))
    ax.barh([k for k, _ in items], [v for _, v in items])
    ax.set(title=title)
    ax.grid(alpha=.3, axis="x")
    _save(fig, path)


def optuna_history(values, direction, path, title):
    v = np.array(values)
    best = np.maximum.accumulate(v) if direction == "maximize" else np.minimum.accumulate(v)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.scatter(range(1, len(v) + 1), v, s=14, label="trial")
    ax.plot(range(1, len(v) + 1), best, c="r", label="melhor ate agora")
    ax.set(xlabel="trial", ylabel="valor objetivo (validacao)", title=title)
    ax.legend()
    ax.grid(alpha=.3)
    _save(fig, path)


def multi_curves(hists, path, title, metric_name):
    n = len(hists)
    fig, ax = plt.subplots(1, n, figsize=(3.6 * n, 3.4), sharey=True)
    ax = np.atleast_1d(ax)
    for a, (name, h) in zip(ax, hists.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        a.plot(ep, h["train_loss"], label="treino")
        a.plot(ep, h["val_loss"], label="validacao")
        a.set(title=name, xlabel="epoca")
        a.grid(alpha=.3)
    ax[0].set_ylabel("loss")
    ax[0].legend()
    fig.suptitle(title)
    _save(fig, path)
