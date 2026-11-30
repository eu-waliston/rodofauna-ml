"""Etapa 1 - Analise exploratoria."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import add_cell, add_time_features
from .io import MISSING_TOKENS

COLORS = {"birds": "#1f77b4", "mammals": "#d62728", "reptiles": "#2ca02c", "amphibians": "#ff7f0e"}


def _save(fig, p):
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)


def run_eda(data: dict, grid: pd.DataFrame, out: Path) -> dict:
    fig_dir = Path(out) / "figures" / "eda"
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw, wild, q = data["raw"], add_time_features(add_cell(data["wild"])), data["quality"]
    s: dict = {"quality": q}

    # tipos, ausentes e 'nao_identificado' (base bruta normalizada)
    rows = []
    for c in raw.columns:
        col = raw[c]
        nan = int(col.isna().sum())
        ni = int(col.astype(str).str.lower().isin(MISSING_TOKENS - {"nan", "none", "null", ""}).sum()) \
            if not pd.api.types.is_numeric_dtype(col) else 0
        rows.append({"atributo": c, "tipo": str(col.dtype), "n_unicos": int(col.nunique()), "ausentes": nan,
                     "nao_identificado": ni, "pct_sem_informacao": round(100 * (nan + ni) / len(raw), 1)})
    qual = pd.DataFrame(rows)
    qual.to_csv(Path(out) / "metrics" / "eda_qualidade_atributos.csv", index=False)
    s["atributos_muito_vazios(>=50%)"] = qual.loc[qual.pct_sem_informacao >= 50, "atributo"].tolist()

    num = wild[["x", "y", "year", "month", "doy", "dow"]]
    s["descritivas_numericas"] = num.describe().round(2).to_dict()
    corr = num.corr()
    pairs = [(a, b, round(float(corr.loc[a, b]), 3)) for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
             if abs(corr.loc[a, b]) > 0.9]
    s["pares_correlacao_>0.9"] = pairs
    s["n_celulas_corredor"] = int(grid["cell_id"].nunique())
    s["n_linhas_celula_mes"] = int(len(grid))
    s["taxa_positivos_celula_mes"] = float(grid["y"].mean())
    s["count_celula_mes_describe"] = grid["count"].describe().round(3).to_dict()
    if "classe" in wild:
        s["distribuicao_classe"] = {k: int(v) for k, v in wild["classe"].value_counts().items()}
    if "especie_nm" in wild:
        sp = wild["especie_nm"].value_counts()
        s["n_especies"] = int(len(sp))
        s["especies_com_<30_registros"] = int((sp < 30).sum())
        s["top10_especies"] = {k: int(v) for k, v in sp.head(10).items()}
    json.dump(s, open(Path(out) / "metrics" / "eda_resumo.json", "w"), indent=2, ensure_ascii=False, default=str)

    # --- figuras ---
    if "classe" in wild:
        vc = wild["classe"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.bar(vc.index, vc.values, color=[COLORS.get(c, "gray") for c in vc.index])
        for i, v in enumerate(vc.values):
            ax.text(i, v, f"{v} ({100 * v / vc.sum():.0f}%)", ha="center", va="bottom", fontsize=8)
        ax.set(title="Atropelamentos silvestres por classe", ylabel="registros")
        _save(fig, fig_dir / "classes.png")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    yc = wild.groupby("year").size()
    ax[0].bar(yc.index.astype(str), yc.values)
    ax[0].set(title="Por ano", ylabel="registros")
    mc = wild.groupby("month").size().reindex(range(1, 13), fill_value=0)
    ax[1].bar(mc.index, mc.values, color=["#d9a441" if m in (5, 6, 7, 8, 9) else "#5b8def" for m in mc.index])
    ax[1].set(title="Por mes (laranja = estacao seca)", xlabel="mes")
    dc = wild.groupby("dow").size().reindex(range(7), fill_value=0)
    ax[2].bar(["seg", "ter", "qua", "qui", "sex", "sab", "dom"], dc.values)
    ax[2].set(title="Por dia da semana")
    _save(fig, fig_dir / "temporal.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    if "classe" in wild:
        for c, d in wild.groupby("classe"):
            ax[0].scatter(d["x"], d["y"], s=4, alpha=.5, c=COLORS.get(c, "gray"), label=f"{c} ({len(d)})")
        ax[0].legend(markerscale=3)
    else:
        ax[0].scatter(wild["x"], wild["y"], s=4, alpha=.5)
    ax[0].set(title="Distribuicao espacial (UTM)", xlabel="x", ylabel="y")
    ax[0].set_aspect("equal")
    hb = ax[1].hexbin(wild["x"], wild["y"], gridsize=45, bins="log", cmap="inferno", mincnt=1)
    fig.colorbar(hb, ax=ax[1], label="registros por hexagono (escala log)")
    ax[1].set(title="Densidade de atropelamentos (hexbin)", xlabel="x")
    ax[1].set_aspect("equal")
    _save(fig, fig_dir / "espacial.png")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    cc = grid.groupby("cell_id")["count"].sum()
    ax[0].hist(cc.values, bins=np.arange(0, max(cc.max(), 2) + 2) - .5, log=True)
    ax[0].set(title="Atropelamentos por celula de 500 m (total)", xlabel="n", ylabel="celulas (log)")
    vc = grid["count"].value_counts().sort_index()
    ax[1].bar(vc.index.astype(str), vc.values, log=True)
    ax[1].set(title="Celula x mes: contagem (alvo da regressao)", xlabel="n no mes", ylabel="linhas (log)")
    _save(fig, fig_dir / "celulas.png")

    fig, ax = plt.subplots(figsize=(4.8, 4))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(xticks=range(len(corr)), yticks=range(len(corr)), xticklabels=corr.columns, yticklabels=corr.columns,
           title="Correlacao (numericas)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(im, ax=ax, fraction=.046)
    _save(fig, fig_dir / "correlacao.png")

    fig, ax = plt.subplots(figsize=(6, 0.3 * len(qual) + 1))
    ax.barh(qual["atributo"], qual["pct_sem_informacao"], color="#c0504d")
    ax.set(xlim=(0, 100), xlabel="% ausente ou nao_identificado", title="Qualidade dos atributos (base bruta)")
    _save(fig, fig_dir / "qualidade_atributos.png")
    return s
