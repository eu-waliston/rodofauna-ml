"""Engenharia de atributos, unidades espaciais (celulas de 500 m) e divisoes dos dados."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

CELL = 500  # metros
BLOCK_CELLS = 10  # blocos espaciais de 5 km para o split espacial
DRY_MONTHS = {5, 6, 7, 8, 9}  # estacao seca no DF (maio-setembro)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    dt = d["data_dt"]
    d["year"] = dt.dt.year
    d["month"] = dt.dt.month
    d["doy"] = dt.dt.dayofyear
    d["dow"] = dt.dt.dayofweek
    d["weekend"] = (d["dow"] >= 5).astype(int)
    d["dry"] = d["month"].isin(DRY_MONTHS).astype(int)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    return d


def add_cell(df: pd.DataFrame, cell: int = CELL) -> pd.DataFrame:
    d = df.copy()
    d["cx"] = np.floor(d["x"] / cell).astype(int)
    d["cy"] = np.floor(d["y"] / cell).astype(int)
    d["cell_id"] = d["cx"].astype(str) + "_" + d["cy"].astype(str)
    return d


def _mode(s: pd.Series):
    m = s.mode()
    return m.iat[0] if len(m) else "nao_identificado"


# --------------------------------------------------------------------------
# Tabela segmento (celula 500 m) x mes  ->  classificacao binaria + regressao
# --------------------------------------------------------------------------
def build_cell_month(all_df: pd.DataFrame, wild_df: pd.DataFrame, cell: int = CELL) -> pd.DataFrame:
    """Unidade de analise: celula de `cell` m x mes de campo.

    * Corredor monitorado = celulas com >=1 registro (silvestre OU domestico) em
      qualquer momento: prova que ali existe via percorrida e animal atropelado.
    * Meses ativos = meses com >=1 atropelamento silvestre em algum ponto (campanha ativa).
    * count = no. de atropelamentos silvestres na celula naquele mes (regressao).
    * y = 1 se count>0 (classificacao binaria). y=0 NAO significa 'sem risco', e sim
      'nenhum registro observado' numa celula do corredor num mes de campo ativo.
    """
    a, w = add_cell(all_df, cell), add_cell(wild_df, cell)
    y0, m0 = a["data_dt"].min().year, a["data_dt"].min().month
    for d in (a, w):
        d["t"] = (d["data_dt"].dt.year - y0) * 12 + (d["data_dt"].dt.month - m0)
    cells = a.groupby("cell_id").agg(cx=("cx", "first"), cy=("cy", "first"), uc=("uc", _mode)).reset_index()
    active = pd.DataFrame({"t": sorted(w["t"].unique())})
    grid = cells.merge(active, how="cross")
    cnt = w.groupby(["cell_id", "t"]).size().rename("count").reset_index()
    grid = grid.merge(cnt, on=["cell_id", "t"], how="left")
    grid["count"] = grid["count"].fillna(0).astype(int)
    grid["y"] = (grid["count"] > 0).astype(int)
    grid["x_c"] = (grid["cx"] + 0.5) * cell
    grid["y_c"] = (grid["cy"] + 0.5) * cell
    grid["month"] = ((grid["t"] + m0 - 1) % 12) + 1
    grid["dry"] = grid["month"].isin(DRY_MONTHS).astype(int)
    grid["month_sin"] = np.sin(2 * np.pi * grid["month"] / 12)
    grid["month_cos"] = np.cos(2 * np.pi * grid["month"] / 12)
    # topologia do corredor: quantas das 8 celulas vizinhas tambem pertencem ao corredor
    cs = set(cells["cell_id"])
    nadj = {
        r.cell_id: sum(f"{r.cx + i}_{r.cy + j}" in cs for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0))
        for r in cells.itertuples()
    }
    grid["n_adj"] = grid["cell_id"].map(nadj)
    return grid.reset_index(drop=True)


def attach_cell_history(grid: pd.DataFrame, train_idx, radii=(1000, 3000)) -> pd.DataFrame:
    """Densidade espacial (taxa de atropelamento/mes das celulas VIZINHAS), so com dados de TREINO.

    A propria celula e excluida (evita vazamento do alvo). Celulas sem vizinhos de treino
    recebem a taxa media global de treino.
    """
    g = grid.copy()
    tr = g.loc[train_idx]
    stats = tr.groupby("cell_id")["count"].agg(s="sum", n="size")
    cells = g.drop_duplicates("cell_id")[["cell_id", "x_c", "y_c"]].set_index("cell_id")
    s = stats["s"].reindex(cells.index).fillna(0).to_numpy(float)
    n = stats["n"].reindex(cells.index).fillna(0).to_numpy(float)
    present = n > 0
    rate = np.where(present, s / np.maximum(n, 1), 0.0)
    gmean = float(tr["count"].mean())
    D = cdist(cells[["x_c", "y_c"]].to_numpy(), cells[["x_c", "y_c"]].to_numpy())
    for R in radii:
        M = ((D <= R) & (D > 0)).astype(float)
        num, den = M @ (rate * present), M @ present.astype(float)
        nb = np.where(den > 0, num / np.maximum(den, 1), gmean)
        g[f"nbr_rate_{R // 1000}km"] = g["cell_id"].map(pd.Series(nb, index=cells.index))
    return g


# --------------------------------------------------------------------------
# Tabela de registros -> classificacao multiclasse (grupo taxonomico)
# --------------------------------------------------------------------------
def build_records(wild_df: pd.DataFrame, classes, min_n: int = 50):
    d = add_time_features(add_cell(wild_df))
    d = d[d["classe"].isin(classes)].copy()
    counts = d["classe"].value_counts()
    kept = [c for c in classes if counts.get(c, 0) >= min_n]
    d = d[d["classe"].isin(kept)].reset_index(drop=True)
    y0, m0 = wild_df["data_dt"].min().year, wild_df["data_dt"].min().month
    d["t"] = (d["data_dt"].dt.year - y0) * 12 + (d["data_dt"].dt.month - m0)
    return d, kept


def attach_record_density(d: pd.DataFrame, train_idx, kept, radii=(1000, 3000)) -> pd.DataFrame:
    """Densidade local e composicao taxonomica local de registros de TREINO (exclui o proprio)."""
    g = d.copy()
    xy = g[["x", "y"]].to_numpy()
    tr_pos = g.index.get_indexer(train_idx)
    D = cdist(xy, xy[tr_pos])  # todos x treino
    D[tr_pos, np.arange(len(tr_pos))] = np.inf  # exclui o proprio registro de treino
    for R in radii:
        g[f"dens_{R // 1000}km"] = (D <= R).sum(1)
    Y = np.stack([(g.iloc[tr_pos]["classe"] == c).to_numpy(float) for c in kept], 1)
    prior = Y.mean(0)
    near = (D <= 3000).astype(float)
    cnt = near @ Y
    tot = near.sum(1, keepdims=True)
    frac = (cnt + 5 * prior) / (tot + 5)  # suavizacao com a priori de treino
    for i, c in enumerate(kept):
        g[f"frac_{c}_3km"] = frac[:, i]
    return g


# --------------------------------------------------------------------------
# Divisoes treino / validacao / teste
# --------------------------------------------------------------------------
def make_split(df: pd.DataFrame, mode: str, seed: int = 42, strat=None, fr=(0.70, 0.15, 0.15)) -> dict:
    """mode: random | spatial (blocos de 5 km) | temporal (passado -> futuro). Retorna indices (rotulos)."""
    idx = df.index.to_numpy()
    rng = np.random.default_rng(seed)
    if mode == "random":
        s = None if strat is None else np.asarray(strat)
        tr, te = train_test_split(idx, test_size=fr[2], random_state=seed, stratify=s)
        s_tr = None if s is None else pd.Series(s, index=idx).loc[tr].to_numpy()
        tr, va = train_test_split(tr, test_size=fr[1] / (fr[0] + fr[1]), random_state=seed, stratify=s_tr)
    elif mode == "spatial":
        blk = (df["cx"] // BLOCK_CELLS).astype(str) + "_" + (df["cy"] // BLOCK_CELLS).astype(str)
        ub = np.array(blk.unique().tolist(), dtype=object)
        rng.shuffle(ub)
        size = blk.value_counts()
        cum = np.cumsum([size[b] for b in ub]) / len(df)
        group = np.where(cum <= fr[0], 0, np.where(cum <= fr[0] + fr[1], 1, 2))
        g = blk.map(dict(zip(ub, group))).to_numpy()
        tr, va, te = idx[g == 0], idx[g == 1], idx[g == 2]
    elif mode == "temporal":
        T = int(df["t"].max()) + 1
        c1, c2 = int(round(fr[0] * T)), int(round((fr[0] + fr[1]) * T))
        if T < 12:  # poucos periodos (ex.: 5 anos de campo): 3 treino, 1 validacao, 1 teste
            c1, c2 = T - 2, T - 1
        tr, va, te = idx[df["t"] < c1], idx[(df["t"] >= c1) & (df["t"] < c2)], idx[df["t"] >= c2]
    else:
        raise ValueError(mode)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}


def aggregate_period(grid: pd.DataFrame, k: int) -> pd.DataFrame:
    """Agrega a tabela celula-mes em celula x periodo de k meses (k=3 trimestre, k=12 ano de campo).

    count = soma dos atropelamentos no periodo; sazonalidade = media de sen/cos do mes e fracao de meses secos.
    """
    if k == 1:
        return grid.copy()
    g = grid.copy()
    g["tp"] = g["t"] // k
    agg = g.groupby(["cell_id", "tp"]).agg(
        cx=("cx", "first"), cy=("cy", "first"), uc=("uc", "first"), x_c=("x_c", "first"), y_c=("y_c", "first"),
        n_adj=("n_adj", "first"), count=("count", "sum"), dry=("dry", "mean"),
        month_sin=("month_sin", "mean"), month_cos=("month_cos", "mean"), n_months=("t", "size")).reset_index()
    agg = agg[agg["n_months"] == k].rename(columns={"tp": "t"}).reset_index(drop=True)
    agg["y"] = (agg["count"] > 0).astype(int)
    return agg
