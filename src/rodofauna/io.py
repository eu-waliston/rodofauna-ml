"""Leitura e limpeza da base RodoFauna (IBRAM/DF).

Aceita CSV / XLSX / JSON do FeatureServer do ArcGIS / GeoJSON.
Nomes de colunas e valores textuais sao normalizados (minusculas, sem acento).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_MAP = {
    "birds": "birds", "aves": "birds", "ave": "birds",
    "mammals": "mammals", "mamiferos": "mammals", "mamifero": "mammals",
    "reptiles": "reptiles", "repteis": "reptiles", "reptil": "reptiles",
    "amphibians": "amphibians", "anfibios": "amphibians", "anfibio": "amphibians",
}
MISSING_TOKENS = {"nao_identificado", "nao_informado", "", "nan", "none", "null", "na", "n_a"}


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()


def _norm_col(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _ascii(c).lower().strip()).strip("_")


def _norm_val(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    return re.sub(r"[^a-z0-9]+", "_", _ascii(v).lower().strip()).strip("_")


def load_raw(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".csv", ".txt"):
        return pd.read_csv(p, sep=None, engine="python", encoding_errors="replace")
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if suf in (".json", ".geojson"):
        obj = json.loads(p.read_text(encoding="utf-8"))
        rows = []
        for f in obj["features"]:
            r = dict(f.get("attributes") or f.get("properties") or {})
            g = f.get("geometry") or {}
            if "x" in g and "y" in g:  # so usado se x/y nao vierem nos atributos
                r.setdefault("x", g["x"])
                r.setdefault("y", g["y"])
            rows.append(r)
        return pd.DataFrame(rows)
    raise ValueError(f"Formato nao suportado: {suf}")


def _parse_date(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):  # ArcGIS: epoch em ms
        return pd.to_datetime(s, unit="ms", errors="coerce")
    s = s.astype(str)
    d = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    miss = d.isna()
    if miss.any():
        d[miss] = pd.to_datetime(s[miss], dayfirst=True, errors="coerce")
    return d


def clean_dataset(raw: pd.DataFrame) -> dict:
    """Retorna dict(raw, all, wild, quality)."""
    df = raw.copy()
    df.columns = [_norm_col(c) for c in df.columns]
    for c in ("x", "y", "data_dt"):
        if c not in df.columns:
            raise ValueError(f"Coluna obrigatoria ausente: {c}. Colunas: {list(df.columns)}")
    q: dict = {"n_raw_file_rows": int(len(df)), "n_cols": int(df.shape[1])}
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["data_dt"] = _parse_date(df["data_dt"])
    for c in df.columns:
        if not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c])):
            df[c] = df[c].map(_norm_val)
    # A exportacao do ArcGIS pode duplicar a camada: remove copias com o mesmo `id` (registro de campo).
    q["n_duplicates_removed_by_id"] = 0
    if "id" in df.columns:
        n0 = len(df)
        df = df.drop_duplicates(subset="id", keep="first")
        q["n_duplicates_removed_by_id"] = int(n0 - len(df))
    df_norm = df.copy()  # para EDA de ausentes (antes de filtrar)

    bad = df["x"].isna() | df["y"].isna() | df["data_dt"].isna() | (df["x"] <= 0) | (df["y"] <= 0)
    q["n_dropped_missing_xy_date"] = int(bad.sum())
    df = df[~bad]
    # outliers extremos de coordenada (>5 x IQR) -> erro de digitacao/GPS
    keep = pd.Series(True, index=df.index)
    for c in ("x", "y"):
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        keep &= df[c].between(q1 - 5 * iqr, q3 + 5 * iqr)
    q["n_dropped_xy_outliers"] = int((~keep).sum())
    df = df[keep].copy()

    if "classe" in df.columns:
        df["classe"] = df["classe"].map(lambda v: CLASS_MAP.get(v, v))
    if "uc" not in df.columns:
        df["uc"] = "nao_identificado"
    df["uc"] = df["uc"].fillna("nao_identificado")

    if "silvestre" in df.columns:
        is_wild = df["silvestre"].fillna("").str.contains("silvest")
    else:
        is_wild = pd.Series(True, index=df.index)
        q["warning"] = "coluna 'silvestre_' ausente: todos os registros tratados como silvestres"
    q["n_domestic_or_other"] = int((~is_wild).sum())
    q["n_wild"] = int(is_wild.sum())
    all_df = df.reset_index(drop=True)
    wild_df = df[is_wild].reset_index(drop=True)
    if "classe" in wild_df.columns:
        q["classe_counts"] = {str(k): int(v) for k, v in wild_df["classe"].value_counts().items()}
    q["n_raw"] = int(len(df_norm))  # registros unicos (apos remover duplicatas)
    q["date_min"], q["date_max"] = str(wild_df["data_dt"].min().date()), str(wild_df["data_dt"].max().date())
    return {"raw": df_norm, "all": all_df, "wild": wild_df, "quality": q}
