"""Gera os graficos (PNG) usados no deck de slides. Uso: python tools/build_deck_assets.py <pasta_saida>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
G = {}
exec(open("tools/build_slides.py").read().split("for fn in (s1")[0], G)   # reutiliza icones, WILD, R
WILD, R = G["WILD"], G["R"]
BG, DG, MG, OCH, TERRA, BLUE, GRAY, INK = G["BG"], G["DG"], G["MG"], G["OCH"], G["TERRA"], G["BLUE"], G["GRAY"], G["INK"]
plt.rcParams.update({"font.family": "Carlito", "font.size": 15, "axes.facecolor": BG, "figure.facecolor": BG, "axes.edgecolor": GRAY})
fc = lambda x: f"{x:.2f}".replace(".", ",")
def clean(a, t=None):
    for s in ("top", "right"): a.spines[s].set_visible(False)
    if t: a.set_title(t, loc="left", fontweight="bold", color=DG, fontsize=17)
def save(f, n): f.tight_layout(); f.savefig(OUT / n, dpi=150, facecolor=BG); plt.close(f)
CLS = G["CLS"]

# 1 mapa
f, (a, b) = plt.subplots(1, 2, figsize=(10, 5.1))
a.scatter(WILD.x, WILD.y, s=6, c=TERRA, alpha=.55, linewidths=0); a.set_title("Cada ponto = um atropelamento", fontsize=16, color=INK)
hb = b.hexbin(WILD.x, WILD.y, gridsize=38, bins="log", cmap="YlOrRd", mincnt=1); b.set_title("Densidade (registros por hexágono)", fontsize=16, color=INK)
for x in (a, b): x.set_aspect("equal"); x.axis("off")
f.colorbar(hb, ax=b, fraction=.04, pad=.01); save(f, "map.png")
# 2 EDA
f, ax = plt.subplots(2, 2, figsize=(10, 6.2))
yc = WILD.groupby("year").size(); ax[0, 0].bar([str(y) for y in yc.index], yc.values, color=BLUE); clean(ax[0, 0], "Por ano (2010 e 2015 parciais)")
mc = WILD.groupby("month").size().reindex(range(1, 13), fill_value=0); ax[0, 1].bar(list("JFMAMJJASOND"), mc.values, color=[OCH if m in (5, 6, 7, 8, 9) else BLUE for m in range(1, 13)]); clean(ax[0, 1], "Por mês (laranja = estação seca)")
dc = WILD.groupby("dow").size().reindex(range(7), fill_value=0); ax[1, 0].bar(["seg", "ter", "qua", "qui", "sex", "sáb", "dom"], dc.values, color=[TERRA if d in (0, 3) else "#B9C4D0" for d in range(7)]); clean(ax[1, 0], "Dia da semana (seg e qui = campo)")
v = [int((WILD.classe == k).sum()) for k, _, _ in CLS]; br = ax[1, 1].bar([l for _, l, _ in CLS], v, color=[c for _, _, c in CLS]); clean(ax[1, 1], "Registros por classe")
for r_, n in zip(br, v): ax[1, 1].text(r_.get_x() + r_.get_width() / 2, n + 40, f"{n:,}".replace(",", "."), ha="center", fontsize=13)
save(f, "eda.png")
# 3 splits
from rodofauna.features import build_records, make_split
rec, _ = build_records(G["_D"]["wild"], ["birds", "mammals", "reptiles", "amphibians"])
sp = {"Aleatório: vizinhos nos dois lados": make_split(rec, "random", 42, strat=rec["classe"]), "Espacial: blocos de 5 km inteiros": make_split(rec, "spatial", 42)}
f, ax = plt.subplots(1, 3, figsize=(12, 4.3)); cc = {"train": MG, "val": OCH, "test": TERRA}
for a, (t, s) in zip(ax, sp.items()):
    for k in cc: a.scatter(rec.loc[s[k], "x"], rec.loc[s[k], "y"], s=5, c=cc[k], linewidths=0)
    a.set_aspect("equal"); a.axis("off"); a.set_title(t, fontsize=15, color=DG, fontweight="bold")
a = ax[2]; a.set_xlim(-5, 65); a.set_ylim(-4, 8); a.axis("off"); a.set_title("Temporal: passado → futuro", fontsize=15, color=DG, fontweight="bold")
for s0, e0, c, lab in ((0, 42, MG, "treino 70%"), (42, 51, OCH, "val. 15%"), (51, 60, TERRA, "teste 15%")):
    a.add_patch(plt.Rectangle((s0, 2), e0 - s0, 1.8, color=c)); a.text((s0 + e0) / 2, 4.4 + (0.9 if lab[0] == "v" else 0), lab, ha="center", fontsize=13)
a.text(0, .8, "abr/2010", fontsize=13, color=GRAY); a.text(60, .8, "mar/2015", fontsize=13, color=GRAY, ha="right"); a.text(30, -1.8, "teste = últimos 9 meses,\nnunca vistos no treino", ha="center", fontsize=13)
save(f, "splits.png")
# 4 classificacao
B, M = R["binary"], R["multiclass"]; modes = ["random", "spatial", "temporal"]; mn = ["aleatório", "espacial", "temporal"]
f, ax = plt.subplots(1, 2, figsize=(12, 4.4)); MC = {"MLP": TERRA, "RandomForest": MG, "LogReg": BLUE}; LB = {"MLP": "MLP", "RandomForest": "Random Forest", "LogReg": "Reg. logística"}
for a, src, key, t, yl in ((ax[0], B, "roc_auc", "ROC-AUC · binário (teste)", (.5, .8)), (ax[1], M, "f1_macro", "F1 macro · grupo taxonômico (teste)", (.2, .47))):
    for k, m in enumerate(MC):
        vals = [src[s][m]["test"][key] for s in modes]; bs = a.bar(np.arange(3) + (k - 1) * .26, vals, .24, color=MC[m], label=LB[m])
        for b_, x in zip(bs, vals): a.text(b_.get_x() + b_.get_width() / 2, x + .004, fc(x), ha="center", fontsize=12)
    a.set_xticks(range(3)); a.set_xticklabels(mn); a.set_ylim(*yl); clean(a, t)
ax[0].legend(ncol=3, frameon=False, fontsize=12, loc="upper right"); ax[0].axhline(.5, color=GRAY, ls=":")
save(f, "classif.png")
# 5 regressao
RU = R["regression_units"]; f, a = plt.subplots(figsize=(8.5, 4.6)); cl = [BLUE, MG, TERRA]
for k, m in enumerate(modes):
    vals = [max(RU[u][m][x]["r2"] for x in ("MLP", "RandomForest", "LinearReg")) for u in ("1m", "3m", "12m")]; bs = a.bar(np.arange(3) + (k - 1) * .27, vals, .25, color=cl[k], label=f"split {mn[k]}")
    for b_, x in zip(bs, vals): a.text(b_.get_x() + b_.get_width() / 2, max(x, 0) + .012, fc(x), ha="center", fontsize=12)
a.set_xticks(range(3)); a.set_xticklabels(["mês", "trimestre", "ano de campo"]); a.axhline(0, color=INK, lw=1); a.set_ylim(-.06, .56); a.legend(frameon=False, fontsize=13, loc="upper left"); clean(a, "Melhor R² entre os modelos, por unidade temporal"); save(f, "regress.png")
# 6 overfitting (A x C recalculados)
from rodofauna import experiments as ex
from rodofauna.models import MLPTrainer
g, idx, X, _ = ex.prepare_cell_split(G["build_cell_month"](G["_D"]["all"], G["_D"]["wild"]) if "build_cell_month" in G else None, "spatial", 42) if False else (None,) * 4
from rodofauna.features import build_cell_month
grid = build_cell_month(G["_D"]["all"], G["_D"]["wild"]); g, idx, X, _ = ex.prepare_cell_split(grid, "spatial", 42); y = {k: g.loc[idx[k], "y"].to_numpy() for k in idx}
f, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True); gaps = {}
for a, (n, cfg, t) in zip(ax, (("A", dict(patience=None), "Sem regularização"), ("C", dict(patience=10), "Com early stopping"))):
    p = ex.mlp_params_default("clf"); p.update(hidden=(128, 64, 32), alpha=0.0, max_epochs=150, lr=1e-3, **cfg)
    m = MLPTrainer(seed=42, **p).fit(X["train"], y["train"], X["val"], y["val"]); h = m.history; e = np.arange(1, len(h["val_loss"]) + 1)
    a.plot(e, h["train_loss"], color=BLUE, lw=2.5, label="treino"); a.plot(e, h["val_loss"], color=OCH, lw=2.5, label="validação")
    i = m.best_epoch - 1 if cfg["patience"] else -1; gaps[n] = h["val_loss"][i] - h["train_loss"][i]
    a.set_xlabel("época"); clean(a, f"{t}: diferença val − treino = {fc(gaps[n])}"); a.legend(frameon=False)
ax[0].set_ylabel("loss"); save(f, "overfit.png"); print("gaps", gaps)
# 7 optuna
t = pd.read_csv("results/metrics/optuna_bin_trials.csv"); f, a = plt.subplots(figsize=(6, 4.2)); a.scatter(t.number + 1, t.value, c=BLUE, s=35); a.plot(t.number + 1, t.value.cummax(), c=TERRA, lw=2.5, label="melhor até agora")
a.set_xlabel("trial"); a.set_ylabel("ROC-AUC (validação)"); a.legend(frameon=False); clean(a, "Optuna: 25 trials"); save(f, "optuna.png")
# 8 importancia
imp = R["binary"]["spatial"]["importance_rf"]; pt = {"nbr_rate_1km": "vizinhança 1 km", "nbr_rate_3km": "vizinhança 3 km", "month_sin": "mês (seno)", "month_cos": "mês (cosseno)", "x_c": "coordenada x", "y_c": "coordenada y", "dry": "estação seca"}
top = [(pt[k], v_) for k, v_ in sorted(imp.items(), key=lambda kv: -kv[1]) if k in pt][:7][::-1]; f, a = plt.subplots(figsize=(6, 4.2))
a.barh([k for k, _ in top], [v_ for _, v_ in top], color=[OCH if "viz" in k else (BLUE if ("mês" in k or "seca" in k) else MG) for k, _ in top]); clean(a, "Importância (Random Forest)"); save(f, "importance.png")
# 9 fauna
f = plt.figure(figsize=(9, 2.4), dpi=100); a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, 900); a.set_ylim(240, 0); a.axis("off")
for i, (fn, lab, c) in enumerate(((G["bird"], "Aves", BLUE), (G["mammal"], "Mamíferos", TERRA), (G["snake"], "Répteis", "#2E7D32"), (G["frog"], "Anfíbios", "#E39B25"))): G["badge"](a, 110 + i * 227, 100, 72, fn, lab, c)
f.savefig(OUT / "fauna.png", dpi=150, facecolor=BG); plt.close(f)
print(sorted(p.name for p in OUT.glob("*.png")))
