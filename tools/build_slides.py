"""Gera 8 slides (PNG 1920x1080), um por bloco do roteiro do video, com arte vetorial propria + figuras reais do projeto.
Uso (raiz do projeto): python tools/build_slides.py   -> slides/slide_1.png ... slide_8.png
"""
import json, sys, textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, FancyArrowPatch
from PIL import Image

sys.path.insert(0, "src")
from rodofauna.io import clean_dataset, load_raw
from rodofauna.features import build_records, make_split

for f in fm.findSystemFonts():
    if "Carlito" in f:
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Carlito"

R = json.load(open("results/metrics/resultados.json"))
FIG = Path("results/figures")
OUT = Path("slides"); OUT.mkdir(exist_ok=True)
W, H = 1920, 1080
BG, DG, MG, OCH, TERRA, BLUE, GRAY, INK = "#F7F2E8", "#1F3D2B", "#3F7D4E", "#D9A441", "#C0504D", "#3B6EA5", "#5B5B5B", "#222222"
MODEL_C = {"MLP": TERRA, "RandomForest": MG, "LogReg": BLUE, "LinearReg": BLUE}
fc = lambda x: f"{x:.2f}".replace(".", ",")


# ------------------------------------------------------------------ helpers
def new(tag, title, n, sub=None, tsize=46):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, color=BG, zorder=0))
    ax.add_patch(Rectangle((0, 0), 26, H, color=DG, zorder=1))
    ax.add_patch(FancyBboxPatch((70, 42), 40 + 15.5 * len(tag), 44, boxstyle="round,pad=0,rounding_size=22", color=OCH, zorder=2))
    ax.text(90, 64, tag, fontsize=19, fontweight="bold", color=DG, va="center", zorder=3)
    ax.text(70, 150, title, fontsize=tsize, fontweight="bold", color=DG, va="center", zorder=3, linespacing=1.05)
    if sub:
        ax.text(72, 232 if "\n" not in title else 262, sub, fontsize=24, color=GRAY, va="center", zorder=3)
    ax.text(70, H - 34, "RodoFauna/IBRAM-DF  ·  Predição de atropelamentos de fauna  ·  UFSM — Inteligência Artificial", fontsize=15, color=GRAY, va="center")
    ax.text(W - 60, H - 34, f"{n}/8", fontsize=17, color=GRAY, ha="right", va="center", fontweight="bold")
    return fig, ax


def card(ax, x, y, w, h, color="white", z=2):
    ax.add_patch(FancyBboxPatch((x + 6, y + 8), w, h, boxstyle="round,pad=0,rounding_size=20", color="#00000018", zorder=z))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=20", fc=color, ec="#D8D2C4", lw=1.5, zorder=z + .1))


def pic(ax, path, x, y, w, pad=14, title=None, crop_top=0):
    """Figura do projeto dentro de um cartao branco; devolve a altura total."""
    im = Image.open(path)
    if crop_top:
        im = im.crop((0, crop_top, im.width, im.height))
    ar = im.height / im.width
    th = 40 if title else 0
    h = w * ar + 2 * pad + th
    card(ax, x, y, w, h)
    if title:
        ax.text(x + pad + 6, y + 26, title, fontsize=17, color=GRAY, va="center", fontweight="bold", zorder=5)
    ax.imshow(np.asarray(im), extent=(x + pad, x + w - pad, y + h - pad, y + pad + th), zorder=5, aspect="auto")
    return h


def stat(ax, x, y, big, small, color=TERRA, bs=76, ss=21, width=24):
    ax.text(x, y, big, fontsize=bs, fontweight="bold", color=color, va="center", zorder=5)
    ax.text(x + 2, y + 62, "\n".join(textwrap.wrap(small, width)), fontsize=ss, color=INK, va="top", zorder=5, linespacing=1.1)


def bullets(ax, x, y, items, size=23, width=38, gap=14, color=INK, dot=MG):
    for t in items:
        lines = textwrap.wrap(t, width)
        ax.add_patch(Circle((x + 7, y + 13), 7, color=dot, zorder=5))
        ax.text(x + 30, y, "\n".join(lines), fontsize=size, color=color, va="top", zorder=5, linespacing=1.12)
        y += len(lines) * size * 1.62 + gap


def chart_axes(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def style(a, title):
    a.set_title(title, fontsize=19, color=DG, fontweight="bold", loc="left")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(labelsize=16); a.set_facecolor("white")


def hills(ax, y0=H, color=MG, alpha=.35, amp=70, seed=0, x0=0, x1=W):
    xs = np.linspace(x0, x1, 200)
    ys = y0 - amp * (0.55 + 0.45 * np.sin(xs / 210 + seed)) - 30 * np.sin(xs / 90 + seed * 2)
    ax.add_patch(Polygon(np.c_[np.r_[xs, x1, x0], np.r_[ys, H, H]], color=color, alpha=alpha, zorder=1, lw=0))


# --------------------------------------------------------- vector animal art
def bird(ax, cx, cy, u, c=BLUE):
    z = 6
    ax.add_patch(Polygon([(cx - .6 * u, cy + .1 * u), (cx - 1.5 * u, cy - .15 * u), (cx - 1.35 * u, cy + .4 * u)], color=c, zorder=z))
    ax.add_patch(Ellipse((cx, cy + .1 * u), 1.5 * u, .9 * u, angle=-15, color=c, zorder=z))
    ax.add_patch(Circle((cx + .72 * u, cy - .38 * u), .32 * u, color=c, zorder=z))
    ax.add_patch(Polygon([(cx + .98 * u, cy - .46 * u), (cx + 1.42 * u, cy - .32 * u), (cx + .98 * u, cy - .22 * u)], color=OCH, zorder=z))
    ax.add_patch(Ellipse((cx - .1 * u, cy + .12 * u), .85 * u, .45 * u, angle=-25, color="white", alpha=.35, zorder=z + .1))
    ax.add_patch(Circle((cx + .8 * u, cy - .42 * u), .06 * u, color="white", zorder=z + .1))
    for dx in (-.1, .15):
        ax.plot([cx + dx * u, cx + dx * u], [cy + .5 * u, cy + .95 * u], color=c, lw=.07 * u, zorder=z)


def mammal(ax, cx, cy, u, c=TERRA):
    z = 6
    ax.add_patch(Polygon([(cx - .85 * u, cy - .1 * u), (cx - 1.6 * u, cy - .55 * u), (cx - 1.55 * u, cy + .25 * u)], color=c, zorder=z))
    ax.add_patch(Ellipse((cx, cy), 1.9 * u, .8 * u, color=c, zorder=z))
    for dx in (-.65, -.35, .4, .7):
        ax.add_patch(Rectangle((cx + dx * u - .07 * u, cy + .25 * u), .14 * u, .85 * u, color=c, zorder=z))
    ax.add_patch(Polygon([(cx + .7 * u, cy - .15 * u), (cx + 1.0 * u, cy - .75 * u), (cx + 1.2 * u, cy - .1 * u)], color=c, zorder=z))
    ax.add_patch(Circle((cx + 1.1 * u, cy - .35 * u), .36 * u, color=c, zorder=z))
    ax.add_patch(Polygon([(cx + 1.3 * u, cy - .45 * u), (cx + 1.85 * u, cy - .25 * u), (cx + 1.3 * u, cy - .1 * u)], color=c, zorder=z))
    ax.add_patch(Polygon([(cx + 1.0 * u, cy - .62 * u), (cx + 1.08 * u, cy - 1.0 * u), (cx + 1.3 * u, cy - .62 * u)], color=c, zorder=z))
    ax.add_patch(Circle((cx + 1.28 * u, cy - .4 * u), .05 * u, color="white", zorder=z + .1))
    ax.add_patch(Circle((cx + 1.82 * u, cy - .25 * u), .06 * u, color=INK, zorder=z + .1))


def snake(ax, cx, cy, u, c=MG):
    xs = np.linspace(-1.7, 1.2, 80)
    ys = .35 * np.sin(xs * 3.2)
    ax.plot(cx + xs * u, cy + ys * u, color=c, lw=.42 * u, solid_capstyle="round", zorder=6)
    ax.plot(cx + xs * u, cy + ys * u, color="white", lw=.07 * u, ls=(0, (1, 2.4)), alpha=.6, zorder=7)
    hx, hy = cx + 1.25 * u, cy + ys[-1] * u
    ax.add_patch(Ellipse((hx, hy), .75 * u, .5 * u, color=c, zorder=6))
    ax.add_patch(Circle((hx + .1 * u, hy - .1 * u), .06 * u, color="white", zorder=8))
    ax.plot([hx + .35 * u, hx + .75 * u], [hy, hy], color=TERRA, lw=.05 * u, zorder=6)


def frog(ax, cx, cy, u, c="#6AA84F"):
    z = 6
    ax.add_patch(Ellipse((cx - .3 * u, cy + .55 * u), .9 * u, .45 * u, angle=25, color=c, zorder=z))
    ax.add_patch(Ellipse((cx + .55 * u, cy + .6 * u), .8 * u, .4 * u, angle=-20, color=c, zorder=z))
    ax.add_patch(Ellipse((cx, cy), 1.5 * u, 1.05 * u, color=c, zorder=z))
    ax.add_patch(Ellipse((cx, cy + .2 * u), .95 * u, .5 * u, color="#EAF3D5", alpha=.8, zorder=z + .1))
    for dx in (-.4, .4):
        ax.add_patch(Circle((cx + dx * u, cy - .55 * u), .26 * u, color=c, zorder=z))
        ax.add_patch(Circle((cx + dx * u, cy - .57 * u), .15 * u, color="white", zorder=z + .1))
        ax.add_patch(Circle((cx + dx * u, cy - .57 * u), .07 * u, color=INK, zorder=z + .2))


def badge(ax, x, y, r, fn, label, bgc):
    ax.add_patch(Circle((x, y), r, color=bgc, alpha=.22, zorder=4))
    ax.add_patch(Circle((x, y), r, fc="none", ec=bgc, lw=3, zorder=4))
    fn(ax, x, y + r * .06, r * .42)
    ax.text(x, y + r + 26, label, ha="center", fontsize=19, fontweight="bold", color=INK, zorder=5)


def road_sign(ax, cx, cy, s):
    ax.add_patch(Rectangle((cx - 5, cy), 10, s * 1.5, color="#777", zorder=5))
    ax.add_patch(Polygon([(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)], fc="#F2C230", ec=INK, lw=5, zorder=6))
    mammal(ax, cx - s * .02, cy - s * .08, s * .27, INK)


def car(ax, x, y, s, c=TERRA):
    ax.add_patch(FancyBboxPatch((x, y), 2.2 * s, .6 * s, boxstyle="round,pad=0,rounding_size=%f" % (.2 * s), color=c, zorder=6))
    ax.add_patch(Polygon([(x + .5 * s, y), (x + .75 * s, y - .45 * s), (x + 1.55 * s, y - .45 * s), (x + 1.8 * s, y)], color=c, zorder=6))
    ax.add_patch(Polygon([(x + .62 * s, y - .02 * s), (x + .82 * s, y - .38 * s), (x + 1.12 * s, y - .38 * s), (x + 1.12 * s, y - .02 * s)], color="#CFE8F5", zorder=7))
    ax.add_patch(Polygon([(x + 1.2 * s, y - .02 * s), (x + 1.2 * s, y - .38 * s), (x + 1.5 * s, y - .38 * s), (x + 1.7 * s, y - .02 * s)], color="#CFE8F5", zorder=7))
    for dx in (.5, 1.7):
        ax.add_patch(Circle((x + dx * s, y + .62 * s), .24 * s, color=INK, zorder=7))
        ax.add_patch(Circle((x + dx * s, y + .62 * s), .1 * s, color="#BBB", zorder=8))


def road_strip(ax, y, x0=0, x1=W, h=70):
    ax.add_patch(Rectangle((x0, y), x1 - x0, h, color="#4A4A4A", zorder=3))
    ax.plot([x0, x1], [y + h / 2] * 2, color="white", lw=4, ls=(0, (8, 8)), zorder=4)


# ------------------------------------------------------------------ SLIDE 1
def s1():
    fig, ax = new("1 · PROBLEMA", "Dá para prever onde e quando\na fauna silvestre é atropelada?", 1, tsize=50)
    ax.text(72, 276, "Projeto RodoFauna · IBRAM/DF · rodovias do Distrito Federal, 2010–2015", fontsize=25, color=GRAY, va="center", zorder=5)
    hills(ax, 1000, MG, .30, 90, 0.5); hills(ax, 1040, DG, .35, 70, 2)
    stat(ax, 80, 400, "4.422", "atropelamentos de fauna silvestre registrados", TERRA)
    stat(ax, 80, 600, "4", "trechos rodoviários monitorados", MG)
    stat(ax, 80, 800, "60", "meses de campo (abr/2010 a mar/2015)", BLUE)
    pic(ax, FIG / "eda/espacial.png", 560, 350, 1290, title="Onde ocorrem os atropelamentos (coordenadas UTM reais)")
    for i, (fn, lab, col) in enumerate(((bird, "Aves", BLUE), (mammal, "Mamíferos", TERRA), (snake, "Répteis", MG), (frog, "Anfíbios", "#6AA84F"))):
        badge(ax, 1040 + i * 210, 905, 62, fn, lab, col)
    ax.text(72, 985, "[seu nome] · Inteligência Artificial · UFSM", fontsize=22, color=DG, fontweight="bold", va="center", zorder=5)
    road_sign(ax, 640, 905, 54)
    fig.savefig(OUT / "slide_1.png"); plt.close(fig)


# ------------------------------------------------------------------ SLIDE 2
def s2():
    fig, ax = new("2 · DADOS", "Os dados: um erro escondido e três padrões", 2)
    card(ax, 70, 230, 760, 300, "#FFF8EC")
    ax.text(100, 262, "Achado nº 1: o arquivo vinha duplicado", fontsize=26, fontweight="bold", color=TERRA, va="center", zorder=5)
    for k, (x, wd, lab, col) in enumerate(((100, 330, "10.328 linhas", GRAY), (540, 165, "5.164 únicos", MG))):
        ax.add_patch(FancyBboxPatch((x, 330), wd, 110, boxstyle="round,pad=0,rounding_size=14", color=col, zorder=5))
        ax.text(x + wd / 2, 385, lab.replace(" ", "\n", 1), fontsize=27, color="white", fontweight="bold", ha="center", va="center", zorder=6, linespacing=1.05)
    ax.add_patch(FancyArrowPatch((440, 385), (530, 385), arrowstyle="-|>", mutation_scale=34, color=INK, lw=4, zorder=6))
    ax.text(455, 360, "÷ 2", fontsize=22, fontweight="bold", color=INK, ha="center", zorder=7)
    ax.text(100, 485, "Sem remover, a cópia de um registro cairia\nno treino e a outra no teste (vazamento).", fontsize=21, color=INK, va="center", zorder=5, linespacing=1.15)
    stat(ax, 90, 610, "68%", "dos registros são aves; anfíbios, só 6%", BLUE, 66, 20, 22)
    stat(ax, 470, 610, "33%", "dos atropelamentos em 10% das células de 500 m", TERRA, 66, 20, 22)
    card(ax, 70, 830, 760, 150, "#EAF3E7")
    ax.add_patch(Polygon([(112, 945), (150, 870), (188, 945)], fc="#F2C230", ec=INK, lw=3, zorder=6))
    ax.text(150, 925, "!", fontsize=30, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    ax.text(215, 905, "80% dos registros caem em segundas e quintas:\né o calendário de campo, não o risco.", fontsize=22, color=INK, va="center", zorder=5, linespacing=1.15)
    h1 = pic(ax, FIG / "eda/temporal.png", 870, 230, 980, title="Registros por ano, mês (laranja = estação seca) e dia da semana")
    pic(ax, FIG / "eda/classes.png", 870, 230 + h1 + 24, 500, title="Classes taxonômicas")
    stat(ax, 1420, 230 + h1 + 80, "3×", "mais registros por mês no período chuvoso que no seco", MG, 70, 21, 26)
    fig.savefig(OUT / "slide_2.png"); plt.close(fig)


# ------------------------------------------------------------------ SLIDE 3
def split_maps():
    D = clean_dataset(load_raw("data/raw/rodofauna_ibram.csv"))
    rec, _ = build_records(D["wild"], ["birds", "mammals", "reptiles", "amphibians"])
    return rec, make_split(rec, "random", 42, strat=rec["classe"]), make_split(rec, "spatial", 42)


def s3():
    fig, ax = new("3 · METODOLOGIA", "Metodologia: como evitar resultados otimistas", 3)
    rec, sr, ss = split_maps()
    cols = {"train": MG, "val": OCH, "test": TERRA}
    titles = ["Aleatório — vizinhos nos dois lados", "Espacial — blocos de 5 km inteiros", "Temporal — passado → futuro"]
    for i in range(3):
        x0 = 70 + i * 600
        card(ax, x0, 215, 570, 520)
        ax.text(x0 + 25, 250, titles[i], fontsize=22, fontweight="bold", color=DG, va="center", zorder=6)
    for i, sp in enumerate((sr, ss)):
        a = chart_axes(fig, 70 + i * 600 + 20, 275, 530, 440); a.set_zorder(6); a.axis("off"); a.set_aspect("equal")
        for k in ("train", "val", "test"):
            d = rec.loc[sp[k]]
            a.scatter(d["x"], d["y"], s=7, c=cols[k], alpha=.8, linewidths=0)
    a = chart_axes(fig, 70 + 1200 + 25, 300, 520, 380); a.set_zorder(6); a.axis("off"); a.set_xlim(-5, 65); a.set_ylim(-3, 7)
    for k, (s0, e0, c, lab) in {"train": (0, 42, MG, "treino 70%"), "val": (42, 51, OCH, "val. 15%"), "test": (51, 60, TERRA, "teste 15%")}.items():
        a.add_patch(Rectangle((s0, 1.8), e0 - s0, 1.6, color=c)); a.text((s0 + e0) / 2, 4.1 if k != "val" else 4.9, lab, ha="center", fontsize=15, color=INK, fontweight="bold")
    for m, lab in ((0, "abr/2010"), (60, "mar/2015")):
        a.text(m, 0.6, lab, ha="center" if m else "left", fontsize=15, color=GRAY)
    a.text(30, -1.6, "teste = últimos 9 meses,\nnunca vistos no treino", ha="center", fontsize=16, color=INK)
    for j, (lab, c) in enumerate((("treino", MG), ("validação", OCH), ("teste", TERRA))):
        ax.add_patch(Circle((130 + j * 190, 770), 11, color=c, zorder=6)); ax.text(152 + j * 190, 770, lab, fontsize=19, va="center", zorder=6)
    ax.text(720, 770, "Mesmos dados para todos os modelos · o teste nunca escolhe hiperparâmetros", fontsize=19, color=GRAY, va="center", zorder=6)
    # unidade de analise
    card(ax, 70, 810, 880, 190, "#EAF3E7")
    ax.text(100, 840, "Unidade de análise: célula de 500 m × mês", fontsize=24, fontweight="bold", color=DG, va="center", zorder=6)
    for i in range(6):
        for j in range(3):
            pos = (i, j) in ((1, 1), (3, 0), (4, 2))
            ax.add_patch(Rectangle((110 + i * 52, 870 + j * 40), 48, 36, fc=TERRA if pos else "white", ec=GRAY, lw=1.5, zorder=6))
    ax.text(450, 900, "1 = ≥ 1 atropelamento no mês\n0 = nenhum registro observado\n(não significa risco zero)", fontsize=19, color=INK, va="center", zorder=6, linespacing=1.2)
    card(ax, 980, 810, 870, 190, "#FFF8EC")
    ax.text(1010, 840, "Sem vazamento do alvo", fontsize=24, fontweight="bold", color=TERRA, va="center", zorder=6)
    ax.text(1010, 925, "Taxa de atropelamento das células vizinhas (1 e 3 km):\ncalculada só com dados de treino e excluindo a própria\ncélula. Padronização e one-hot ajustados no treino.", fontsize=19, color=INK, va="center", zorder=6, linespacing=1.25)
    fig.savefig(OUT / "slide_3.png"); plt.close(fig)


# ------------------------------------------------------------------ SLIDE 4
def s4():
    fig, ax = new("4 · CLASSIFICAÇÃO", "Classificação: o split muda a conclusão", 4)
    B, M = R["binary"], R["multiclass"]
    ax.text(80, 350, "ROC-AUC da MLP (binário)", fontsize=26, color=GRAY, va="center", zorder=5)
    ax.text(80, 470, f"{fc(B['random']['MLP']['test']['roc_auc'])}  →  {fc(B['spatial']['MLP']['test']['roc_auc'])}", fontsize=84, fontweight="bold", color=TERRA, va="center", zorder=5)
    ax.text(84, 565, "split aleatório → split espacial", fontsize=26, color=INK, va="center", zorder=5)
    card(ax, 70, 640, 740, 150, "#FFF8EC")
    ax.text(100, 680, "Acurácia engana", fontsize=26, fontweight="bold", color=TERRA, va="center", zorder=6)
    ax.text(100, 735, "Só 14–17% são positivos: sempre responder “não”\njá dá 83–86% de acurácia (e recall zero).", fontsize=21, va="center", zorder=6, linespacing=1.2)
    card(ax, 70, 815, 740, 165, "#EAF3E7")
    ax.text(100, 855, "A MLP não superou os métodos clássicos", fontsize=26, fontweight="bold", color=DG, va="center", zorder=6)
    ax.text(100, 925, "Regressão logística: AUC 0,71 aleatório e 0,71 espacial.\nRandom Forest e MLP perdem ao mudar de região.", fontsize=21, va="center", zorder=6, linespacing=1.2)
    modes, mn = ["random", "spatial", "temporal"], ["aleatório", "espacial", "temporal"]
    for (ytop, hh, title, src, key, ylim) in ((230, 360, "ROC-AUC — classificação binária (teste)", B, "roc_auc", (0.5, 0.8)),
                                              (640, 340, "F1 macro — grupo taxonômico (teste)", M, "f1_macro", (0.2, 0.47))):
        card(ax, 870, ytop, 980, hh)
        a = chart_axes(fig, 920, ytop + 50, 900, hh - 85); a.set_zorder(6); style(a, title)
        for k, mod in enumerate(("MLP", "RandomForest", "LogReg")):
            vals = [src[m][mod]["test"][key] for m in modes]
            bars = a.bar(np.arange(3) + (k - 1) * .26, vals, .24, color=MODEL_C[mod], label={"RandomForest": "Random Forest", "LogReg": "Reg. logística"}.get(mod, mod))
            for b, v in zip(bars, vals):
                a.text(b.get_x() + b.get_width() / 2, v + .004, fc(v), ha="center", fontsize=14, color=INK)
        a.set_xticks(range(3)); a.set_xticklabels(mn, fontsize=17); a.set_ylim(*ylim)
        if key == "roc_auc":
            a.legend(ncol=3, fontsize=15, frameon=False, loc="upper right")
            a.axhline(.5, color=GRAY, ls=":", lw=1.5)
    fig.savefig(OUT / "slide_4.png"); plt.close(fig)


# ------------------------------------------------------------------ SLIDE 5
def s5():
    fig, ax = new("5 · REGRESSÃO", "Regressão: nº de atropelamentos por célula e mês", 5)
    RU = R["regression_units"]
    stat(ax, 80, 330, "83%", "das células-mês têm zero atropelamentos: a contagem é esparsa", TERRA, 86, 23, 30)
    stat(ax, 80, 540, "R² ≈ 0", "fora da amostra (splits espacial e temporal): prever a média rende o mesmo", MG, 70, 23, 30)
    pic(ax, FIG / "regression/spatial_MLP_real_pred_resid.png", 70, 740, 740, title="MLP, split espacial: real × previsto e resíduos")
    card(ax, 870, 230, 980, 740)
    a = chart_axes(fig, 930, 300, 880, 520); a.set_zorder(6)
    style(a, "Melhor R² entre os modelos, por unidade temporal")
    modes, mn, cl = ["random", "spatial", "temporal"], ["aleatório", "espacial", "temporal"], [BLUE, MG, TERRA]
    units = [("1m", "mês"), ("3m", "trimestre"), ("12m", "ano de campo")]
    for k, m in enumerate(modes):
        vals = [max(RU[u][m][mod]["r2"] for mod in ("MLP", "RandomForest", "LinearReg")) for u, _ in units]
        bars = a.bar(np.arange(3) + (k - 1) * .27, vals, .25, color=cl[k], label=f"split {mn[k]}")
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, v + (.012 if v >= 0 else -.045), fc(v), ha="center", fontsize=14)
    a.set_xticks(range(3)); a.set_xticklabels([n for _, n in units], fontsize=18); a.axhline(0, color=INK, lw=1.2); a.legend(fontsize=16, frameon=False, loc="upper left")
    ax.text(930, 860, "Agregar parece ajudar, mas só no split aleatório: o ganho vem de\ndecorar quais células são hotspots.", fontsize=23, color=INK, va="center", zorder=6, linespacing=1.2)
    ax.text(930, 930, "Decisão: manter o mês (preserva sazonalidade, 17.940 exemplos).", fontsize=23, fontweight="bold", color=DG, va="center", zorder=6)
    fig.savefig(OUT / "slide_5.png"); plt.close(fig)


# ------------------------------------------------------------------ SLIDE 6
def s6():
    fig, ax = new("6 · OPTUNA E OVERFITTING", "Optuna e overfitting: parar cedo vale mais que refinar", 6)
    rb = R["regularization"]["bin"]; A_, C_ = rb["A_sem_regularizacao"], rb["C_early_stopping"]
    ob = R["optuna"]["bin"]
    stat(ax, 80, 330, f"{fc(A_['gap_val_minus_train'])} → {fc(C_['gap_val_minus_train'])}", "diferença validação − treino (loss) sem e com early stopping", TERRA, 66, 21, 30)
    stat(ax, 700, 330, f"{A_['fit_time_s'] / C_['fit_time_s']:.0f}×".replace(".", ","), "treino mais rápido com early stopping", MG, 66, 21, 22)
    stat(ax, 1060, 330, f"{fc(ob['baseline']['test']['roc_auc'])} → {fc(ob['optimized']['test']['roc_auc'])}", "ROC-AUC de teste com Optuna (25 trials)", BLUE, 66, 21, 28)
    pic(ax, FIG / "regularization/bin_curves.png", 70, 480, 1780, title="Loss de treino × validação — A: sem regularização · B: L2 · C: early stopping · D: L2 + early stopping · E: rede pequena")
    card(ax, 70, 830, 870, 150, "#FFF8EC")
    ax.text(100, 868, "Ressalva honesta", fontsize=24, fontweight="bold", color=TERRA, va="center", zorder=6)
    ax.text(100, 925, "Quase todo o ganho do Optuna vem do early stopping (fixo nos\ntrials); os 25 trials ficam numa faixa estreita de validação.", fontsize=20, va="center", zorder=6, linespacing=1.2)
    card(ax, 980, 830, 870, 150, "#EAF3E7")
    ax.text(1010, 868, "Mais complexidade ≠ melhor", fontsize=24, fontweight="bold", color=DG, va="center", zorder=6)
    ax.text(1010, 925, "A rede 128-64-32 decora o treino; a de 16 neurônios fica\nigual no teste. Dropout: não existe no scikit-learn.", fontsize=20, va="center", zorder=6, linespacing=1.2)
    fig.savefig(OUT / "slide_6.png"); plt.close(fig)


# ------------------------------------------------------------------ SLIDE 7
def s7():
    fig, ax = new("7 · DISCUSSÃO", "Discussão: o que importa, o que limita, o que fazer", 7)
    xs = [70, 680, 1290]; wd = 560
    heads = [("Atributos mais ligados ao risco", DG, "A"), ("Limitações dos dados", TERRA, "B"), ("Uso para hotspots", BLUE, "C")]
    for x, (h, c, who) in zip(xs, heads):
        card(ax, x, 230, wd, 740)
        ax.add_patch(FancyBboxPatch((x, 230), wd, 78, boxstyle="round,pad=0,rounding_size=20", color=c, zorder=5))
        ax.text(x + 25, 269, h, fontsize=26, fontweight="bold", color="white", va="center", zorder=6)
    bullets(ax, xs[0] + 25, 335, ["Sazonalidade: 22% das células com atropelamento no chuvoso × 10% no seco",
                                  "Localização e vizinhança: hotspots persistentes entre anos",
                                  "UC pesa pouco com a localização controlada"], 21, 36, 10)
    pic(ax, FIG / "binary/importance_rf.png", xs[0] + 20, 680, wd - 40, pad=8)
    bullets(ax, xs[1] + 25, 335, ["Só ocorrências: sem esforço de amostragem nem km percorridos",
                                  "Negativos são “nenhum registro observado”",
                                  "Animais pequenos sub-registrados; um só tiziu = 28% dos casos",
                                  "Só 4 rodovias e 5 anos; sem tráfego, velocidade ou uso do solo"], 21, 36, 12, dot=TERRA)
    bullets(ax, xs[2] + 25, 335, ["Ranquear células por risco previsto para o mês seguinte",
                                  "Priorizar sinalização, redutores e passagens de fauna",
                                  "Reforço sazonal de outubro a março",
                                  "Próximo passo: tráfego (DER-DF), uso do solo, chuva (INMET) e histórico passado da célula"], 21, 36, 12, dot=BLUE)
    road_strip(ax, 905, 1310, 1840, 50); car(ax, 1335, 880, 34, TERRA); road_sign(ax, 1700, 822, 36)
    fig.savefig(OUT / "slide_7.png"); plt.close(fig)


# ------------------------------------------------------------------ SLIDE 8
def s8():
    fig, ax = new("8 · CONCLUSÕES", "Conclusões", 8, tsize=56)
    hills(ax, 1010, MG, .30, 90, 1.0); hills(ax, 1050, DG, .35, 70, 3)
    items = [("1", "A divisão dos dados muda a conclusão", "MLP: AUC 0,74 (aleatório) → 0,61 (espacial)", TERRA),
             ("2", "A MLP não superou os métodos tradicionais", "Regressão logística foi a mais estável fora da amostra", MG),
             ("3", "Overfitting é rápido; early stopping é a técnica mais eficaz", "Gap 0,51 → 0,08 e treino 13× mais rápido", BLUE),
             ("4", "O sinal existe, mas é modesto", "Sazonalidade e vizinhança; a regressão não generaliza (R² ≈ 0)", OCH)]
    for i, (n, t, s, c) in enumerate(items):
        y = 250 + i * 150
        card(ax, 70, y, 1060, 128)
        ax.add_patch(Circle((135, y + 64), 38, color=c, zorder=6)); ax.text(135, y + 62, n, fontsize=40, fontweight="bold", color="white", ha="center", va="center", zorder=7)
        ax.text(200, y + 40, t, fontsize=27, fontweight="bold", color=DG, va="center", zorder=6)
        ax.text(200, y + 90, s, fontsize=21, color=GRAY, va="center", zorder=6)
    card(ax, 1180, 250, 670, 440, "#1F3D2B")
    code = "rodofauna-ml/\n├─ main.py\n├─ setup_env.sh · run_all.sh\n├─ src/rodofauna/\n│   ├─ io · features · eda\n│   ├─ models · experiments\n├─ data/raw/  (base IBRAM)\n├─ results/   (métricas, figuras)\n└─ report/    (relatório, roteiro)"
    ax.text(1210, 270, code, fontsize=20, color="#EAF3E7", family="DejaVu Sans Mono", va="top", zorder=6, linespacing=1.45)
    ax.text(1515, 722, "python main.py --data data/raw/rodofauna_ibram.csv", fontsize=15, color=GRAY, ha="center", family="DejaVu Sans Mono", va="center", zorder=6)
    ax.text(1515, 800, "Obrigado!", fontsize=60, fontweight="bold", color=DG, ha="center", va="center", zorder=6)
    ax.text(1515, 850, "Código, dados e relatório no zip", fontsize=21, color=GRAY, ha="center", va="center", zorder=6)
    for i, (fn, col) in enumerate(((bird, BLUE), (mammal, TERRA), (snake, "#2E7D32"), (frog, "#6AA84F"))):
        fn(ax, 230 + i * 230, 905, 30, col)
    road_sign(ax, 1180, 905, 40)
    fig.savefig(OUT / "slide_8.png"); plt.close(fig)



# ===================== versoes revisadas (sobrescrevem as anteriores) =====================
_D = clean_dataset(load_raw("data/raw/rodofauna_ibram.csv"))
from rodofauna.features import add_time_features
WILD = add_time_features(_D["wild"])
CLS = [("birds", "Aves", BLUE), ("reptiles", "Répteis", "#2E7D32"), ("mammals", "Mamíferos", TERRA), ("amphibians", "Anfíbios", "#E39B25")]


def s1():
    fig, ax = new("1 · PROBLEMA", "Dá para prever onde e quando\na fauna silvestre é atropelada?", 1, tsize=50)
    ax.text(72, 276, "Projeto RodoFauna · IBRAM/DF · rodovias do Distrito Federal, 2010–2015", fontsize=25, color=GRAY, va="center", zorder=5)
    hills(ax, 1000, MG, .30, 90, 0.5); hills(ax, 1040, DG, .35, 70, 2)
    stat(ax, 80, 390, "4.422", "atropelamentos de fauna silvestre registrados", TERRA)
    stat(ax, 80, 590, "4", "trechos rodoviários monitorados", MG)
    stat(ax, 80, 790, "60", "meses de campo (abr/2010 a mar/2015)", BLUE)
    card(ax, 640, 320, 1210, 520)
    ax.text(670, 352, "Onde ocorrem os atropelamentos (coordenadas UTM reais)", fontsize=21, fontweight="bold", color=GRAY, va="center", zorder=6)
    a1 = chart_axes(fig, 660, 415, 520, 410); a1.set_zorder(6); a1.set_aspect("equal"); a1.axis("off")
    a1.scatter(WILD.x, WILD.y, s=8, c=TERRA, alpha=.55, linewidths=0)
    ax.text(920, 398, "Cada ponto = um atropelamento", fontsize=19, color=INK, ha="center", va="center", zorder=7)
    ax.text(1480, 398, "Densidade (registros por hexágono)", fontsize=19, color=INK, ha="center", va="center", zorder=7)
    a2 = chart_axes(fig, 1220, 415, 520, 410); a2.set_zorder(6); a2.set_aspect("equal"); a2.axis("off")
    hb = a2.hexbin(WILD.x, WILD.y, gridsize=38, bins="log", cmap="YlOrRd", mincnt=1)
    cax = chart_axes(fig, 1775, 450, 20, 330); cax.set_zorder(6); cb = fig.colorbar(hb, cax=cax); cb.ax.tick_params(labelsize=13)
    for i, (fn, lab, col) in enumerate(((bird, "Aves", BLUE), (mammal, "Mamíferos", TERRA), (snake, "Répteis", "#2E7D32"), (frog, "Anfíbios", "#E39B25"))):
        badge(ax, 800 + i * 230, 925, 54, fn, lab, col)
    ax.text(72, 985, "[seu nome] · Inteligência Artificial · UFSM", fontsize=22, color=DG, fontweight="bold", va="center", zorder=5)
    road_sign(ax, 600, 905, 46)
    fig.savefig(OUT / "slide_1.png"); plt.close(fig)


def s2():
    fig, ax = new("2 · DADOS", "Os dados: um erro escondido e três padrões", 2)
    card(ax, 70, 230, 760, 300, "#FFF8EC")
    ax.text(100, 262, "Achado nº 1: o arquivo vinha duplicado", fontsize=26, fontweight="bold", color=TERRA, va="center", zorder=5)
    for x, wd, lab, col in ((100, 330, "10.328\nlinhas", GRAY), (530, 260, "5.164\nregistros únicos", MG)):
        ax.add_patch(FancyBboxPatch((x, 320), wd, 120, boxstyle="round,pad=0,rounding_size=14", color=col, zorder=5))
        ax.text(x + wd / 2, 380, lab, fontsize=26, color="white", fontweight="bold", ha="center", va="center", zorder=6, linespacing=1.05)
    ax.add_patch(FancyArrowPatch((440, 400), (520, 400), arrowstyle="-|>", mutation_scale=34, color=INK, lw=4, zorder=6))
    ax.text(480, 365, "÷ 2", fontsize=22, fontweight="bold", color=INK, ha="center", zorder=7)
    ax.text(100, 490, "Sem remover, a cópia de um registro cairia no treino\ne a outra no teste (vazamento).", fontsize=21, color=INK, va="center", zorder=5, linespacing=1.15)
    stat(ax, 90, 610, "68%", "dos registros são aves; anfíbios, só 6%", BLUE, 66, 20, 24)
    stat(ax, 440, 610, "33%", "dos casos concentrados em 10% das células", TERRA, 66, 20, 27)
    card(ax, 70, 830, 760, 150, "#EAF3E7")
    ax.add_patch(Polygon([(112, 945), (150, 870), (188, 945)], fc="#F2C230", ec=INK, lw=3, zorder=6))
    ax.text(150, 925, "!", fontsize=30, fontweight="bold", ha="center", va="center", color=INK, zorder=7)
    ax.text(215, 905, "80% dos registros caem em segundas e quintas:\né o calendário de campo, não o risco.", fontsize=22, color=INK, va="center", zorder=5, linespacing=1.15)
    card(ax, 870, 230, 980, 370)
    yc = WILD.groupby("year").size(); mc = WILD.groupby("month").size().reindex(range(1, 13), fill_value=0); dc = WILD.groupby("dow").size().reindex(range(7), fill_value=0)
    a = chart_axes(fig, 905, 300, 290, 250); a.set_zorder(6); style(a, "Por ano")
    a.bar(yc.index.astype(str), yc.values, color=BLUE); a.set_xticks(range(len(yc))); a.set_xticklabels([str(y)[2:] for y in yc.index], fontsize=15)
    a = chart_axes(fig, 1235, 300, 290, 250); a.set_zorder(6); style(a, "Por mês (laranja = seca)")
    a.bar(range(1, 13), mc.values, color=[OCH if m in (5, 6, 7, 8, 9) else BLUE for m in range(1, 13)]); a.set_xticks(range(1, 13)); a.set_xticklabels(list("JFMAMJJASOND"), fontsize=14)
    a = chart_axes(fig, 1565, 300, 260, 250); a.set_zorder(6); style(a, "Por dia da semana")
    a.bar(range(7), dc.values, color=[TERRA if d in (0, 3) else "#B9C4D0" for d in range(7)]); a.set_xticks(range(7)); a.set_xticklabels(["seg", "ter", "qua", "qui", "sex", "sáb", "dom"], fontsize=13)
    ax.text(905, 589, "2010 e 2015 são anos parciais (abr/2010 a mar/2015)", fontsize=14, color=GRAY, va="center", zorder=7)
    card(ax, 870, 624, 520, 356)
    a = chart_axes(fig, 905, 680, 460, 260); a.set_zorder(6); style(a, "Registros por classe")
    vals = [int((WILD.classe == k).sum()) for k, _, _ in CLS]
    bars = a.bar([l for _, l, _ in CLS], vals, color=[c for _, _, c in CLS]); a.tick_params(axis="x", labelsize=15)
    for b, v in zip(bars, vals):
        a.text(b.get_x() + b.get_width() / 2, v + 40, f"{v:,}".replace(",", "."), ha="center", fontsize=14)
    a.set_ylim(0, 3400)
    stat(ax, 1430, 650, "3×", "mais registros por mês no período chuvoso que no seco", MG, 80, 22, 24)
    fig.savefig(OUT / "slide_2.png"); plt.close(fig)


def s5():
    fig, ax = new("5 · REGRESSÃO", "Regressão: nº de atropelamentos por célula e mês", 5)
    RU = R["regression_units"]
    stat(ax, 80, 320, "83%", "das células-mês têm zero atropelamentos: a contagem é esparsa", TERRA, 80, 23, 44)
    stat(ax, 80, 510, "R² ≈ 0", "fora da amostra (splits espacial e temporal): prever a média rende o mesmo", MG, 66, 23, 44)
    pic(ax, FIG / "regression/spatial_MLP_real_pred_resid.png", 70, 690, 680, title="MLP, split espacial: real × previsto e resíduos", crop_top=28)
    card(ax, 870, 230, 980, 740)
    a = chart_axes(fig, 930, 300, 880, 440); a.set_zorder(6)
    style(a, "Melhor R² entre os modelos, por unidade temporal")
    modes, mn, cl = ["random", "spatial", "temporal"], ["aleatório", "espacial", "temporal"], [BLUE, MG, TERRA]
    units = [("1m", "mês"), ("3m", "trimestre"), ("12m", "ano de campo")]
    for k, m in enumerate(modes):
        vals = [max(RU[u][m][mod]["r2"] for mod in ("MLP", "RandomForest", "LinearReg")) for u, _ in units]
        bars = a.bar(np.arange(3) + (k - 1) * .27, vals, .25, color=cl[k], label=f"split {mn[k]}")
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, max(v, 0) + .012, fc(v), ha="center", fontsize=14)
    a.set_xticks(range(3)); a.set_xticklabels([n for _, n in units], fontsize=18); a.axhline(0, color=INK, lw=1.2)
    a.set_ylim(-0.06, 0.56); a.legend(fontsize=16, frameon=False, loc="upper left")
    ax.text(930, 830, "Agregar parece ajudar, mas só no split aleatório: o ganho\nvem de decorar quais células são hotspots.", fontsize=23, color=INK, va="center", zorder=6, linespacing=1.2)
    ax.text(930, 925, "Decisão: manter o mês (preserva a sazonalidade, 17.940 exemplos).", fontsize=23, fontweight="bold", color=DG, va="center", zorder=6)
    fig.savefig(OUT / "slide_5.png"); plt.close(fig)


def s6():
    fig, ax = new("6 · OPTUNA E OVERFITTING", "Optuna e overfitting: parar cedo vale mais que refinar", 6)
    rb = R["regularization"]["bin"]; A_, C_ = rb["A_sem_regularizacao"], rb["C_early_stopping"]; ob = R["optuna"]["bin"]
    stat(ax, 80, 290, f"{fc(A_['gap_val_minus_train'])} → {fc(C_['gap_val_minus_train'])}", "diferença validação − treino (loss), sem e com early stopping", TERRA, 62, 21, 36)
    stat(ax, 760, 290, f"{A_['fit_time_s'] / C_['fit_time_s']:.0f}×".replace(".", ","), "treino mais rápido com early stopping", MG, 62, 21, 26)
    stat(ax, 1100, 290, f"{fc(ob['baseline']['test']['roc_auc'])} → {fc(ob['optimized']['test']['roc_auc'])}", "ROC-AUC de teste com Optuna (25 trials)", BLUE, 62, 21, 34)
    pic(ax, FIG / "regularization/bin_curves.png", 70, 430, 1780, title="Loss de treino (azul) × validação (laranja): A sem regularização · B L2 · C early stopping · D L2 + early stopping · E rede pequena", crop_top=42)
    card(ax, 70, 850, 870, 140, "#FFF8EC")
    ax.text(100, 880, "Ressalva honesta", fontsize=24, fontweight="bold", color=TERRA, va="center", zorder=6)
    ax.text(100, 935, "Quase todo o ganho do Optuna vem do early stopping (fixo nos\ntrials); os 25 trials ficam numa faixa estreita de validação.", fontsize=20, va="center", zorder=6, linespacing=1.2)
    card(ax, 980, 850, 870, 140, "#EAF3E7")
    ax.text(1010, 880, "Mais complexidade ≠ melhor", fontsize=24, fontweight="bold", color=DG, va="center", zorder=6)
    ax.text(1010, 935, "A rede 128-64-32 decora o treino; a de 16 neurônios fica\nigual no teste. Dropout: não existe no scikit-learn.", fontsize=20, va="center", zorder=6, linespacing=1.2)
    fig.savefig(OUT / "slide_6.png"); plt.close(fig)


def s7():
    fig, ax = new("7 · DISCUSSÃO", "Discussão: o que importa, o que limita, o que fazer", 7)
    xs = [70, 680, 1290]; wd = 560
    heads = [("Atributos mais ligados ao risco", DG, "A"), ("Limitações dos dados", TERRA, "B"), ("Uso para hotspots", BLUE, "C")]
    for x, (h, c, who) in zip(xs, heads):
        card(ax, x, 230, wd, 740)
        ax.add_patch(FancyBboxPatch((x, 230), wd, 78, boxstyle="round,pad=0,rounding_size=20", color=c, zorder=5))
        ax.text(x + 25, 269, h, fontsize=26, fontweight="bold", color="white", va="center", zorder=6)
    bullets(ax, xs[0] + 25, 335, ["Sazonalidade: 22% das células com atropelamento no chuvoso × 10% no seco",
                                  "Localização e vizinhança: hotspots persistentes entre anos",
                                  "UC pesa pouco com a localização controlada"], 21, 36, 10)
    imp = R["binary"]["spatial"]["importance_rf"]
    pt = {"nbr_rate_1km": "vizinhança 1 km", "nbr_rate_3km": "vizinhança 3 km", "month_sin": "mês (seno)", "month_cos": "mês (cosseno)", "x_c": "coordenada x", "y_c": "coordenada y", "dry": "estação seca"}
    top = [(pt[k], v) for k, v in sorted(imp.items(), key=lambda kv: -kv[1]) if k in pt][:7][::-1]
    a = chart_axes(fig, xs[0] + 190, 650, 345, 290); a.set_zorder(6); style(a, "Importância (Random Forest)")
    a.barh([k for k, _ in top], [v for _, v in top], color=[OCH if "vizinh" in k else (BLUE if "mês" in k or "seca" in k else MG) for k, _ in top]); a.tick_params(labelsize=14)
    bullets(ax, xs[1] + 25, 335, ["Só ocorrências: sem esforço de amostragem nem km percorridos",
                                  "Negativos são “nenhum registro observado”",
                                  "Animais pequenos são sub-registrados",
                                  "Só 4 rodovias e 5 anos; sem tráfego, velocidade ou uso do solo"], 21, 36, 12, dot=TERRA)
    stat(ax, xs[1] + 30, 740, "28%", "dos registros são de uma só espécie (tiziu)", TERRA, 62, 19, 16)
    stat(ax, xs[1] + 300, 740, "23%", "sem espécie identificada", OCH, 62, 19, 16)
    bullets(ax, xs[2] + 25, 335, ["Ranquear células por risco previsto para o mês seguinte",
                                  "Priorizar sinalização, redutores e passagens de fauna",
                                  "Reforço sazonal de outubro a março",
                                  "Próximo passo: tráfego (DER-DF), uso do solo, chuva (INMET) e histórico passado da célula"], 21, 36, 12, dot=BLUE)
    road_strip(ax, 905, 1310, 1840, 50); car(ax, 1335, 880, 34, TERRA); road_sign(ax, 1700, 822, 36)
    fig.savefig(OUT / "slide_7.png"); plt.close(fig)


for fn in (s1, s2, s3, s4, s5, s6, s7, s8):
    fn(); print("ok", fn.__name__)
