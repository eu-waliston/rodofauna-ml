"""Gera uma base SINTETICA no esquema do RodoFauna, SOMENTE para testar o pipeline.

NAO sao dados reais. Resultados obtidos com ela NAO devem ir para o relatorio.
"""
import argparse
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/raw/rodofauna_SINTETICO_demo.csv")
p.add_argument("--n", type=int, default=4800)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
rng = np.random.default_rng(a.seed)

roads = [  # polilinhas em UTM 23S (aprox. DF)
    [(200000, 8265000), (215000, 8275000), (230000, 8280000), (245000, 8296000)],
    [(190000, 8250000), (205000, 8252000), (225000, 8248000)],
    [(215000, 8275000), (212000, 8262000), (218000, 8250000)],
    [(230000, 8280000), (250000, 8272000), (262000, 8265000)],
]
ucs = ["esecae", "pnb", "jbb", "ibge", "fal"]
seg = []
for ri, pl in enumerate(roads):
    for (x0, y0), (x1, y1) in zip(pl[:-1], pl[1:]):
        seg.append((x0, y0, x1, y1, ri, np.hypot(x1 - x0, y1 - y0)))
L = np.array([s[5] for s in seg]); L = L / L.sum()
hot = [(0.2, 0.5), (0.55, 0.9), (0.8, 0.4)]  # hotspots (segmento-relativo)
rows = []
dates = pd.date_range("2010-04-01", "2015-03-31", freq="D")
while len(rows) < a.n:
    s = seg[rng.choice(len(seg), p=L)]
    u = rng.random()
    w = 0.4 + sum(2.0 * np.exp(-((u - c) ** 2) / 0.003) for c, _ in hot[:2]) if s[4] == 0 else 0.6
    if rng.random() > w / 2.6:
        continue
    x = s[0] + u * (s[2] - s[0]) + rng.normal(0, 20); y = s[1] + u * (s[3] - s[1]) + rng.normal(0, 20)
    d = dates[rng.integers(len(dates))]
    dry = d.month in (5, 6, 7, 8, 9)
    uc = ucs[(s[4] + int(u * 3)) % 5]
    pb = np.array([0.68, 0.10, 0.16, 0.06])
    pb = pb * (np.array([1.0, 1.0, 1.4, 0.5]) if dry else np.array([1.0, 1.0, 0.8, 1.9]))
    if uc in ("pnb", "esecae"):
        pb = pb * np.array([0.9, 1.6, 1.0, 1.0])
    pb = pb / pb.sum()
    cl = rng.choice(["birds", "mammals", "reptiles", "amphibians"], p=pb)
    sil = "silvestre" if rng.random() < 0.83 else "domestico"
    rows.append(dict(id=len(rows) + 1, campanha=1 + (d.year - 2010) * 3, ano=d.year, periodo=1 + (d.month > 6), mes=d.strftime("%B").lower(),
                     data_dt=d.strftime("%d/%m/%y"), dia_da_sem=["seg", "ter", "qua", "qui", "sex", "sab", "dom"][d.dayofweek],
                     silvestre_=sil, classe=cl if sil == "silvestre" else "nao_identificado", ordem="nao_identificado",
                     familia="nao_identificado", especie_nm="sp_" + cl[:3] + str(rng.integers(1, 12)), nome_popul="nao_identificado",
                     uc=uc, x=round(x), y=round(y), posicao="nao_identificado", hora="nao_identificado", sexo="nao_identificado"))
pd.DataFrame(rows).to_csv(a.out, index=False)
print("SINTETICO gravado em", a.out, len(rows), "linhas")
