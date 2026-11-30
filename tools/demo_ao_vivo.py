"""Demo rapida (~10 s) para a apresentacao ao vivo: mostra limpeza, unidade de analise e ausencia de vazamento.
Uso (raiz do projeto, com o ambiente ativo): python tools/demo_ao_vivo.py
"""
import sys
sys.path.insert(0, "src")
from rodofauna.features import BLOCK_CELLS, build_cell_month, make_split, attach_cell_history
from rodofauna.io import clean_dataset, load_raw

raw = load_raw("data/raw/rodofauna_ibram.csv")
D = clean_dataset(raw)
q = D["quality"]
print("\n== 1. LIMPEZA ==")
print(f"linhas no arquivo: {q['n_raw_file_rows']} | duplicatas removidas por id: {q['n_duplicates_removed_by_id']} | unicos: {q['n_raw']}")
print(f"silvestres: {q['n_wild']} | domesticos: {q['n_domestic_or_other']} | classes: {q['classe_counts']}")

g = build_cell_month(D["all"], D["wild"])
print("\n== 2. UNIDADE DE ANALISE (celula 500 m x mes) ==")
print(f"linhas: {len(g)} | celulas: {g.cell_id.nunique()} | meses: {g.t.nunique()} | positivos: {g.y.mean():.1%} | zeros na contagem: {(g['count'] == 0).mean():.1%}")

print("\n== 3. SPLITS (mesmos indices para todos os modelos) ==")
for mode in ("random", "spatial", "temporal"):
    idx = make_split(g, mode, 42, strat=g["y"])
    tr_cells, te_cells = set(g.loc[idx["train"], "cell_id"]), set(g.loc[idx["test"], "cell_id"])
    blk = lambda i: set(zip(g.loc[idx[i], "cx"] // BLOCK_CELLS, g.loc[idx[i], "cy"] // BLOCK_CELLS))
    print(f"{mode:9s} n={ {k: len(v) for k, v in idx.items()} } | celulas em comum treino/teste: {len(tr_cells & te_cells):3d} | "
          f"blocos de 5 km em comum: {len(blk('train') & blk('test')):2d} | "
          f"meses: treino ate {g.loc[idx['train'], 't'].max()}, teste a partir de {g.loc[idx['test'], 't'].min()}")

print("\n== 4. SEM VAZAMENTO: atributo de vizinhanca usa so o treino ==")
idx = make_split(g, "spatial", 42, strat=g["y"])
h = attach_cell_history(g, idx["train"])
print(h.loc[idx["test"], ["cell_id", "nbr_rate_1km", "nbr_rate_3km"]].drop_duplicates("cell_id").head(5).to_string(index=False))
print("(calculado com taxas de celulas VIZINHAS de treino; a propria celula e excluida)")
