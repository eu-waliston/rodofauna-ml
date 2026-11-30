"""Gera o esqueleto do relatorio (Markdown) preenchido com os numeros reais de resultados.json."""
from __future__ import annotations

from pathlib import Path


def _f(v, n=3):
    return "n/d" if v is None or v != v else f"{v:.{n}f}"


def _table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return s + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"


def make_report(R, out, path):
    out, path = Path(out), Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = lambda p: f"![{p}](../{out.as_posix()}/figures/{p})"  # noqa: E731
    L = []
    if R.get("demo"):
        L.append("> **ATENCAO: ESTE RELATORIO FOI GERADO COM DADOS SINTETICOS (teste do pipeline). "
                 "NAO USE ESTES NUMEROS NO TRABALHO.**\n")
    L.append("# Predicao de atropelamentos e hotspots de fauna silvestre - RodoFauna/IBRAM-DF\n")
    L.append("Autores: [COMPLETAR]  |  Disciplina de Inteligencia Artificial - UFSM\n")
    eda, q = R["eda"], R["eda"]["quality"]
    L.append("## 1. Analise exploratoria (Etapa 1)\n")
    L.append(f"- Linhas no arquivo: {q['n_raw_file_rows']}; duplicatas removidas por `id`: {q['n_duplicates_removed_by_id']}; registros unicos: **{q['n_raw']}**; atributos: **{q['n_cols']}**; silvestres usados: **{q['n_wild']}** "
             f"(domesticos/outros: {q['n_domestic_or_other']}); periodo {q['date_min']} a {q['date_max']}.")
    L.append(f"- Descartados por coordenada/data ausente: {q['n_dropped_missing_xy_date']}; por outlier extremo de coordenada: "
             f"{q['n_dropped_xy_outliers']}.")
    L.append(f"- Distribuicao por classe: {eda.get('distribuicao_classe')}")
    L.append(f"- Celulas de 500 m no corredor: {eda['n_celulas_corredor']}; linhas celula-mes: {eda['n_linhas_celula_mes']}; "
             f"fracao de positivos: {_f(eda['taxa_positivos_celula_mes'])}.")
    L.append(f"- Atributos com >=50% ausente/nao_identificado: {eda['atributos_muito_vazios(>=50%)']}. "
             f"Pares com |r|>0.9: {eda['pares_correlacao_>0.9']}.")
    L.append("- Tabela completa de qualidade: `results/metrics/eda_qualidade_atributos.csv`; estatisticas descritivas em "
             "`results/metrics/eda_resumo.json`.\n")
    for f in ("classes", "temporal", "espacial", "celulas", "correlacao", "qualidade_atributos"):
        L.append(fig(f"eda/{f}.png"))
    L.append("\n**[COMPLETAR]** Discussao: desbalanceamento, outliers, atributos redundantes, limitacoes.\n")

    L.append("## 2. Metodologia (Etapa 2)\n")
    L.append("- **Unidade de analise:** celula de 500 m x mes de campo. **Positivo (1)** = >=1 atropelamento silvestre no mes. "
             "**Negativo (0)** = celula do *corredor monitorado* (com >=1 registro silvestre ou domestico em qualquer data) "
             "em mes de campanha ativa sem registro. Isto e 'nenhum registro observado', **nao** 'risco zero' - limitacao "
             "discutida na secao 7.")
    L.append("- **Regressao:** alvo = numero de atropelamentos silvestres por celula-mes. **Multiclasse:** classe taxonomica "
             "(aves/mamiferos/repteis/anfibios) por registro.")
    L.append("- **Atributos:** coordenadas UTM da celula, mes (seno/cosseno), estacao seca (mai-set), n. de celulas vizinhas no "
             "corredor, UC, taxa de atropelamento das celulas vizinhas (1 e 3 km; **so treino**, excluindo a propria celula). "
             "Multiclasse: + dia do ano, fim de semana, densidade e composicao taxonomica local (so treino).")
    L.append("- **Nao usados:** id, silvestre_, hora, sexo, posicao, ordem, familia, nome_popul, campanha, periodo, mes, classe/especie "
             "(como entrada).")
    L.append("- **Pre-processamento:** StandardScaler + OneHotEncoder ajustados no treino. Desbalanceamento: sobreamostragem aleatoria "
             "no treino para a MLP; `class_weight` na RF/LogReg. Limiar binario escolhido na validacao (max F1).")
    L.append("- **Splits (70/15/15):** `random`; `spatial` (blocos de 5 km inteiros em um unico conjunto); `temporal` "
             "(passado -> futuro: treino abr/2010-set/2013, validacao out/2013-jun/2014, teste jul/2014-mar/2015).")
    L.append("- **MLP base:** (64, 32), ReLU, Adam, lr=1e-3, batch=128, 60 epocas, L2=1e-4. Justificativas no README.\n")

    for key, title, metric_cols, kind in (("binary", "3. Classificacao binaria - hotspot", ["accuracy", "precision", "recall", "f1", "roc_auc"], "b"),
                                          ("multiclass", "4. Classificacao multiclasse - grupo taxonomico", ["accuracy", "precision_macro", "recall_macro", "f1_macro"], "m")):
        if key not in R:
            continue
        L.append(f"## {title} (Etapa 3)\n")
        for mode, r in R[key].items():
            if mode in ("classes", "n_records"):
                continue
            models = [m for m in ("MLP", "RandomForest", "LogReg") if m in r]
            L.append(f"### Split `{mode}` (n={r['n']})\n")
            L.append(_table(["modelo"] + metric_cols + ["tempo treino (s)"],
                            [[m] + [_f(r[m]["test"][c]) for c in metric_cols] + [_f(r[m]["fit_time_s"], 2)] for m in models]))
            if kind == "b":
                L.append(f"Acuracia do classificador trivial (sempre maioria) no teste: {_f(r['MLP']['test']['majority_baseline_accuracy'])}.\n")
            L.append(fig(f"{key if key != 'binary' else 'binary'}/{mode}_mlp_curves.png"))
            L.append(fig(f"{key}/{mode}_cm_MLP.png") + fig(f"{key}/{mode}_cm_RandomForest.png"))
            if kind == "b":
                L.append(fig(f"binary/{mode}_roc.png"))
            L.append("")
        L.append("**[COMPLETAR]** Comparacao MLP x modelos tradicionais (desempenho, generalizacao, sensibilidade ao "
                 "pre-processamento, custo, interpretabilidade) e comparacao random x spatial x temporal.\n")

    if "regression" in R:
        L.append("## 5. Regressao (Etapa 4)\n")
        for mode, r in R["regression"].items():
            L.append(f"### Split `{mode}`\n")
            rows = [["media do treino (baseline)"] + [_f(r["mean_baseline"][c]) for c in ("mae", "mse", "rmse", "r2")] + ["-"]]
            for m in ("MLP", "RandomForest", "LinearReg"):
                rows.append([m] + [_f(r[m]["test"][c]) for c in ("mae", "mse", "rmse", "r2")] + [_f(r[m]["fit_time_s"], 2)])
            L.append(_table(["modelo", "MAE", "MSE", "RMSE", "R2", "tempo (s)"], rows))
            L.append(fig(f"regression/{mode}_mlp_curves.png"))
            L.append(fig(f"regression/{mode}_MLP_real_pred_resid.png"))
            L.append("")
        L.append("**[COMPLETAR]** Vantagens e desvantagens; efeito da natureza zero-inflada da contagem.\n")

    if "optuna" in R:
        L.append("## 6. Otimizacao com Optuna (Etapa 5)\n")
        L.append(f"Split usado: `{R['optuna']['split']}`. Teste **nao** foi usado pelo Optuna (so treino/validacao).\n")
        for kind, name in (("bin", "binario (ROC-AUC, max)"), ("reg", "regressao (RMSE, min)"), ("multi", "multiclasse (F1 macro, max)")):
            if kind not in R["optuna"]:
                continue
            o = R["optuna"][kind]
            L.append(f"### {name}\n")
            L.append(f"- Trials: {o['n_trials']}; melhor valor (validacao): {_f(o['best_value_val'], 4)}; tempo da busca: {_f(o['search_time_s'], 0)} s")
            L.append(f"- Espaco de busca: `{o['search_space']}`")
            L.append(f"- Melhores hiperparametros: `{o['best_params']}`")
            L.append(f"- Importancia dos hiperparametros: `{o['param_importance']}`\n")
            keys = [k for k in o["baseline"]["test"] if isinstance(o["baseline"]["test"][k], float) and k in
                    ("accuracy", "precision", "recall", "f1", "roc_auc", "f1_macro", "precision_macro", "recall_macro", "mae", "rmse", "r2")]
            L.append(_table(["modelo"] + keys + ["epocas", "tempo (s)"],
                            [["original"] + [_f(o["baseline"]["test"][k]) for k in keys] + [o["baseline"]["epochs"], _f(o["baseline"]["fit_time_s"], 2)],
                             ["otimizado"] + [_f(o["optimized"]["test"][k]) for k in keys] + [o["optimized"]["epochs"], _f(o["optimized"]["fit_time_s"], 2)]]))
            L.append(fig(f"optuna/{kind}_history.png") + fig(f"optuna/{kind}_importance.png"))
            L.append("")
        L.append("**[COMPLETAR]** Ganhos, impacto no tempo, hiperparametros mais relevantes.\n")

    if "regularization" in R:
        rg = R["regularization"]
        L.append("## 7. Regularizacao e overfitting (Etapa 6)\n")
        L.append(f"Split `{rg['split']}`; ate {rg['epochs_max']} epocas. Configuracoes: A sem regularizacao (128-64-32); B L2=0,1; "
                 "C early stopping (paciencia 10); D L2 + early stopping; E rede menor (16). "
                 "Dropout nao existe no `MLPClassifier` do scikit-learn (usar PyTorch/Keras se desejado).\n")
        for kind in ("bin", "reg"):
            if kind not in rg:
                continue
            tcols = ["roc_auc", "f1"] if kind == "bin" else ["rmse", "mae", "r2"]
            L.append(f"### {'Binario' if kind == 'bin' else 'Regressao'}\n")
            L.append(_table(["config", "epocas", "melhor ep.", "loss treino", "loss val.", "gap (val-treino)"] + [f"teste {c}" for c in tcols],
                            [[n, r["epochs_run"], r["best_epoch"], _f(r["final_train_loss"], 4), _f(r["final_val_loss"], 4),
                              _f(r["gap_val_minus_train"], 4)] + [_f(r["test"][c]) for c in tcols] for n, r in rg[kind].items()]))
            L.append(fig(f"regularization/{kind}_curves.png"))
            L.append("")
        L.append("**[COMPLETAR]** Responder: (1) houve overfitting? (2) qual tecnica? (3) melhorou em dados nao vistos? "
                 "(4) qual configuracao equilibrou melhor desempenho e generalizacao?\n")

    L.append("## 8. Discussao final (Etapa 7)\n")
    for i, qn in enumerate(["Atributos mais relacionados aos atropelamentos (ver importancias RF e permutacao MLP)",
                            "A MLP superou os metodos tradicionais?", "Mais complexidade -> melhor desempenho?",
                            "Impacto do desbalanceamento", "Mudanca apos o Optuna", "Generalizacao para regioes/periodos novos (random x spatial x temporal)",
                            "Limitacoes do conjunto de dados", "Atributos adicionais que ajudariam", "Uso para identificar hotspots"], 1):
        L.append(f"{i}. {qn}: **[COMPLETAR]**")
    L.append("\nFiguras de importancia: " + fig("binary/importance_rf.png") + fig("binary/importance_mlp_perm.png"))
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
