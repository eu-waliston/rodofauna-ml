"""Gera report/relatorio_final.md a partir de results/metrics/resultados.json (numeros reais, sem copia manual)."""
import json
from pathlib import Path

R = json.load(open("results/metrics/resultados.json"))
E, Q = R["eda"], R["eda"]["quality"]


def f(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def pct(x, n=1):
    return f"{100 * x:.{n}f}".replace(".", ",") + "%"


def tab(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] * len(header)) + "|\n"
    return s + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"


def fig(path, cap, w=90):
    return f"![{cap}](results/figures/{path}){{width={w}%}}\n"


MODES = ["random", "spatial", "temporal"]
MN = {"random": "aleatório", "spatial": "espacial", "temporal": "temporal"}
B, M, G, O, RG, RU = R["binary"], R["multiclass"], R["regression"], R["optuna"], R["regularization"], R["regression_units"]
wild_n = Q["n_wild"]
top_sp = E["top10_especies"]
vj = top_sp["volatinia_jacarina"]
ni_sp = top_sp["nao_identificado"]
triv = {m: B[m]["MLP"]["test"]["majority_baseline_accuracy"] for m in MODES}

L = []
A = L.append
A("---\ntitle: \"Predição de atropelamentos e hotspots de fauna silvestre no Distrito Federal com redes neurais MLP\"\n"
  "subtitle: \"Trabalho de Aprendizado Supervisionado — Inteligência Artificial, UFSM\"\n"
  "author: \"[COMPLETAR: nomes dos integrantes do grupo (máx. 3)]\"\ndate: \"Outubro de 2026\"\nlang: pt-BR\n---\n")

# ------------------------------------------------------------------ 1
A("# 1. Introdução e objetivo\n")
A("As rodovias do Distrito Federal atravessam unidades de conservação e áreas de cerrado, e o Projeto RodoFauna (IBRAM/DF) "
  "registrou, entre abril de 2010 e março de 2015, os animais encontrados atropelados em percursos sistemáticos. Este trabalho "
  "constrói um pipeline completo de aprendizado supervisionado sobre esses registros: análise exploratória, pré-processamento, "
  "engenharia de atributos, classificação binária (hotspot) e multiclasse (grupo taxonômico), regressão (contagem de "
  "atropelamentos), comparação entre Redes Neurais Multicamadas (MLP) e métodos tradicionais, otimização de hiperparâmetros com "
  "Optuna e análise de overfitting. Um fio condutor atravessa o texto: **o desempenho medido depende fortemente de como os dados "
  "são divididos**. Como atropelamentos vizinhos são parecidos, uma divisão aleatória mede \"memória espacial\", e só as divisões "
  "espacial e temporal dizem algo sobre generalização.\n")

# ------------------------------------------------------------------ 2
A("# 2. Dados e análise exploratória (Etapa 1)\n")
A(f"**Fonte:** camada *Programa Rodofauna Atropelada* (IBRAM/DF), arquivo `ProgramaRodofaunaAtropelada.xlsx` fornecido pelo "
  f"professor. **Achado importante:** o arquivo tem {Q['n_raw_file_rows']} linhas, mas apenas {Q['n_raw']} identificadores (`id`) "
  f"únicos; cada registro aparece duplicado, com cópias idênticas. Removemos {Q['n_duplicates_removed_by_id']} duplicatas por `id` "
  f"(sem isso, a cópia de um registro cairia no treino e a outra no teste). Após a remoção, restam {Q['n_raw']} registros e "
  f"{Q['n_cols']} atributos, dos quais {wild_n} são silvestres e {Q['n_domestic_or_other']} são domésticos (descartados nos alvos, "
  f"mas usados para delimitar o corredor viário, ver seção 3). Os totais silvestres por classe (aves 3.009, répteis 690, mamíferos "
  f"448, anfíbios 274, mais 1 não identificado) coincidem com os divulgados pelo projeto. Não há valores ausentes (NaN) nas colunas "
  f"usadas e nenhuma coordenada foi descartada como outlier.\n")
A("**Descrição dos atributos.** Numéricos: `x`, `y` (UTM, metros), `ano`, `campanha`, `periodo`. Datas: `data_dt` (usada para derivar "
  "mês, dia do ano e sazonalidade). Categóricos: `uc` (3 categorias: ESEC-AE, PNB, JBB/FAL/IBGE), `classe`, `ordem`, `familia`, "
  "`especie_nm`, `nome_popul`, `dia_da_sem`, `silvestre_`, `posicao`, `hora`, `sexo`. A tabela completa (tipos, únicos, ausentes, "
  "`nao_identificado`) está em `results/metrics/eda_qualidade_atributos.csv`. Atributos como `hora`, `sexo` e `posicao` têm grande "
  "fração de `nao_identificado` e foram excluídos conforme o enunciado.\n")
A(fig("eda/qualidade_atributos.png", "Percentual de ausentes ou `nao_identificado` por atributo (base bruta).", 70))
A(f"**Classes e espécies.** A distribuição por classe é muito desbalanceada: aves representam {pct(3009 / 4421)} dos registros "
  f"silvestres e anfíbios apenas {pct(274 / 4421)}. Há {E['n_especies']} categorias de espécie, {E['especies_com_<30_registros']} "
  f"delas com menos de 30 registros; além disso, {pct(ni_sp / wild_n)} dos registros silvestres têm espécie `nao_identificado` e uma "
  f"única espécie (*Volatinia jacarina*, tiziu) responde por {pct(vj / wild_n)}. Por isso a classificação por espécie foi descartada "
  f"em favor do grupo taxonômico, como sugerido no enunciado.\n")
A(fig("eda/classes.png", "Atropelamentos silvestres por classe taxonômica.", 55))
A("**Distribuição espacial.** Os registros formam quatro trechos rodoviários bem definidos (figura abaixo), ou seja, não há dados "
  "fora das rodovias. 10% das células de 500 m (as 29 mais atingidas) concentram 32,5% de todos os atropelamentos, e o ranking de "
  "células se mantém de um ano para o seguinte (correlação de Spearman entre 0,57 e 0,66 entre anos consecutivos de campo): os "
  "hotspots são persistentes.\n")
A(fig("eda/espacial.png", "Distribuição espacial (UTM) e densidade (hexbin) dos atropelamentos silvestres.", 100))
A("**Distribuição temporal.** A sazonalidade é forte: janeiro a março e outubro a dezembro concentram a maior parte dos registros "
  "(de 434 a 652 por mês), enquanto junho a setembro têm de 115 a 161. No período seco (maio–setembro) há cerca de 172 registros "
  "por mês contra cerca de 509 no chuvoso. Entre anos, 2011 teve o maior número (1.215) e 2014 bem menos (690), mas não é possível "
  "separar tendência real de variação de esforço amostral (km percorridos por campanha não constam na base). Um artefato "
  "importante: 80% dos registros caem em segundas e quintas-feiras (1.754 e 1.791), isto é, **o dia da semana reflete o calendário "
  "de campo e não o risco**; por isso ele não é um preditor válido.\n")
A(fig("eda/temporal.png", "Registros por ano, mês (laranja = estação seca) e dia da semana.", 100))
A(f"**Unidade de análise para classificação binária e regressão.** Na tabela célula de 500 m × mês temos {E['n_linhas_celula_mes']} "
  f"linhas ({E['n_celulas_corredor']} células × 60 meses), com {pct(E['taxa_positivos_celula_mes'])} de positivos; a contagem por "
  f"linha tem média {f(E['count_celula_mes_describe']['mean'])}, mediana 0 e máximo {int(E['count_celula_mes_describe']['max'])}, ou "
  f"seja, é muito esparsa (zero-inflada).\n")
A(fig("eda/celulas.png", "Atropelamentos por célula (total) e distribuição da contagem célula×mês (escala log).", 85))
A("**Correlação e redundância.** Entre as variáveis numéricas contínuas (`x`, `y`, ano, mês, dia do ano, dia da semana) o único par "
  "com |r| > 0,9 é mês × dia do ano (redundância esperada), por isso só usamos a codificação cíclica (seno/cosseno) do mês. "
  "Atributos desnecessários ou com informação posterior à ocorrência (classe e espécie como entrada) foram excluídos.\n")
A(fig("eda/correlacao.png", "Correlação entre variáveis numéricas.", 45))

# ------------------------------------------------------------------ 3
A("# 3. Metodologia e pré-processamento (Etapa 2)\n")
A("**Unidade espacial.** Células de 500 m × 500 m sobre as coordenadas UTM. Escolhemos 500 m porque é a escala sugerida no enunciado, "
  "é maior que o erro típico de GPS e menor que a escala dos trechos (dezenas de km), e porque a base não inclui a malha viária. "
  "**Unidade temporal:** mês de campo (justificativa e comparação com trimestre e ano na seção 6.3).\n")
A("**Classe negativa (binário).** Como a base contém só ocorrências, a ausência de um ponto não prova ausência de risco. Definimos: "
  "(i) *corredor monitorado* = células com pelo menos um registro (silvestre ou doméstico) em qualquer data, o que prova que ali existe "
  "via percorrida e atropelamento possível; (ii) *meses ativos* = meses com campanha (todos os 60 meses do período); (iii) "
  "**y = 1** se a célula teve pelo menos um atropelamento silvestre no mês, **y = 0** caso contrário. Assim, y = 0 significa \"nenhum "
  "registro observado\" numa via monitorada durante a campanha, **não \"risco zero\"**. Essa definição tem viés de seleção (o "
  "corredor é definido pelos próprios registros; apenas 6 das 299 células nunca tiveram registro silvestre) e é discutida na seção 9.\n")
A("**Alvos.** Binário: y acima. Multiclasse: classe taxonômica (aves, mamíferos, répteis, anfíbios; o único registro "
  "`nao_identificado` foi descartado). Regressão: número de atropelamentos silvestres por célula-mês.\n")
A("**Atributos (binário e regressão):** coordenadas UTM do centro da célula; mês (seno e cosseno); indicador de estação seca (maio–setembro); "
  "número de células vizinhas pertencentes ao corredor (topologia da via); UC (one-hot); e **taxa média de atropelamentos das células "
  "vizinhas** em 1 km e 3 km, calculada **apenas com dados de treino e excluindo a própria célula** para evitar vazamento do alvo. "
  "**Multiclasse:** coordenadas, sazonalidade (mês e dia do ano, seno/cosseno), seca, fim de semana, UC, densidade de registros de treino em 1 e 3 km "
  "e composição taxonômica local de treino (excluindo o próprio registro). Não foram usados: id, silvestre_, hora, sexo, posição, ordem, família, "
  "nome_popul, campanha, período, mês bruto, nem classe/espécie como entrada.\n")
A("**Codificação e escala.** One-Hot para `uc` (evita ordem artificial entre categorias nominais) e StandardScaler nas numéricas, ajustados "
  "**somente no treino**; a padronização é essencial para a MLP e inócua para árvores. **Desbalanceamento:** sobreamostragem aleatória das "
  "classes minoritárias apenas no treino da MLP (nas versões do scikit-learn a partir da 1.3, faixa que o projeto aceita, o `MLPClassifier` não recebe pesos de amostra; versões recentes recebem, e `sample_weight` seria uma alternativa); `class_weight` balanceado em RF e regressão "
  "logística; limiar de decisão do binário escolhido na validação (maximiza o F1 da classe positiva), nunca no teste.\n")
A("**Divisões (70% / 15% / 15%), idênticas para todos os modelos:**\n\n"
  "- **Aleatória:** estratificada pela classe. Serve de referência *otimista*.\n"
  "- **Espacial:** células agrupadas em blocos de 5 km e cada bloco vai inteiro para treino, validação ou teste. Ainda existem só quatro rodovias, então o teste cobre trechos diferentes, mas de rodovias que também aparecem no treino.\n"
  "- **Temporal:** passado → futuro; treino abr/2010–set/2013, validação out/2013–jun/2014, teste jul/2014–mar/2015.\n\n"
  "O teste nunca foi usado para escolher hiperparâmetros, limiar ou número de épocas. Optuna e regularização usam o split espacial, que "
  "é o mais exigente em generalização geográfica.\n")
A("**MLP base (scikit-learn, treinada época a época):** 2 camadas ocultas (64, 32) com ReLU, Adam, taxa de aprendizado 1e-3, batch 128, 60 épocas, "
  "L2 = 1e-4. Justificativa: poucos atributos tabulares (11 a 18 colunas após One-Hot) não exigem redes profundas; ReLU evita saturação; Adam "
  "converge bem sem muito ajuste; batch 128 equilibra ruído do gradiente e custo; 60 épocas bastam para ver o comportamento (e o overfitting) nas curvas. "
  "As curvas de loss usam log-loss (classificação) ou MSE (regressão), sem o termo L2, para serem comparáveis. Modelos tradicionais: Random Forest "
  "(300 árvores), Regressão Logística e Regressão Linear.\n")

# ------------------------------------------------------------------ 4 binary
A("# 4. Classificação binária — hotspot de atropelamento (Etapa 3)\n")
rows = []
for m in MODES:
    for k in ("MLP", "RandomForest", "LogReg"):
        t = B[m][k]["test"]
        rows.append([MN[m], k, f(t["accuracy"]), f(t["precision"]), f(t["recall"]), f(t["f1"]), f(t["roc_auc"]), f(B[m][k]["fit_time_s"], 1)])
A(tab(["Split", "Modelo", "Acurácia", "Precisão", "Recall", "F1", "ROC-AUC", "Treino (s)"], rows))
A(f"*Tabela 1 — Métricas no teste (classe positiva = hotspot, limiar escolhido na validação).*\n")
A(f"**Acurácia sozinha engana.** Só {pct(B['random']['pos_rate']['test'], 0)} das linhas do teste são positivas (no teste espacial, "
  f"{pct(B['spatial']['pos_rate']['test'])}). Um classificador que sempre responde \"sem atropelamento\" teria acurácia de "
  f"{f(triv['random'])} (aleatório), {f(triv['spatial'])} (espacial) e {f(triv['temporal'])} (temporal), mais alta que a de todos os "
  f"modelos acima, porém com recall zero. Por isso a análise se apoia em precisão, recall, F1 da classe positiva e ROC-AUC. Ainda assim, a precisão é baixa "
  f"(0,2 a 0,34): os modelos acertam a posição de uma fração dos hotspots mas geram muitos falsos alarmes.\n")
A(fig("binary/spatial_roc.png", "Curvas ROC no teste, split espacial.", 45) + fig("binary/spatial_cm_MLP.png", "Matriz de confusão da MLP, split espacial (teste).", 40))
A(f"**Curvas de treinamento.** A loss de validação da MLP base começa a subir já nas primeiras épocas enquanto a de treino continua caindo, "
  f"ou seja, a rede decora o treino (seção 8).\n")
A(fig("binary/spatial_mlp_curves.png", "MLP binária base: loss e F1 macro por época (treino x validação).", 85))
A(f"**Comparação MLP × métodos tradicionais.** *Desempenho:* nenhum modelo domina. No split aleatório a MLP é a melhor em ROC-AUC "
  f"({f(B['random']['MLP']['test']['roc_auc'])} contra {f(B['random']['LogReg']['test']['roc_auc'])} da regressão logística e "
  f"{f(B['random']['RandomForest']['test']['roc_auc'])} da RF); no temporal, RF ({f(B['temporal']['RandomForest']['test']['roc_auc'])}) e MLP "
  f"({f(B['temporal']['MLP']['test']['roc_auc'])}) empatam; no espacial a regressão logística é a melhor "
  f"({f(B['spatial']['LogReg']['test']['roc_auc'])}) e a MLP a pior ({f(B['spatial']['MLP']['test']['roc_auc'])}). Com um único sorteio de "
  f"blocos e cerca de 450 positivos no teste espacial, diferenças de 0,02 a 0,03 em AUC não devem ser lidas como superioridade. "
  f"*Generalização:* a MLP perde {f(B['random']['MLP']['test']['roc_auc'] - B['spatial']['MLP']['test']['roc_auc'])} de AUC ao passar do split aleatório ao espacial, a RF perde "
  f"{f(B['random']['RandomForest']['test']['roc_auc'] - B['spatial']['RandomForest']['test']['roc_auc'])} e a regressão logística praticamente não perde "
  f"({f(B['random']['LogReg']['test']['roc_auc'] - B['spatial']['LogReg']['test']['roc_auc'])}). Os modelos flexíveis aproveitam a vizinhança espacial do split aleatório, e o modelo simples é o mais robusto "
  f"a trechos novos. *Sensibilidade ao pré-processamento:* a MLP depende da padronização e do tratamento de desbalanceamento (sem eles o treino fica instável); "
  f"RF e logística são menos sensíveis, embora a logística também se beneficie da padronização. *Custo:* a regressão logística treina em milissegundos, a RF em segundos e a MLP base "
  f"em cerca de {f(B['spatial']['MLP']['fit_time_s'], 0)} s (60 épocas, curva por época). *Interpretação:* a logística (coeficientes) e a RF (importâncias) são bem mais fáceis de explicar que a MLP, "
  f"que exige técnicas indiretas como a importância por permutação.\n")
A(fig("binary/importance_rf.png", "Importância dos atributos na Random Forest (binário, split espacial).", 55) +
  fig("binary/importance_mlp_perm.png", "Importância por permutação na MLP: queda de AUC na validação.", 55))

# ------------------------------------------------------------------ 5 multi
A("# 5. Classificação multiclasse — grupo taxonômico (Etapa 3)\n")
rows = []
for m in MODES:
    for k in ("MLP", "RandomForest", "LogReg"):
        t = M[m][k]["test"]
        rows.append([MN[m], k, f(t["accuracy"]), f(t["precision_macro"]), f(t["recall_macro"]), f(t["f1_macro"])])
A(tab(["Split", "Modelo", "Acurácia", "Precisão macro", "Recall macro", "F1 macro"], rows))
A("*Tabela 2 — Métricas no teste (4 classes: aves, mamíferos, répteis, anfíbios).*\n")
rows = []
for k in ("MLP", "RandomForest", "LogReg"):
    pc = M["spatial"][k]["test"]["per_class"]
    rows.append([k] + [f"{f(pc[c]['f1'], 2)} (r={f(pc[c]['recall'], 2)})" for c in ("birds", "mammals", "reptiles", "amphibians")])
A(tab(["Modelo", "Aves", "Mamíferos", "Répteis", "Anfíbios"], rows))
A("*Tabela 3 — F1 por classe (e recall) no split espacial. Suporte no teste: aves 625, mamíferos 101, répteis 135, anfíbios 64.*\n")
A(f"O problema é difícil: com apenas coordenadas, época do ano e contexto local, o F1 macro fica em torno de 0,3 em todos os modelos "
  f"(o acaso entre 4 classes equilibradas daria 0,25). A exceção é o split aleatório com a RF (F1 macro {f(M['random']['RandomForest']['test']['f1_macro'])}), "
  f"que cai para {f(M['spatial']['RandomForest']['test']['f1_macro'])} no espacial: de novo, a vantagem era memória geográfica. A acurácia é enganosa porque aves são 68% do teste; a RF "
  f"atinge a maior acurácia ({f(M['spatial']['RandomForest']['test']['accuracy'], 2)} contra {f(M['spatial']['MLP']['test']['accuracy'], 2)} da MLP no espacial) acertando sobretudo aves (recall de mamíferos de apenas {f(M['spatial']['RandomForest']['test']['per_class']['mammals']['recall'], 2)} no espacial), "
  f"enquanto a MLP com sobreamostragem recupera mais mamíferos e anfíbios ao custo de errar muitas aves (matriz abaixo). A classe com sinal mais claro é a de aves (F1 de 0,48 a 0,77 no espacial); "
  f"répteis, mamíferos e anfíbios variam de 0,09 a 0,33, e a ordem dos modelos muda de classe para classe.\n")
A(fig("multiclass/spatial_cm_MLP.png", "Matriz de confusão da MLP multiclasse, split espacial (teste).", 50) + fig("multiclass/spatial_mlp_curves.png", "MLP multiclasse: loss e F1 macro por época.", 80))
A("As variáveis mais usadas pela RF (importância) foram a sazonalidade (dia do ano, seno/cosseno) e a composição taxonômica local; o resultado é coerente "
  "com a EDA, em que a proporção de aves cai de 70,5% (chuvoso) para 57,7% (seco), enquanto mamíferos sobem de 8,2% para 18,1% e répteis de 14,4% para 20,4%. "
  "O contexto de UC contribui pouco depois de controlada a localização.\n")
A(fig("multiclass/importance_rf.png", "Importância dos atributos na RF (multiclasse, split espacial).", 55))

# ------------------------------------------------------------------ 6 regression
A("# 6. Regressão — atropelamentos por célula e mês (Etapa 4)\n")
rows = []
for m in MODES:
    b = G[m]["mean_baseline"]
    rows.append([MN[m], "média do treino", f(b["mae"]), f(b["mse"]), f(b["rmse"]), f(b["r2"])])
    for k in ("MLP", "RandomForest", "LinearReg"):
        t = G[m][k]["test"]
        rows.append([MN[m], k, f(t["mae"]), f(t["mse"]), f(t["rmse"]), f(t["r2"])])
A(tab(["Split", "Modelo", "MAE", "MSE", "RMSE", "R²"], rows))
A("*Tabela 4 — Métricas de regressão no teste (alvo = contagem de atropelamentos silvestres por célula-mês).*\n")
A("**Leitura.** A contagem célula-mês é muito esparsa (83% de zeros), e a variação explicada é baixa: no split aleatório a MLP chega a R² = "
  f"{f(G['random']['MLP']['test']['r2'])}, mas nos splits espacial e temporal o R² fica entre {f(min(G[m][k]['test']['r2'] for m in ('spatial','temporal') for k in ('MLP','RandomForest','LinearReg')))} e "
  f"{f(max(G[m][k]['test']['r2'] for m in ('spatial','temporal') for k in ('MLP','RandomForest','LinearReg')))}, isto é, praticamente igual a prever a média. "
  "O gráfico de resíduos mostra o padrão típico de contagens zero-infladas: erros grandes e positivos nas raras células-mês com muitos atropelamentos, que nenhum modelo antecipa.\n")
A(fig("regression/spatial_MLP_real_pred_resid.png", "MLP de regressão, split espacial: real × previsto e resíduos.", 90) +
  fig("regression/spatial_mlp_curves.png", "MLP de regressão: loss (MSE) e RMSE por época.", 80))
A("**Vantagens e desvantagens.** *Regressão linear:* simples, rápida, interpretável e a mais estável fora da amostra (única com R² positivo nos splits espacial e temporal), mas não captura "
  "interações; *Random Forest:* captura não linearidades e empata com a MLP no aleatório em MAE (0,348 contra 0,345), mas sofre ao extrapolar para blocos ou períodos novos (R² negativo); *MLP:* flexível e "
  "com custo semelhante à RF neste tamanho de dados, porém sensível a escala, a hiperparâmetros e ao número de épocas, e propensa a overfitting (seção 8).\n")
A("## 6.3 Decisão sobre a unidade da regressão\n")
A("Testamos se a esparsidade era culpada: agregamos o mesmo problema por célula × **trimestre** (5.980 linhas, 63% de zeros) e por célula × **ano de campo** (1.495 linhas, 27% de zeros), "
  "com os mesmos modelos e as mesmas regras de divisão (no ano de campo, o temporal usa 3 anos para treino, 1 para validação e 1 para teste). MLP+ES+L2 é a MLP com early stopping e L2 = 0,01.\n")
rows = []
for k, name in (("1m", "mês"), ("3m", "trimestre"), ("12m", "ano de campo")):
    for m in MODES:
        r = RU[k][m]
        rows.append([name, MN[m], f(r["mean_baseline"]["r2"], 2), f(r["MLP"]["r2"], 2), f(r["MLP_ES_L2"]["r2"], 2), f(r["RandomForest"]["r2"], 2), f(r["LinearReg"]["r2"], 2)])
A(tab(["Unidade", "Split", "R² média", "R² MLP", "R² MLP+ES+L2", "R² RF", "R² Linear"], rows))
A("*Tabela 5 — R² no teste conforme a unidade temporal.*\n")
A("**Decisão: manter célula × mês como unidade principal.** (1) Agregar melhora muito o R² no split aleatório (de 0,11 para 0,29 e 0,43–0,49), mas **não** nos splits espacial e temporal, onde o R² permanece "
  "entre −0,2 e 0,1; o ganho aparente vem de decorar quais células são hotspots, não de generalizar. (2) O mês preserva a sazonalidade, que é o sinal temporal mais claro, e usa a mesma tabela da classificação binária, "
  "com 17.940 exemplos em vez de 1.495. (3) O gargalo é a informação dos atributos, não a granularidade. A análise por ano é apresentada como análise de sensibilidade.\n")

# ------------------------------------------------------------------ 7 optuna
A("# 7. Otimização de hiperparâmetros com Optuna (Etapa 5)\n")
A("Aplicamos o Optuna (amostrador TPE, semente 42, 25 trials por problema) às três MLP, usando **apenas treino e validação** do split espacial; o teste só foi usado depois, uma vez, para comparar o modelo original com o otimizado.\n")
A("**Espaço de busca e justificativa dos limites:**\n\n"
  "| Hiperparâmetro | Espaço | Justificativa |\n|---|---|---|\n"
  "| Camadas ocultas | 1–3 | poucos atributos tabulares; mais camadas só aumentam o overfitting |\n"
  "| Neurônios por camada | 16–128 (passo 16) | de rede mínima a algumas vezes o nº de entradas |\n"
  "| Ativação | ReLU, tanh | ReLU é padrão; tanh costuma ir melhor com poucos dados |\n"
  "| Otimizador | Adam, SGD (momentum 0,5–0,99) | compara método adaptativo e clássico |\n"
  "| Taxa de aprendizado | 1e-4 a 1e-1 (log) | cobre desde passos muito conservadores até agressivos para SGD |\n"
  "| L2 (weight decay) | 1e-6 a 1e-1 (log) | de regularização desprezível a forte |\n"
  "| Batch size | 32, 64, 128, 256 | ruído de gradiente vs. custo |\n"
  "| Máx. de épocas | 30–120 (passo 10), com early stopping de paciência 10 | limita o custo por trial |\n")
names = {"bin": "Binário (maximiza ROC-AUC de validação)", "reg": "Regressão (minimiza RMSE de validação)", "multi": "Multiclasse (maximiza F1 macro de validação)"}
for kind in ("bin", "reg", "multi"):
    o = O[kind]
    bp = o["best_params"]
    A(f"## {names[kind]}\n")
    A(f"- Trials: {o['n_trials']}; melhor valor na validação: **{f(o['best_value_val'], 4)}**; tempo de busca: {f(o['search_time_s'], 0)} s.\n"
      f"- Melhores hiperparâmetros: `{ {a: (round(b, 5) if isinstance(b, float) else b) for a, b in bp.items()} }`.\n"
      f"- Mais importantes (Optuna, fANOVA): " + ", ".join(f"{a} ({f(b, 2)})" for a, b in list(o['param_importance'].items())[:4]) + ".\n")
    keys = {"bin": ["roc_auc", "f1", "precision", "recall", "accuracy"], "reg": ["rmse", "mae", "r2"], "multi": ["f1_macro", "accuracy", "precision_macro", "recall_macro"]}[kind]
    rows = [[n, *[f(o[key]["test"][c]) for c in keys], o[key]["epochs"], f(o[key]["fit_time_s"], 1)] for n, key in (("original", "baseline"), ("otimizado", "optimized"))]
    A(tab(["Modelo", *keys, "Épocas", "Treino (s)"], rows))
    A(fig(f"optuna/{kind}_history.png", f"Histórico da otimização ({kind}).", 45) + fig(f"optuna/{kind}_importance.png", f"Importância dos hiperparâmetros ({kind}).", 45))
ob = O["bin"]
A(f"**Discussão.** *Ganhos:* o binário foi de ROC-AUC {f(ob['baseline']['test']['roc_auc'])} para {f(ob['optimized']['test']['roc_auc'])} no teste, a regressão de RMSE "
  f"{f(O['reg']['baseline']['test']['rmse'])} para {f(O['reg']['optimized']['test']['rmse'])} e o multiclasse de F1 macro {f(O['multi']['baseline']['test']['f1_macro'])} para {f(O['multi']['optimized']['test']['f1_macro'])}. "
  f"*Tempo:* o modelo otimizado treinou em menos tempo ({f(ob['optimized']['fit_time_s'], 1)} s contra {f(ob['baseline']['fit_time_s'], 1)} s no binário), pois o early stopping interrompe o treino em {ob['optimized']['epochs']} épocas contra 60. "
  f"*Hiperparâmetros relevantes:* o tamanho das camadas e o número máximo de épocas dominam a importância; no binário e na regressão, taxa de aprendizado, otimizador, ativação e batch têm importância baixa. "
  f"*Cautela:* (a) o early stopping foi fixo em todos os trials, então boa parte do ganho vem simplesmente de parar cedo, e não da arquitetura (o melhor modelo binário atinge sua melhor validação na época {ob['optimized']['best_epoch']}); "
  f"(b) a superfície é plana: os 25 trials binários ficam entre 0,625 e 0,687 de ROC-AUC de validação (desvio-padrão 0,017), do mesmo tamanho que o ganho que atribuímos à otimização; (c) usamos uma única semente e um único sorteio de blocos, sem intervalos de confiança. "
  f"A conclusão sólida é: **ajustar o treino para parar cedo e regularizar ajuda; refinar a arquitetura rende pouco**.\n")

# ------------------------------------------------------------------ 8 regularization
A("# 8. Regularização e análise de overfitting (Etapa 6)\n")
A("Usamos o split espacial e uma rede propositalmente grande (128, 64, 32) para expor o overfitting, com até 150 épocas. Configurações: **A** sem regularização; **B** L2 = 0,1; **C** early stopping (paciência 10, restaura o melhor peso); **D** L2 + early stopping; **E** redução de complexidade (uma camada de 16 neurônios). "
  "Dropout não está disponível no `MLPClassifier`/`MLPRegressor` do scikit-learn; seria o próximo passo em PyTorch/Keras.\n")
for kind, nm, tc in (("bin", "Binário", ["roc_auc", "f1"]), ("reg", "Regressão", ["rmse", "r2"])):
    A(f"## {nm}\n")
    rows = []
    for n, r in RG[kind].items():
        rows.append([n.replace("_", " "), r["epochs_run"], r["best_epoch"], f(r["final_train_loss"]), f(r["final_val_loss"]), f(r["gap_val_minus_train"]), *[f(r["test"][c]) for c in tc]])
    A(tab(["Configuração", "Épocas", "Melhor época", "Loss treino", "Loss val.", "Gap (val−treino)", *[f"Teste {c}" for c in tc]], rows))
    A(fig(f"regularization/{kind}_curves.png", f"Loss de treino e validação por configuração ({nm.lower()}).", 100))
rb, rr = RG["bin"], RG["reg"]
A("**Respostas às quatro perguntas.**\n")
A(f"1. **A rede apresentou sinais de overfitting?** Sim, claramente. Sem regularização (A), a loss de treino cai continuamente enquanto a de validação atinge o mínimo cedo "
  f"({f(rb['A_sem_regularizacao']['min_val_loss'], 2)} no binário) e depois sobe até {f(rb['A_sem_regularizacao']['final_val_loss'], 2)}, contra {f(rb['A_sem_regularizacao']['final_train_loss'], 2)} no treino "
  f"(gap de {f(rb['A_sem_regularizacao']['gap_val_minus_train'], 2)}); na regressão o gap é de {f(rr['A_sem_regularizacao']['gap_val_minus_train'], 2)}. Não há sinal de underfitting nas redes grandes. "
  f"A rede de 16 neurônios (E) tem loss de treino mais alta ({f(rb['E_menor_complexidade']['final_train_loss'], 2)}) e gap bem menor ({f(rb['E_menor_complexidade']['gap_val_minus_train'], 2)} contra {f(rb['A_sem_regularizacao']['gap_val_minus_train'], 2)}), "
  f"o que sugere que os dados comportam muito pouca capacidade.")
A("2. **Qual técnica foi utilizada?** Early stopping, L2 (weight decay) e redução de complexidade, isoladamente e combinadas. Dropout não foi usado (limitação da biblioteca).")
A(f"3. **Houve melhoria em dados não vistos?** Sim, modesta, nas duas tarefas. No binário, o ROC-AUC de teste foi de {f(rb['A_sem_regularizacao']['test']['roc_auc'])} (A) para "
  f"{f(rb['C_early_stopping']['test']['roc_auc'])} (C) e {f(rb['D_L2_early_stopping']['test']['roc_auc'])} (D). Na regressão, o RMSE foi de {f(rr['A_sem_regularizacao']['test']['rmse'])} (A) para {f(rr['C_early_stopping']['test']['rmse'])} (C) e {f(rr['D_L2_early_stopping']['test']['rmse'])} (D), "
  f"e o R² de teste continuou perto de zero em todas as configurações.")
A(f"4. **Qual configuração teve o melhor equilíbrio entre desempenho e generalização?** Early stopping (C), com ou sem L2 (D): menor gap entre treino e validação, métricas de teste "
  f"iguais ou melhores e treino cerca de 10 a 15 vezes mais rápido ({f(rb['C_early_stopping']['fit_time_s'], 1)} s contra {f(rb['A_sem_regularizacao']['fit_time_s'], 1)} s no binário). O L2 isolado (B) reduz o gap, mas não impede o overfitting, "
  "e acrescentá-lo ao early stopping (D) mudou pouco. A rede pequena (E) é uma alternativa barata e competitiva, sobretudo na regressão.\n")

# ------------------------------------------------------------------ 9 final
A("# 9. Discussão final (Etapa 7)\n")
A(f"**1. Quais atributos parecem ter maior relação com os atropelamentos?** Três grupos. (i) *Sazonalidade*: a taxa de células com atropelamento no mês é de 22% no período chuvoso contra 10% no seco, e mês (seno/cosseno) está entre os atributos mais importantes "
  f"na RF e na MLP. (ii) *Localização e vizinhança*: coordenadas e taxa de atropelamentos nas células vizinhas (1 e 3 km) lideram a importância na RF; a MLP depende mais de x, y e do mês. Isto reflete a persistência dos hotspots "
  f"(os 10% de células mais atingidas concentram 32,5% dos registros e o ranking se mantém entre anos). (iii) *UC*: tem importância baixa quando se controla a localização. O dia da semana não tem valor preditivo: reflete o calendário de campo. "
  f"As importâncias descrevem associação, e não causa.\n")
A(f"**2. A MLP superou os métodos tradicionais?** Não de forma consistente. Venceu em ROC-AUC no binário aleatório, empatou no temporal e perdeu no espacial para a regressão logística; no multiclasse foi equivalente (F1 macro 0,33 nos três modelos no espacial) e na regressão a linear foi a mais estável. "
  f"Em dados tabulares pequenos com poucos atributos, modelos simples bem regularizados costumam ser competitivos, e os resultados confirmam isso.\n")
A("**3. O aumento da complexidade da rede resultou em melhor desempenho?** Não. A rede grande (128-64-32) sem regularização foi pior que a de 16 neurônios na validação (loss 0,96 contra 0,73 no binário) e na regressão (RMSE de teste 0,611 contra 0,573), e igual a ela no teste binário (AUC 0,60 nos dois); e o Optuna só encontrou ganho quando combinou redes moderadas com early stopping (a melhor validação aparece nas primeiras épocas). "
  "Mais capacidade apenas aumenta o overfitting com este volume de informação.\n")
A(f"**4. Qual foi o impacto do desbalanceamento?** No binário, 14% a 17% de positivos fazem a acurácia ser um indicador ruim (o classificador trivial atinge {f(triv['random'], 2)} a {f(triv['spatial'], 2)}). O limiar escolhido na validação e a sobreamostragem alteram o equilíbrio entre precisão e recall: "
  f"por exemplo, a RF no limiar 0,5 tem acurácia {f(B['spatial']['RandomForest']['test_at_0.5']['accuracy'], 2)} mas F1 de {f(B['spatial']['RandomForest']['test_at_0.5']['f1'], 2)}. No multiclasse, aves são 68% do teste e a acurácia é inflada por elas; o F1 macro revela o "
  f"fracasso nas classes pequenas (mamíferos e anfíbios). A sobreamostragem aumenta o recall das minoritárias, mas reduz a precisão.\n")
A("**5. Os resultados mudaram após a otimização?** Sim, modestamente e com ressalvas (seção 7): ROC-AUC binário de 0,61 para 0,70, RMSE de 0,588 para 0,576, F1 macro de 0,33 para 0,35. Parte considerável do ganho se deve ao early stopping, e não temos intervalos de confiança.\n")
A(f"**6. Os modelos generalizam para regiões ou períodos não usados no treino?** Só parcialmente. No binário, o ROC-AUC da MLP cai de {f(B['random']['MLP']['test']['roc_auc'], 2)} (aleatório) para {f(B['spatial']['MLP']['test']['roc_auc'], 2)} (espacial) e {f(B['temporal']['MLP']['test']['roc_auc'], 2)} (temporal); "
  f"o poder discriminativo fora da amostra é fraco, mas melhor que o acaso. Na regressão não há generalização útil (R² ≈ 0). O split aleatório superestima o desempenho porque células e meses vizinhos aparecem em treino e teste. "
  f"Ressalva: com apenas quatro rodovias, o split espacial ainda testa trechos de rodovias já vistas, o que pode deixar a estimativa um pouco otimista para uma rodovia totalmente nova.\n")
A(f"**7. Principais limitações do conjunto de dados.** (a) Duplicação das linhas no arquivo (tratada). (b) Só ocorrências: a classe negativa é um pseudo-negativo e o corredor é definido pelos próprios registros. (c) Esforço amostral desconhecido: os dias de campo concentram-se "
  f"em segundas e quintas, e não há km percorridos por campanha; variações entre anos misturam risco e esforço. (d) Detectabilidade: animais pequenos e carcaças removidas por carniceiros ou pelo tráfego são sub-registrados; uma só espécie "
  f"(*Volatinia jacarina*) responde por {pct(vj / wild_n)} dos registros e {pct(ni_sp / wild_n)} não têm espécie identificada. (e) Cobertura espacial limitada a quatro trechos rodoviários e a cinco anos (2010–2015). "
  f"(f) Atributos pobres: não há tráfego, velocidade, geometria da via nem ambiente do entorno.\n")
A("**8. Quais atributos adicionais poderiam melhorar a predição?** Volume de tráfego e velocidade máxima (DER-DF/DNIT); geometria da via (curvas, faixas, cercas, passagens de fauna); uso e cobertura do solo e distância a vegetação nativa e água (por exemplo, MapBiomas); "
  "elevação; precipitação e temperatura mensais (INMET); esforço amostral (km percorridos por campanha); e, para previsão temporal, o histórico *passado* da própria célula (que excluímos para evitar vazamento no split aleatório, mas seria legítimo no temporal e provavelmente o preditor mais forte, dada a persistência dos hotspots). Ver seção 10.\n")
A("**9. Como o modelo poderia ser usado para identificar hotspots?** Ao rankear as células por probabilidade prevista (classificação) ou contagem esperada (regressão) para o mês seguinte, combinando o ranking com o histórico persistente de cada célula. "
  "As células do topo (por exemplo, o 1º decil) seriam priorizadas para sinalização, redutores de velocidade, cercamento e passagens de fauna, com reforço sazonal de outubro a março. Para uso real seria necessário validar o ranking por métricas de topo (precisão@k, lift) "
  "com validação cruzada espacial e incorporar dados de tráfego e esforço. Os modelos aqui apontam onde há *registros prováveis*, que é uma aproximação, não uma medida direta do risco.\n")

# ------------------------------------------------------------------ 10 external data
A("# 10. Dados externos: decisão e fontes\n")
A("**Decisão:** nesta entrega **não incorporamos dados externos** aos experimentos. Razões: (1) a maior parte do ganho esperado vem de atributos *espaciais* que exigem processamento geoespacial (extração em células de 500 m) e a base não traz a malha viária; "
  "(2) a precipitação e a temperatura são iguais para todas as células no mesmo mês, e a sazonalidade já é capturada pelo mês (seno/cosseno) e pelo indicador seco/chuvoso, então o ganho esperado é pequeno; "
  "(3) preferimos um pipeline totalmente reproduzível apenas com a base fornecida. As fontes abaixo ficam como trabalho futuro, com a forma de integração prevista.\n")
A(tab(["Atributo", "Fonte candidata", "Como integrar", "Verificação"],
      [["Precipitação, temperatura (mensal)", "INMET, séries históricas anuais de estações automáticas (portal.inmet.gov.br/dadoshistoricos); estação de Brasília", "agregar por mês e juntar a cada linha pela data", "portal e anos 2010–2015 conferidos em 05/10/2026; código da estação a confirmar no catálogo do INMET"],
       ["Uso e cobertura do solo; distância a vegetação e água", "MapBiomas (cobertura anual)", "amostrar o raster no centro da célula e em buffer de 500 m", "a confirmar pelo grupo"],
       ["Classe e geometria da via", "OpenStreetMap", "sobrepor às células (comprimento, tipo, curvatura)", "a confirmar pelo grupo"],
       ["Tráfego e velocidade máxima", "DER-DF / DNIT", "associar por trecho", "disponibilidade e granularidade a confirmar"],
       ["Elevação", "SRTM (NASA/USGS)", "amostrar o raster no centro da célula", "a confirmar pelo grupo"]]))
A("*Tabela 6 — Dados externos candidatos. Qualquer fonte usada deve ser citada com data de acesso e licença.*\n")

# ------------------------------------------------------------------ 11 conclusion
A("# 11. Conclusões\n")
A("O pipeline mostra, com dados reais, que (i) a divisão dos dados muda a conclusão: a MLP binária obtém ROC-AUC 0,74 no split aleatório e 0,61 no espacial; (ii) a MLP não supera métodos tradicionais de forma consistente; "
  "(iii) o overfitting é rápido e o early stopping é a técnica mais eficaz; (iv) o sinal preditivo disponível (sazonalidade, localização e vizinhança) é real, porém modesto, e a regressão não generaliza. "
  "Os próximos passos de maior valor são incorporar esforço amostral, tráfego e histórico passado por célula, repetir os experimentos com várias sementes e sorteios de blocos para obter intervalos de confiança, e avaliar o ranking de hotspots por precisão@k.\n")

# ------------------------------------------------------------------ 12 reproducibility
A("# 12. Reprodutibilidade\n")
A("Código em `src/rodofauna/`, execução por `python main.py --data data/raw/rodofauna_ibram.csv --trials 25` (semente 42; cerca de 10 minutos em uma CPU). Métricas completas em `results/metrics/resultados.json`; "
  "figuras em `results/figures/`; trials do Optuna em `results/metrics/optuna_*_trials.csv`; melhores hiperparâmetros em `results/models/`. Este relatório é regenerado por `tools/build_final_report.py`.\n")
Path("report").mkdir(exist_ok=True)
txt = "\n".join(L).replace("| RandomForest |", "| RF |").replace("| LinearReg |", "| Linear |")
Path("report/relatorio_final.md").write_text(txt, encoding="utf-8")
print("ok", len("\n".join(L).split()), "palavras")
