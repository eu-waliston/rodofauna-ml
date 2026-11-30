# RodoFauna-ML

**Predição de atropelamentos e identificação de *hotspots* de fauna silvestre no Distrito Federal com redes neurais (MLP) e modelos tradicionais.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-MLP%20%7C%20RF-orange)
![Optuna](https://img.shields.io/badge/Optuna-TPE-4c9be8)

Trabalho de Aprendizado Supervisionado da disciplina de Inteligência Artificial (UFSM). O projeto constrói, sobre dados reais do **Projeto RodoFauna (IBRAM/DF, 2010–2015)**, um pipeline completo de aprendizado de máquina: análise exploratória, pré-processamento, engenharia de atributos, classificação binária e multiclasse, regressão, comparação entre MLP e métodos tradicionais, otimização de hiperparâmetros com Optuna e análise de overfitting.

> **Pergunta central:** quanto do desempenho medido é generalização de verdade e quanto é *memória geográfica*? Dois atropelamentos vizinhos são parecidos, então dividir os dados ao acaso infla os resultados. Por isso todos os experimentos usam três divisões: **aleatória**, **espacial** (blocos de 5 km inteiros) e **temporal** (passado → futuro).

![Distribuição espacial dos atropelamentos](results/figures/eda/espacial.png)

## Principais resultados

Métricas no **conjunto de teste**, semente 42 (uma semente e um sorteio de blocos; diferenças de 0,02 a 0,03 não são conclusivas).

| Tarefa | Métrica | Divisão | MLP | Random Forest | Reg. logística / linear |
|---|---|---|---|---|---|
| Binária (hotspot) | ROC-AUC | aleatória | **0,74** | 0,70 | 0,71 |
| | | espacial | 0,61 | 0,64 | **0,71** |
| | | temporal | 0,73 | 0,73 | 0,70 |
| Multiclasse (grupo taxonômico) | F1 macro | aleatória | 0,33 | **0,42** | 0,32 |
| | | espacial | 0,33 | 0,34 | 0,33 |
| | | temporal | 0,33 | 0,30 | 0,31 |
| Regressão (contagem célula-mês) | R² | aleatória | **0,11** | 0,03 | 0,07 |
| | | espacial | −0,03 | −0,05 | **0,04** |
| | | temporal | −0,08 | −0,14 | **0,03** |

**O que os resultados mostram**

1. **A divisão dos dados muda a conclusão.** A MLP binária cai de AUC 0,74 (aleatória) para 0,61 (espacial); a regressão logística praticamente não perde (0,71 nos dois).
2. **A MLP não superou os métodos tradicionais** de forma consistente.
3. **O overfitting é rápido e o early stopping é a técnica mais eficaz:** a diferença entre a loss de validação e a de treino cai de 0,51 para 0,08, o AUC de teste sobe de 0,60 para 0,66 e o treino fica 13× mais rápido.
4. **O Optuna ajuda pouco além do early stopping:** AUC de teste de 0,61 para 0,70 (25 trials), mas o early stopping era fixo e os trials caem numa faixa estreita de validação.
5. **O sinal existe, mas é modesto:** sazonalidade, localização e vizinhança espacial predizem alguma coisa; a regressão (83% de zeros) não generaliza (R² ≈ 0).

![Overfitting e regularização](results/figures/regularization/bin_curves.png)

## Dados

| Item | Descrição |
|---|---|
| Fonte | camada *Programa Rodofauna Atropelada* do IBRAM/DF (GIS do Instituto Brasília Ambiental) |
| Período | abril de 2010 a março de 2015 (484 percursos) |
| Arquivo | `data/raw/ProgramaRodofaunaAtropelada.xlsx` (e `rodofauna_ibram.csv`, a mesma tabela em CSV) |
| Registros | 4.422 silvestres (aves 3.009, répteis 690, mamíferos 448, anfíbios 274, 1 não identificado) + 742 domésticos |

**Atenção — duplicação:** o arquivo original tem **10.328 linhas, mas só 5.164 `id` únicos**: cada registro aparece duas vezes. `clean_dataset` remove as cópias por `id`; sem isso haveria vazamento entre treino e teste.

`data/raw/rodofauna_SINTETICO_demo.csv` é uma base **sintética**, usada só para testar o código. Nunca entra nos resultados.

> Os dados pertencem ao IBRAM/DF. Antes de publicar o repositório, confirme os termos de uso e redistribuição da base e, se necessário, remova `data/raw/` e deixe apenas as instruções de obtenção.

## Metodologia em resumo

- **Unidade de análise:** célula de 500 m × mês de campo (299 células × 60 meses = 17.940 linhas, 17% positivas).
- **Classe negativa:** a base só tem ocorrências, então "sem ponto" não prova "sem risco". Positivo = pelo menos um atropelamento silvestre na célula no mês; negativo = célula de uma via monitorada, em mês de campo, **sem registro observado** (pseudo-negativo, discutido como limitação).
- **Atributos:** coordenadas UTM da célula, mês (seno/cosseno), estação seca, nº de células vizinhas na via, UC e **taxa de atropelamento das células vizinhas (1 e 3 km)**, calculada **só com o treino** e **sem a própria célula**.
- **Pré-processamento:** `StandardScaler` + `OneHotEncoder`, ajustados só no treino.
- **Modelos (mesmas matrizes para todos):** MLP (scikit-learn, treinada época a época), Random Forest e regressão logística/linear.
- **Desbalanceamento:** sobreamostragem aleatória no treino da MLP; `class_weight` na RF e na logística; limiar do binário escolhido na **validação**.
- **Divisões 70/15/15:** `random`, `spatial` e `temporal`. O teste nunca escolhe hiperparâmetro, limiar nem época.
- **Optuna:** 25 trials por problema (TPE), só com treino e validação.
- **Regularização:** L2, early stopping e redução de complexidade (Dropout não existe no `MLPClassifier`).

## Estrutura do repositório

```text
rodofauna-ml/
├── main.py                    # orquestra o pipeline (linha de comando)
├── setup_env.sh               # cria o .venv e instala as dependências
├── run_all.sh                 # execução rápida ou completa
├── requirements.txt
├── src/rodofauna/
│   ├── io.py                  # leitura e limpeza da base
│   ├── features.py            # atributos, célula × mês, divisões treino/val/teste
│   ├── models.py              # MLPTrainer, métricas, importância por permutação
│   ├── experiments.py         # binário, multiclasse, regressão, Optuna, regularização
│   ├── eda.py                 # análise exploratória
│   ├── plots.py               # figuras
│   └── report.py              # esqueleto automático do relatório
├── tools/                     # geração de relatórios/documentos, demo rápida, base sintética
├── data/raw/                  # base do IBRAM (xlsx e csv) e base sintética de teste
├── results/
│   ├── metrics/               # resultados.json, trials do Optuna, tabelas da EDA
│   ├── models/                # melhores hiperparâmetros do Optuna
│   └── figures/               # gráficos (eda, binary, multiclass, regression, optuna, regularization)
└── report/                    # relatório final e documentação técnica do código
```

## Instalação e execução

Requer **Python 3.10 ou mais novo** (testado em Linux).

```bash
git clone <URL-DO-REPOSITORIO> && cd rodofauna-ml
bash setup_env.sh          # cria .venv e instala as dependências
bash run_all.sh            # teste rápido (~3 min) → results_quick/
bash run_all.sh full       # execução completa (~10–15 min) → results/
```

Sem os scripts:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py --data data/raw/rodofauna_ibram.csv --trials 25
```

Em Ubuntu/Debian, se `venv` falhar: `sudo apt install python3-venv python3-pip`.

### Argumentos do `main.py`

| Argumento | Padrão | Significado |
|---|---|---|
| `--data` | (obrigatório) | CSV, XLSX ou JSON/GeoJSON da camada |
| `--out` | `results` | pasta de saída |
| `--seed` | `42` | semente (divisões, sorteios, modelos) |
| `--trials` | `30` | trials do Optuna por problema (os resultados usam 25) |
| `--epochs` | `60` | épocas da MLP base |
| `--splits` | `random,spatial,temporal` | divisões a executar |
| `--primary-split` | `spatial` | divisão usada no Optuna e na regularização |
| `--quick` | desligado | execução rápida (RF menor, menos épocas) |
| `--skip` | vazio | etapas a pular: `optuna`, `reg`, `multi` |

### Demonstração rápida (~10 s)

```bash
python tools/demo_ao_vivo.py
```

Mostra a limpeza (duplicatas), a unidade de análise, as três divisões (no split espacial há 0 células em comum entre treino e teste; no aleatório, 299) e o atributo de vizinhança calculado só com o treino.

### Saídas

`results/metrics/resultados.json` (todas as métricas), `results/metrics/optuna_*_trials.csv`, `results/models/optuna_best_params_*.json` e as figuras em `results/figures/`. Os relatórios são gerados a partir desses arquivos (nenhum número é copiado à mão).

## Documentação

| Documento | Conteúdo |
|---|---|
| [`report/relatorio_final.pdf`](report/relatorio_final.pdf) | relatório técnico completo (EDA, metodologia, resultados, discussão) |
| [`report/documentacao_codigo.pdf`](report/documentacao_codigo.pdf) | documentação técnica do código: o que cada função faz e por que foi escrita assim |
| [`report/resumo_codigo_classes.pdf`](report/resumo_codigo_classes.pdf) | resumo curto de módulos e da classe `MLPTrainer` |

Para regenerar os documentos (requer `pandoc` e LibreOffice instalados):

```bash
python tools/export_report.py      # relatório final (md, docx, pdf)
python tools/build_code_doc.py     # documentação do código (md, docx, pdf)
```

## Reprodutibilidade

- Semente fixa (`--seed 42`) em divisões, sorteios e modelos.
- Os resultados do relatório foram gerados com **scikit-learn 1.8, pandas 3.0 e Optuna 5.0**; versões mais novas podem alterar as casas decimais, mas não as conclusões.
- `MLPClassifier` só aceita `sample_weight` em versões recentes do scikit-learn; a sobreamostragem funciona em qualquer versão ≥ 1.3.

## Limitações

- **Pseudo-negativos:** o corredor monitorado é definido pelos próprios registros (viés de seleção).
- **Uma semente e um sorteio de blocos**, sem validação cruzada espacial nem intervalos de confiança.
- **Só quatro rodovias** e cinco anos: o split espacial ainda testa trechos de rodovias que aparecem no treino.
- **Sem esforço amostral** (km percorridos por campanha), tráfego, velocidade nem uso do solo; animais pequenos são sub-registrados.
- **Early stopping fixo no Optuna:** confunde o efeito da busca com o da parada precoce.
- **Sem Dropout** (limitação do `MLPClassifier`); portar `MLPTrainer` para PyTorch seria o passo seguinte.

## Próximos passos

Validação cruzada espacial com várias sementes; histórico passado de cada célula para o split temporal; dados externos (tráfego, uso do solo, chuva do INMET); modelos de contagem (Poisson) para a regressão; Dropout em PyTorch; avaliação do ranking de hotspots por precisão@k.

## Tecnologias

Python · NumPy · pandas · SciPy · scikit-learn · Optuna · Matplotlib

## Autor, licença e créditos

- **Autor:** [seu nome] — [curso], Universidade Federal de Santa Maria (UFSM).
- **Licença:** [defina, por exemplo MIT para o código, e adicione o arquivo `LICENSE`]. Os dados seguem as condições do IBRAM/DF.
- **Dados:** Projeto RodoFauna, Instituto Brasília Ambiental (IBRAM/DF).
