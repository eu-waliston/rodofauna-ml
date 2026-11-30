"""Baixa a camada 'Programa Rodofauna Atropelada' (FeatureServer/2) do IBRAM para CSV.

Rode na SUA maquina (precisa de internet). A camada foi marcada como 'inativa' no portal de
dados abertos do GDF em 31/01/2024; se o servico nao responder, exporte a tabela pelo mapa
indicado no enunciado (ou peca o CSV ao professor) e salve em data/raw/.
"""
import requests, pandas as pd
URL = ("https://onda.ibram.df.gov.br/server/rest/services/Monitoramento_Ambiental/"
       "Programa_Rodofauna_Atropelada/FeatureServer/2/query")
rows, offset = [], 0
while True:
    r = requests.get(URL, params={"where": "1=1", "outFields": "*", "returnGeometry": "false", "f": "json",
                                  "resultOffset": offset, "resultRecordCount": 1000}, timeout=60)
    r.raise_for_status()
    feats = r.json().get("features", [])
    if not feats:
        break
    rows += [f["attributes"] for f in feats]
    offset += len(feats)
    print(offset, "registros")
pd.DataFrame(rows).to_csv("data/raw/rodofauna_ibram.csv", index=False)
print("salvo em data/raw/rodofauna_ibram.csv")
