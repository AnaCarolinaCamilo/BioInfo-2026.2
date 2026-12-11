"""Sessões de teste com problema anotado em dados_eletro/dados_sessões_comportamento_acontecimentos.xlsx.

Critério fixado antes de rodar (palavras-chave na coluna "acontencimento", sem diferenciar maiúsculas):
  comportamento: o D2 da sessão não mede memória (o rato não explorou, mexeu no objeto, a tentativa falhou)
  sinal:         o LFP pode estar comprometido
Não entram: rearing, subir na parede, pular, tentar abrir a porta, LED (só o vídeo), "explorou bem".
"""
import re

import pandas as pd

from utils.modelo_lembrou import config as cfg

ARQ = cfg.RAIZ / "dados_eletro" / "dados_sessões_comportamento_acontecimentos.xlsx"
CRITERIOS = {
    "comportamento": r"derrub|roeu|troc|caiu|n[ãa]o explor|sem explora|explorou pouco|n[ãa]o fez|falha tentativa"
                     r"|fio preso|dormiu|cancel",
    "sinal": r"sinal ruim|desconect|sinal igual|mudan[çc]as no sinal|ru[ií]do|ver signal|mais de um v[ií]deo",
}
CONDICAO = {"0.25": "25", "0.5": "50", "0.75": "75", "NOR": "NOR"}


def ler(arq=ARQ):
    """Uma linha por sessão T anotada: stem, evento e os grupos em que ela cai."""
    x = pd.ExcelFile(arq)
    d = pd.concat([pd.read_excel(x, s).iloc[:, :8] for s in x.sheet_names], ignore_index=True)
    d.columns = ["rato", "data", "obj1", "obj2", "cond", "sessao", "tipo", "evento"]
    d["cond"] = d.cond.astype(str).map(CONDICAO)
    # condição com erro de digitação ("s", vazio): a mesma das outras sessões do rato naquela data
    moda = d.dropna(subset=["cond"]).groupby(["rato", "data"]).cond.agg(lambda c: c.mode().iat[0])
    falta = d.cond.isna()
    d.loc[falta, "cond"] = [moda.get((r, dt)) for r, dt in zip(d.rato[falta], d.data[falta])]
    t = d[d.sessao.astype(str).str.fullmatch(r"T\d") & d.evento.notna() & d.cond.notna()].copy()
    t["stem"] = t.rato + t.cond.map(lambda c: c if c == "NOR" else f"D{c}") + t.sessao
    for g, rx in CRITERIOS.items():
        t[g] = t.evento.str.contains(rx, flags=re.IGNORECASE, regex=True)
    return t[["stem", "evento", *CRITERIOS]].reset_index(drop=True)


def excluir(grupo):
    """Stems a excluir: 'comportamento', 'sinal' ou 'ambos'."""
    t = ler()
    sel = t.comportamento | t.sinal if grupo == "ambos" else t[grupo]
    return t[sel]
