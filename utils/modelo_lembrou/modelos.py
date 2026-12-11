"""Modelos da entrega de quarta. Todos são a mesma regressão logística; muda só a entrada.

R0  só a condição da sessão (régua de confusão)
M1  20 atributos área × banda (o modelo entregue)
M2  M1 + condição (o sinal acrescenta algo à condição?)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.modelo_lembrou import atributos as at
from utils.modelo_lembrou import config as cfg

CONDICOES = ("25", "50", "75", "NOR")


def logistica():
    return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=cfg.C_LOGISTICA, class_weight="balanced", max_iter=5000))


def condicao(meta):
    return np.stack([(meta.cond == c).to_numpy() for c in CONDICOES], 1).astype(np.float32)


def entradas(A, meta):
    """{nome: matriz de entrada} para R0, M1 e M2."""
    C = condicao(meta)
    return {"R0_condicao": C, "M1_areas_bandas": A, "M2_areas_bandas_condicao": np.hstack([A, C])}


def treinar_final(sessoes, destino):
    """M1 treinado com todos os ratos, com a configuração da entrega."""
    A, meta = at.montar(sessoes)
    mod = logistica().fit(A, meta.y.to_numpy())
    pacote = dict(modelo=mod, atributos=at.NOMES, normalizacao=cfg.NORMALIZACAO, fmax=cfg.FMAX_MODELO,
                  n_cols=cfg.N_COLS, parametros_cache=cfg.PARAMETROS_CACHE,
                  ratos_treino=sorted(sessoes.rato.unique()))
    joblib.dump(pacote, destino)
    return pacote


def prever(stems, arq_modelo, cache=cfg.CACHE):
    """P(lembrou) de cada sessão de um rato NOVO.

    `stems`: sessões T já no cache (rode utils.modelo_lembrou.dados antes), todas do mesmo rato. A normalização usa a média e o
    desvio dessas sessões (sem rótulo), por isso o modelo precisa de várias sessões do rato novo."""
    pacote = joblib.load(arq_modelo)
    sess = pd.DataFrame(dict(stem=list(stems), rato="novo"))
    A, meta = at.montar(sess, pacote["normalizacao"], pacote["fmax"], pacote["n_cols"], cache)
    p = pacote["modelo"].predict_proba(A)[:, 1]
    return meta.assign(p=p).groupby("sessao").p.mean().rename("p_lembrou")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="P(lembrou) por sessão de um rato novo")
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--modelo", required=True, type=Path)
    a = ap.parse_args()
    print(prever(a.stems, a.modelo).round(3).to_string())
