"""Cache STFT -> atributos área × banda por janela (portado de melhorias_lembrou.ipynb, do Pedro).

Para cada janela de N colunas válidas: normaliza (por rato, por sessão ou nada), corta em `fmax` e tira a média
de cada área (cfg.AREAS) em cada banda (cfg.BANDAS). Eletrodo não gravado = NaN e fica fora da média; área
inteira ausente = NaN (o modelo imputa com a média do treino).

Como o NaN só aparece por eletrodo (constante no tempo), a média por coluna seguida da média na janela é igual
à média conjunta do notebook do Pedro.
"""
import warnings

import numpy as np
import pandas as pd

from modelo import config as cfg

MODOS = ("rato", "sessao", "nenhuma")   # "sessao" só existe para reproduzir a seleção do Pedro (não é padrão)
NOMES = [f"{a}_{b}" for a in cfg.AREAS for b in cfg.BANDAS]


def sessoes_analise(cache=cfg.CACHE, excluir_ratos=()):
    """Sessões T com rótulo, de ratos que têm "Sim" e "Não"."""
    t = pd.read_csv(f"{cache}/sessoes.csv", dtype={"cond": str})
    t = t[(t.lembrou >= 0) & ~t.rato.isin(excluir_ratos)]
    ok = t.groupby("rato").lembrou.nunique() == 2
    return t[t.rato.isin(ok[ok].index)].reset_index(drop=True)


def _ler(stem, cache, n_cols, teta, semente, k):
    with np.load(f"{cache}/{stem}.npz") as z:
        S, valido, freqs = z["S"].astype(np.float64), z["valido"], z["freqs"]
    ini = cfg.rep.janelas(valido, n_cols)
    if teta:   # controle positivo: +6 dB de teta num trecho de 1 s sorteado em cada janela
        rng = np.random.default_rng([semente, k])
        sel = np.where((freqs >= cfg.TETA_CONTROLE[0]) & (freqs <= cfg.TETA_CONTROLE[1]))[0]
        larg = int(1 * cfg.FS / cfg.HOP)
        for i in ini:
            a = i + rng.integers(0, n_cols - larg + 1)
            S[:, sel[:, None], np.arange(a, a + larg)[None, :]] += 6.0
    return S, valido, freqs, ini


def montar(sessoes, modo=cfg.NORMALIZACAO, fmax=cfg.FMAX_MODELO, n_cols=cfg.N_COLS, cache=cfg.CACHE,
           controle_positivo=False, semente=0):
    """Devolve A (janelas × 20) e meta (sessao, rato, cond, y, d2, t0).

    `sessoes`: DataFrame com stem, rato (e cond, lembrou, d2 se houver). Com modo="rato", a média e o desvio
    de cada rato saem de todas as sessões dele que estão em `sessoes` (sem usar rótulo)."""
    assert modo in MODOS, modo
    sessoes = sessoes.reset_index(drop=True)
    teta = lambda r: controle_positivo and r.get("lembrou", 0) == 1  # noqa: E731

    # 1ª passada: estatísticas por sessão nas colunas válidas
    est = {}
    for k, r in sessoes.iterrows():
        S, valido, _, _ = _ler(r.stem, cache, n_cols, teta(r), semente, k)
        V = S[:, :, valido]
        est[r.stem] = (V.sum(2), (V ** 2).sum(2), V.shape[2])
    chave = (lambda r: r.stem) if modo == "sessao" else (lambda r: r.rato)
    tot = {}
    for _, r in sessoes.iterrows():
        a, b, n = est[r.stem]
        A_, B_, N_ = tot.get(chave(r), (0, 0, 0))
        tot[chave(r)] = (A_ + a, B_ + b, N_ + n)

    # 2ª passada: normaliza, resume por área × banda em cada coluna e tira a média de cada janela
    linhas, meta = [], []
    for k, r in sessoes.iterrows():
        S, valido, freqs, ini = _ler(r.stem, cache, n_cols, teta(r), semente, k)
        if len(ini) == 0:
            continue
        if modo != "nenhuma":
            A_, B_, N_ = tot[chave(r)]
            m = A_ / N_
            d = np.sqrt(np.maximum(B_ / N_ - m ** 2, 0)) + 1e-6
            S = (S - m[:, :, None]) / d[:, :, None]
        cols = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # área sem eletrodo -> NaN
            for ch in cfg.AREAS.values():
                for lo, hi in cfg.BANDAS.values():
                    sel = (freqs >= lo) & (freqs < hi) & (freqs <= fmax)
                    cols.append(np.nanmean(S[list(ch)][:, sel], axis=(0, 1)))
        C = np.stack(cols)                                           # 20 × colunas
        cs = np.concatenate([np.zeros((len(C), 1)), np.cumsum(C, 1)], 1)
        linhas.append(((cs[:, ini + n_cols] - cs[:, ini]) / n_cols).T)
        meta += [dict(sessao=r.stem, rato=r.rato, cond=r.get("cond"), y=r.get("lembrou", -1),
                      d2=r.get("d2", np.nan), t0=int(i)) for i in ini]
    return np.concatenate(linhas).astype(np.float32), pd.DataFrame(meta)
