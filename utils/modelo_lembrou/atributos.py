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

from utils.modelo_lembrou import config as cfg

# "rato": média/desvio de todas as sessões T do rato (padrão da entrega)
# "dia": média/desvio das sessões de AMOSTRA (A1–A4) do mesmo rato × condição, ou seja, do mesmo dia de gravação
# "sessao", "nenhuma": só para reproduzir a comparação do Pedro (não são padrão)
# "dia_proprio": média/desvio do rato × condição com as PRÓPRIAS sessões em `sessoes` (sem rótulo); serve para
#   comparar sessões do mesmo dia (Sim × Não, ou teste × amostra)
MODOS = ("rato", "dia", "sessao", "nenhuma", "dia_proprio")
NOMES = [f"{a}_{b}" for a in cfg.AREAS for b in cfg.BANDAS]


def _tabela(cache):
    t = pd.read_csv(f"{cache}/sessoes.csv", dtype={"cond": str})
    return t.assign(tipo=t.tipo if "tipo" in t else "T")


def sessoes_analise(cache=cfg.CACHE, excluir_ratos=()):
    """Sessões T com rótulo, de ratos que têm "Sim" e "Não"."""
    t = _tabela(cache)
    t = t[(t.tipo == "T") & (t.lembrou >= 0) & ~t.rato.isin(excluir_ratos)]
    ok = t.groupby("rato").lembrou.nunique() == 2
    return t[t.rato.isin(ok[ok].index)].reset_index(drop=True)


def sessoes_amostra(cache=cfg.CACHE):
    """Sessões A (amostra, sem rótulo): a referência da normalização por dia."""
    t = _tabela(cache)
    return t[t.tipo == "A"].reset_index(drop=True)


def eletrodos_do_dia(cache=cfg.CACHE):
    """{(rato, cond): eletrodos (0-based) gravados em TODAS as sessões A e T daquele dia}.

    Dentro de um dia, todas as sessões usam o mesmo conjunto de eletrodos, para que a média de cada área seja
    comparável entre elas. Hoje só o R3 tem dias com conjuntos diferentes (R3 NOR: A1 e T1 com 16 eletrodos, as
    outras com 11; R3 75%: A1 sem o eletrodo 11)."""
    t = _tabela(cache)
    comum = t.groupby(["rato", "cond"]).canais.agg(
        lambda c: sorted(set.intersection(*(set(map(int, str(x).split())) for x in c))))
    return {k: np.array(v, int) - 1 for k, v in comum.items()}


def _ler(stem, cache, n_cols, teta, semente, k, manter=None):
    with np.load(f"{cache}/{stem}.npz") as z:
        S, valido, freqs = z["S"].astype(np.float64), z["valido"], z["freqs"]
    if manter is not None:                       # eletrodos fora do conjunto comum do dia viram NaN
        S[np.setdiff1d(np.arange(S.shape[0]), manter)] = np.nan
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
           controle_positivo=False, semente=0, referencia=None, ate_s=None):
    """Devolve A (janelas × 20) e meta (sessao, rato, cond, y, d2, t0).

    `sessoes`: DataFrame com stem, rato (e cond, lembrou, d2 se houver).
    modo="rato": média e desvio de cada rato com todas as sessões dele em `sessoes` (sem usar rótulo).
    modo="dia": média e desvio de cada rato × condição com as sessões A em `referencia` (padrão:
    sessoes_amostra()). Sessão T sem nenhuma A no mesmo dia fica de fora.
    ate_s: só as janelas que terminam até `ate_s` segundos do início do teste (t = 0 = 1º quadro do vídeo).
    A normalização continua usando as sessões de referência inteiras."""
    assert modo in MODOS, modo
    sessoes = sessoes.reset_index(drop=True)
    teta = lambda r: controle_positivo and r.get("lembrou", 0) == 1  # noqa: E731
    comum = eletrodos_do_dia(cache)
    manter = lambda r: comum.get((r.rato, r.get("cond")))  # noqa: E731

    # 1ª passada: estatísticas nas colunas válidas, somadas por grupo (sessão, rato ou dia)
    if modo == "dia":
        ref = (sessoes_amostra(cache) if referencia is None else referencia).reset_index(drop=True)
        chave = lambda r: (r.rato, r.cond)  # noqa: E731
        fontes = [(r, False, k) for k, r in ref.iterrows()]               # amostra: nunca recebe o controle
    else:
        chave = {"sessao": lambda r: r.stem, "dia_proprio": lambda r: (r.rato, r.cond)}.get(modo, lambda r: r.rato)
        fontes = [(r, teta(r), k) for k, r in sessoes.iterrows()]
    tot = {}
    if modo != "nenhuma":
        for r, t, k in fontes:
            S, valido, _, _ = _ler(r.stem, cache, n_cols, t, semente, k, manter(r))
            V = S[:, :, valido]
            A_, B_, N_ = tot.get(chave(r), (0, 0, 0))
            # nansum + contagem por eletrodo × frequência: um eletrodo que falta num dia (NaN) não pode apagar
            # esse eletrodo nos outros dias do rato (antes, na norma por rato, R3/R4/R5 perdiam áreas inteiras)
            tot[chave(r)] = (A_ + np.nansum(V, 2), B_ + np.nansum(V ** 2, 2), N_ + np.isfinite(V).sum(2))

    # 2ª passada: normaliza, resume por área × banda em cada coluna e tira a média de cada janela
    linhas, meta = [], []
    for k, r in sessoes.iterrows():
        if modo == "dia" and chave(r) not in tot:
            continue
        S, valido, freqs, ini = _ler(r.stem, cache, n_cols, teta(r), semente, k, manter(r))
        if ate_s is not None:
            ini = ini[(ini + n_cols) * cfg.HOP / cfg.FS <= ate_s]
        if len(ini) == 0:
            continue
        if modo != "nenhuma":
            A_, B_, N_ = tot[chave(r)]
            N_ = np.where(N_ > 0, N_, np.nan)                    # eletrodo nunca gravado no grupo -> NaN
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
