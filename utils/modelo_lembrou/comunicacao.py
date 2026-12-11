"""Atributos de comunicação entre áreas, calculados no sinal bruto (o cache STFT só tem potência).

Por janela de 4 s (as mesmas janelas do cache STFT):
  coerência teta (4–12 Hz) entre eletrodos, média por par de áreas  -> 10 atributos (4 dentro + 6 entre)
  acoplamento fase-amplitude (índice de modulação de Tort, 18 bins):
      fase de teta × amplitude de gama lento (30–55 Hz) e gama rápido (65–95 Hz), média por área -> 8 atributos

A razão teta/gama não entra: em dB ela é a diferença de duas potências, que a LogReg sobre áreas × bandas já
combina linearmente.

Cache: <cfg.CACHE>/comunicacao/<stem>.npz (F: janelas × 18, ini) e <stem>_controle.npz (controle positivo:
oscilação teta comum a todos os eletrodos, só nas sessões T "Sim").

Uso: python -m utils.modelo_lembrou.comunicacao   (calcula o cache; ~minutos, paralelo)
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, hilbert, sosfiltfilt

from utils.modelo_lembrou import config as cfg
from utils.modelo_lembrou.atributos import _tabela
from utils.modelo_lembrou.espectro import ler_mascara, ler_mat

DIR = cfg.CACHE / "comunicacao"
TETA, GAMAS = (4, 12), {"gama_lento": (30, 55), "gama_rapido": (65, 95)}
AREAS = list(cfg.AREAS)
PARES = [(a, b) for a, b in itertools.combinations_with_replacement(AREAS, 2)]
NOMES = [f"coh_teta_{a}-{b}" for a, b in PARES] + [f"pac_{a}_{g}" for a in AREAS for g in GAMAS]
N_BINS = 18
SEG, PASSO = cfg.FS, cfg.FS // 2          # coerência: segmentos de 1 s com 50% de sobreposição
F_CONTROLE, AMP_CONTROLE = 8.0, 1.5       # controle: seno de 8 Hz, 1,5 × desvio de teta do eletrodo (com 0,5 a
#   coerência quase não muda: a teta inverte de fase entre camadas e um seno em fase cancela parte dela)


def _caminhos(r):
    pasta = cfg.DADOS / r.rato / f"{r.cond}_lfp"
    return pasta / f"{r.stem}.mat", pasta / "SPARQ_results" / r.stem / f"{r.stem}_clean.mat"


def _filtrar(x, limpo, banda):
    """Passa-banda (Butterworth 4ª ordem, ida e volta) em cada trecho limpo; NaN no resto."""
    sos = butter(4, banda, btype="band", fs=cfg.FS, output="sos")
    y = np.full(x.shape, np.nan)
    for a, b in cfg.rep.trechos_limpos(limpo):
        if b - a > 4 * SEG:
            y[:, a:b] = sosfiltfilt(sos, x[:, a:b], axis=1)
    return y


def _analitico(y):
    out = np.full(y.shape, np.nan, complex)
    ok = ~np.isnan(y).any(0)
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        out[:, a:b] = hilbert(y[:, a:b], axis=1)
    return out


def _atributos_sessao(r, n_cols, controle):
    with np.load(cfg.CACHE / f"{r.stem}.npz") as z:
        valido, pos = z["valido"], z["pos"]
    ini = cfg.rep.janelas(valido, n_cols)
    mat, clean = _caminhos(r)
    bruto = ler_mat(mat, "LFP").astype(np.float64)
    bruto = bruto.T if bruto.shape[0] > bruto.shape[1] else bruto
    limpo = ~ler_mascara(clean)
    eletr = np.zeros(cfg.N_ELETRODOS, bool)
    eletr[pos] = True                                  # eletrodos gravados, pelo mapa de canais
    x = np.zeros((cfg.N_ELETRODOS, bruto.shape[1]))
    x[pos] = bruto
    x[:, ~limpo] = 0.0

    if controle:   # oscilação teta comum: aumenta a coerência entre todas as áreas
        dp = np.nanstd(_filtrar(x, limpo, TETA)[:, limpo], axis=1)
        t = np.arange(x.shape[1]) / cfg.FS
        x = x + AMP_CONTROLE * dp[:, None] * np.sin(2 * np.pi * F_CONTROLE * t)[None, :]

    fase = np.angle(_analitico(_filtrar(x, limpo, TETA)))
    amp = {g: np.abs(_analitico(_filtrar(x, limpo, b))) for g, b in GAMAS.items()}
    ch = {a: [e for e in cfg.AREAS[a] if eletr[e]] for a in AREAS}

    freqs = np.fft.rfftfreq(SEG, 1 / cfg.FS)
    ft = (freqs >= TETA[0]) & (freqs <= TETA[1])
    win = np.hanning(SEG)
    bins = np.linspace(-np.pi, np.pi, N_BINS + 1)
    F = np.full((len(ini), len(NOMES)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, i in enumerate(ini):
            s0, s1 = i * cfg.HOP, i * cfg.HOP + n_cols * cfg.HOP
            w = x[:, s0:s1]
            segs = np.stack([w[:, a:a + SEG] for a in range(0, w.shape[1] - SEG + 1, PASSO)], 1)
            X = np.fft.rfft((segs - segs.mean(2, keepdims=True)) * win, axis=2)[:, :, ft]   # 16 × seg × f
            S = np.einsum("isf,jsf->ijf", X, X.conj()) / X.shape[1]
            P = np.real(np.diagonal(S, axis1=0, axis2=1)).T                               # 16 × f
            coh = (np.abs(S) ** 2 / (P[:, None, :] * P[None, :, :])).mean(2)
            for j, (a, b) in enumerate(PARES):
                v = [coh[p, q] for p in ch[a] for q in ch[b] if p != q]
                F[k, j] = np.mean(v) if v else np.nan
            ph = np.digitize(fase[:, s0:s1], bins[1:-1])                                  # 16 × amostras
            j = len(PARES)
            for a in AREAS:
                for g in GAMAS:
                    mis = []
                    for e in ch[a]:
                        m = np.bincount(ph[e], amp[g][e, s0:s1], N_BINS) / np.maximum(np.bincount(ph[e], None, N_BINS), 1)
                        p = m / m.sum()
                        mis.append((np.log(N_BINS) + np.sum(p * np.log(p + 1e-12))) / np.log(N_BINS))
                    F[k, j] = np.mean(mis) if mis else np.nan
                    j += 1
    return ini, F


def _calcular(r, n_cols):
    DIR.mkdir(parents=True, exist_ok=True)
    feitos = []
    for controle in (False, True):
        if controle and not (r.tipo == "T" and r.lembrou == 1):
            continue
        alvo = DIR / f"{r.stem}{'_controle' if controle else ''}.npz"
        if not alvo.exists():
            ini, F = _atributos_sessao(r, n_cols, controle)
            np.savez(alvo, ini=ini, F=F.astype(np.float32), n_cols=n_cols)
        feitos.append(alvo.name)
    return feitos


def construir(n_cols=cfg.N_COLS, n_jobs=-1):
    t = _tabela(cfg.CACHE)
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_calcular)(r, n_cols) for r in t.itertuples())
    print(f"{len(list(DIR.glob('*.npz')))} arquivos em {DIR}")


def _ler(stem, controle=False):
    alvo = DIR / f"{stem}{'_controle' if controle else ''}.npz"
    with np.load(alvo) as z:
        return z["ini"], z["F"].astype(np.float64)


def montar(sessoes, modo="dia", controle_positivo=False, referencia=None, n_cols=cfg.N_COLS):
    """A (janelas × 18) e meta, nas mesmas janelas de atributos.montar (para poder juntar as duas matrizes).
    Normalização no nível do atributo: z-score com média e desvio do dia (janelas das sessões A do mesmo
    rato × condição) ou do rato (janelas de todas as sessões T do rato)."""
    sessoes = sessoes.reset_index(drop=True)
    if modo == "dia":
        ref = (_tabela(cfg.CACHE).query("tipo == 'A'") if referencia is None else referencia)
        chave = lambda r: (r.rato, r.cond)  # noqa: E731
        fontes = ref.itertuples()
    else:
        chave = lambda r: r.rato  # noqa: E731
        fontes = sessoes.itertuples()
    grupos = {}
    for r in fontes:
        grupos.setdefault(chave(r), []).append(_ler(r.stem)[1])
    est = {k: (np.nanmean(np.vstack(v), 0), np.nanstd(np.vstack(v), 0) + 1e-9) for k, v in grupos.items()}

    linhas, meta = [], []
    for r in sessoes.itertuples():
        if chave(r) not in est:
            continue
        ini, F = _ler(r.stem, controle_positivo and r.lembrou == 1)
        if len(ini) == 0:
            continue
        m, d = est[chave(r)]
        linhas.append((F - m) / d)
        meta += [dict(sessao=r.stem, rato=r.rato, cond=r.cond, y=r.lembrou, d2=r.d2, t0=int(i)) for i in ini]
    return np.vstack(linhas).astype(np.float32), pd.DataFrame(meta)


if __name__ == "__main__":
    construir()
