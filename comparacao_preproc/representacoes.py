import json
from pathlib import Path

import numpy as np

FS = 1000
HOP = 250
FMIN, FMAX = 1.0, 110.0
NOTCH = (55.0, 65.0)


def carregar_sessao(npy):
    npy = Path(npy)
    meta = json.loads(npy.with_name(npy.name.replace("_downsample.npy", "_downsample.json")).read_text())
    x = np.load(npy).astype(np.float32)
    ativos = np.zeros(x.shape[0], bool)
    ativos[np.array(meta["canais_ativos"]) - 1] = True
    limpo = ~np.isnan(x[ativos]).any(0)
    x = np.nan_to_num(x)
    return x, ativos, limpo, meta


def trechos_limpos(limpo):
    d = np.diff(np.r_[0, limpo.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _sem_notch(freqs):
    return ((freqs >= FMIN) & (freqs <= FMAX)) & ~((freqs >= NOTCH[0]) & (freqs <= NOTCH[1]))


def stft(x, limpo, janela_s=1.0):
    n = int(janela_s * FS)
    n_frames = x.shape[1] // HOP
    centros = np.arange(n_frames) * HOP + HOP // 2
    ini = centros - n // 2
    valido = (ini >= 0) & (ini + n <= x.shape[1])
    cum = np.r_[0, np.cumsum(~limpo)]
    ok_ini = np.clip(ini, 0, x.shape[1] - n)
    valido &= (cum[ok_ini + n] - cum[ok_ini]) == 0
    freqs = np.fft.rfftfreq(n, 1 / FS)
    sel = _sem_notch(freqs)
    win = np.hanning(n).astype(np.float32)
    S = np.zeros((x.shape[0], sel.sum(), n_frames), np.float32)
    idx = np.where(valido)[0]
    for c in range(x.shape[0]):
        seg = np.lib.stride_tricks.sliding_window_view(x[c], n)[ok_ini[idx]]
        P = np.abs(np.fft.rfft((seg - seg.mean(1, keepdims=True)) * win, axis=1)) ** 2
        S[c][:, idx] = P[:, sel].T
    return S, freqs[sel], valido


def morlet(x, limpo, vozes_por_oitava=2, fmin=2.0, fmax=FMAX, n_ciclos=6.0):
    freqs = fmin * 2 ** (np.arange(int(np.log2(fmax / fmin) * vozes_por_oitava) + 1) / vozes_por_oitava)
    freqs = freqs[_sem_notch(freqs)]
    sigma_t = n_ciclos / (2 * np.pi * freqs)
    coi = np.ceil(np.sqrt(2) * sigma_t * FS).astype(int)
    n_frames = x.shape[1] // HOP
    m = n_frames * HOP
    ok = np.zeros(x.shape[1], bool)
    segs = []
    for a, b in trechos_limpos(limpo):
        if b - a <= 2 * coi.max():
            continue
        seg = x[:, a:b] - x[:, a:b].mean(1, keepdims=True)
        segs.append((a, b, np.fft.fftfreq(b - a, 1 / FS), np.fft.fft(seg, axis=1).astype(np.complex64)))
        ok[a + coi.max(): b - coi.max()] = True
    S = np.zeros((x.shape[0], len(freqs), n_frames), np.float32)
    buf = np.zeros((x.shape[0], x.shape[1]), np.float32)
    for k, (fk, sk) in enumerate(zip(freqs, sigma_t)):
        buf[:] = 0
        sf = 1 / (2 * np.pi * sk)
        for a, b, f, X in segs:
            W = (np.exp(-((f - fk) ** 2) / (2 * sf**2)) * (f > 0)).astype(np.float32)
            buf[:, a:b] = np.abs(np.fft.ifft(X * W, axis=1)) ** 2
        S[:, k] = buf[:, :m].reshape(x.shape[0], n_frames, HOP).mean(-1)
    valido = ok[:m].reshape(n_frames, HOP).all(1)
    S[:, :, ~valido] = 0
    return S, freqs, valido


def banco_log(S_stft, freqs_stft, n_bandas=64):
    bordas = np.geomspace(FMIN, FMAX, n_bandas + 2)
    centros = bordas[1:-1]
    W = np.zeros((n_bandas, len(freqs_stft)), np.float32)
    for i in range(n_bandas):
        lo, c, hi = bordas[i], bordas[i + 1], bordas[i + 2]
        sobe = (freqs_stft - lo) / (c - lo)
        desce = (hi - freqs_stft) / (hi - c)
        W[i] = np.clip(np.minimum(sobe, desce), 0, None)
    tem = W.sum(1) > 0
    W = W[tem] / W[tem].sum(1, keepdims=True)
    return np.einsum("bf,cft->cbt", W, S_stft), centros[tem]


def db(S):
    return 10 * np.log10(S + 1e-12)


def janelas(valido, n_cols=16):
    d = np.diff(np.r_[0, valido.astype(np.int8), 0])
    inicios = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        inicios.extend(range(a, b - n_cols + 1, n_cols))
    return np.array(inicios, int)
