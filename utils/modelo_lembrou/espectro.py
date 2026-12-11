"""Leitura do .mat + máscara do SPARQ, espectrograma (STFT) e janelas do modelo.

Mesmo código da comparação de pré-processamento do grupo (STFT Hann de 1 s, uma coluna a cada 250 ms,
1–110 Hz sem 55–65 Hz). Uma coluna só é válida se o seu segundo de sinal não encosta em ruído do SPARQ.
"""
import h5py
import numpy as np
import scipy.io as sio

FS = 1000
HOP = 250
FMIN, FMAX = 1.0, 110.0
NOTCH = (55.0, 65.0)


def ler_mat(caminho, chave):
    """Lê uma variável de um .mat antigo (scipy) ou v7.3 (h5py)."""
    try:
        return np.asarray(sio.loadmat(caminho, variable_names=[chave])[chave])
    except NotImplementedError:
        with h5py.File(caminho, "r") as f:
            return np.array(f[chave]).T  # h5py lê os arrays do MATLAB transpostos


def ler_mascara(caminho):
    """noiseMask do SPARQ como bool [amostras] (True = ruído)."""
    try:
        with h5py.File(caminho, "r") as f:
            return np.array(f["SPARQ_result/noiseMask"]).ravel().astype(bool)
    except OSError:  # não é v7.3
        m = sio.loadmat(caminho, squeeze_me=True, struct_as_record=False)
        return np.asarray(m["SPARQ_result"].noiseMask).ravel().astype(bool)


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


def db(S):
    return 10 * np.log10(S + 1e-12)


def janelas(valido, n_cols=16):
    d = np.diff(np.r_[0, valido.astype(np.int8), 0])
    inicios = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        inicios.extend(range(a, b - n_cols + 1, n_cols))
    return np.array(inicios, int)
