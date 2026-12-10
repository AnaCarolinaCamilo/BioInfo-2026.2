"""LSTM lendo o sinal bruto do LFP, amostra a amostra. Usado por lstm_sinal_bruto.ipynb.

Entrada de uma janela de 5 s: as mesmas janelas de sinal_bruto (SPARQ, notch, z-score por rato),
reamostradas para 300 Hz -> 1500 passos x 16 canais. 300 Hz é o mínimo para ainda enxergar
gama rápida (até 140 Hz; Nyquist = 150 Hz). Canal desligado entra como zero.

Modelo: LSTM de uma camada (16 canais -> 32 unidades). A cada passo ela atualiza sua "memória"
com a amostra nova. No fim, a média da memória ao longo da janela e o último estado vão para
um classificador linear. Não há convolução nem espectrograma.
"""
import numpy as np
import pandas as pd

from utils import sinal_bruto as sb

FS = 300


def para_300hz(Xz):
    """[janelas, 16, 2500] a 500 Hz -> [janelas, 1500, 16] a 300 Hz (tempo primeiro, como a LSTM lê)."""
    from scipy.signal import resample_poly
    X = resample_poly(np.nan_to_num(Xz), 3, 5, axis=-1).astype(np.float32)
    return np.ascontiguousarray(X.transpose(0, 2, 1))


def criar_modelo(n_canais=16, oculto=32, dropout=0.3):
    import torch
    from torch import nn

    class LSTMLFP(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_canais, oculto, batch_first=True)
            self.saida = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * oculto, 1))

        def forward(self, x):                               # x [lote, tempo, canais]
            h, (hn, _) = self.lstm(x)
            return self.saida(torch.cat([h.mean(1), hn[-1]], 1)).squeeze(-1)

    return LSTMLFP()


def n_parametros(m):
    return sum(p.numel() for p in m.parameters())


def _prever(m, X, lote=128):
    import torch
    m.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(m(torch.from_numpy(X[i:i + lote]))).numpy()
                               for i in range(0, len(X), lote)])


def treinar_dobra(Xtr, ytr, Xte, yte, ste, epocas=15, lote=32, lr=3e-3, wd=1e-2, p_canal=0.2, semente=0,
                  ao_fim_da_epoca=None, ao_fim_do_lote=None):
    """Treina uma LSTM nova. Épocas fixas; a AUC no rato de fora só é mostrada, não escolhe nada.

    Aumento de dados: a cada lote, cada canal é zerado com probabilidade p_canal (como canal desligado).
    """
    import torch
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    m = criar_modelo()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    passos = epocas * int(np.ceil(len(Xtr) / lote))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=passos)
    pos = float(ytr.mean())
    perda_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    yt = torch.from_numpy(ytr.astype(np.float32))
    hist = []
    for ep in range(epocas):
        m.train()
        ordem = rng.permutation(len(Xtr))
        soma = 0.0
        for i in range(0, len(Xtr), lote):
            b = ordem[i:i + lote]
            xb = torch.from_numpy(Xtr[b])
            if p_canal:
                xb = xb * torch.from_numpy((rng.random((len(b), 1, xb.shape[2])) > p_canal).astype(np.float32))
            perda = perda_fn(m(xb), yt[b])
            opt.zero_grad()
            perda.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            soma += perda.item() * len(b)
            if ao_fim_do_lote:
                ao_fim_do_lote()
        p = _prever(m, Xte)
        s = pd.DataFrame({'y': yte, 'p': p, 's': ste}).groupby('s').agg(y=('y', 'first'), p=('p', 'mean'))
        h = {'epoca': ep + 1, 'perda_treino': soma / len(Xtr), 'auc_teste': sb.vl.auc(s.y, s.p)}
        hist.append(h)
        if ao_fim_da_epoca:
            ao_fim_da_epoca(h)
    return m, pd.DataFrame(hist)


def validar_deixando_rato(D, X, epocas=15, semente=0, progresso=None, ao_fim_do_lote=None, **kw):
    """Deixa um rato de fora; uma LSTM nova por rato. Devolve (sessões com y e p, histórico)."""
    prev, hist = [], []
    for r in sorted(np.unique(D['rato']), key=lambda r: int(r[1:])):
        te = D['rato'] == r
        cb = (lambda h, r=r: progresso(r, h)) if progresso else None
        m, h = treinar_dobra(X[~te], D['y'][~te], X[te], D['y'][te], D['stem'][te], epocas=epocas,
                             semente=semente, ao_fim_da_epoca=cb, ao_fim_do_lote=ao_fim_do_lote, **kw)
        prev.append(sb._tabela(D, te, _prever(m, X[te])))
        hist.append(h.assign(rato=r))
    sess, _ = sb._sessoes(prev)
    return sess, pd.concat(hist, ignore_index=True)
