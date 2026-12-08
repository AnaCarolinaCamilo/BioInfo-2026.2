"""Transformer pequeno treinado do zero no espectrograma do LFP (1 Hz a gama rápido).

Usado por transformer_espectrograma.ipynb. Nada de features feitas à mão: a rede recebe o
espectrograma de cada janela de 5 s nos 16 canais e aprende sozinha o que olhar para prever
lembrou / não lembrou.

Entrada de uma janela: [16 canais, quadros no tempo, frequências]
    - sinal limpo pelo SPARQ (ruído = NaN) e com notch de 60 Hz quando precisou (sparq_mat)
    - janelas de 5 s com no máximo 20% de ruído (vit_lfp.janelas)
    - STFT de 1 s sem sobreposição -> 5 quadros; 1 Hz de resolução, de FMIN a FMAX
    - log10 da potência, z-score dentro de cada rato (por canal e frequência), usando só o sinal
    - canal desligado = NaN, e o modelo o ignora (máscara de atenção)

Modelo: cada (canal, quadro) vira um token = projeção linear do seu espectro + embedding do canal +
embedding do tempo. Um token [CLS] junta tudo via atenção (2 camadas, 4 cabeças, d=32) e dá a
probabilidade de "lembrou". A sessão é a média das janelas dela.
"""
import numpy as np
import pandas as pd

from utils import vit_lfp as vl

FS = 1000
JANELA_S = 5
NPERSEG = 1000          # 1 s -> resolução de 1 Hz
PASSO = 1000            # quadros de 1 s sem sobreposição -> 5 quadros por janela (mais rápido em CPU)
FMIN, FMAX = 1, 140     # até gama rápido
MAX_JANELAS = None      # None = todas as janelas limpas; número = janelas espalhadas pela sessão
N_CANAIS = 16

BANDAS = {'delta': (1, 4), 'teta': (4, 12), 'beta': (12, 30), 'gama lenta': (30, 55),
          'notch 60 Hz': (55, 65), 'gama rápida': (65, 140)}


# ----------------------------------------------------------------------------- dados

def _salvar(cache, d):
    """np.savez num arquivo temporário e troca no fim (duas execuções em paralelo não corrompem o cache)."""
    import os
    tmp = f'{cache}.{os.getpid()}.tmp.npz'
    np.savez(tmp, **d)
    os.replace(tmp, cache)


def espectrograma(w, fs=FS, fmin=FMIN, fmax=FMAX):
    """Janela [canais, amostras] -> (log10 potência [canais, quadros, freqs], freqs)."""
    from scipy.signal import spectrogram
    f, _, s = spectrogram(w, fs=fs, nperseg=NPERSEG, noverlap=NPERSEG - PASSO, axis=-1)
    sel = (f >= fmin) & (f <= fmax)
    return np.log10(s[:, sel, :] + 1e-12).transpose(0, 2, 1).astype(np.float32), f[sel]


def montar_dataset(dados, cache=None, fmax=FMAX, progresso=True):
    """Espectrograma de todas as janelas limpas de todas as sessões rotuladas.

    Devolve dict: X [janelas, 16, quadros, freqs] (desligado = NaN), ligado [janelas, 16] bool,
    y, rato, stem, condicao, trial (por janela) e freqs. Com cache (.npz), reaproveita.
    """
    from pathlib import Path
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        if (set(d['stem']) >= set(dados['stem']) and float(d['freqs'][-1]) >= fmax - 1
                and d['X'].shape[2] == (JANELA_S * FS - NPERSEG) // PASSO + 1
                and int(d.get('max_janelas', 0)) == (MAX_JANELAS or 0)):
            sel = np.isin(d['stem'], dados['stem'].values)
            return {k: (v[sel] if k not in ('freqs', 'max_janelas') else v) for k, v in d.items()}
    it = dados.iterrows()
    if progresso:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(dados), desc='espectrogramas')
    X, lig, meta, freqs = [], [], [], None
    for _, s in it:
        ligados = list(s['ligados'])
        x = vl.carregar_sinal(s['sinal'], ligados)
        ws, _ = vl.janelas(x, JANELA_S, MAX_JANELAS, ligados=ligados)
        for w in ws:
            e, freqs = espectrograma(w, fmax=fmax)
            X.append(vl.para_16(e, ligados).astype(np.float16))
            lig.append(np.isin(np.arange(1, N_CANAIS + 1), ligados))
            meta.append((int(s['lembrou']), s['rato'], s['stem'], s['condicao'], s['trial']))
    m = np.array(meta, dtype=object)
    d = {'X': np.stack(X), 'ligado': np.stack(lig), 'y': m[:, 0].astype(int), 'rato': m[:, 1].astype(str),
         'stem': m[:, 2].astype(str), 'condicao': m[:, 3].astype(str), 'trial': m[:, 4].astype(str),
         'freqs': freqs, 'max_janelas': np.array(MAX_JANELAS or 0)}
    if cache:
        _salvar(cache, d)
    return d


def normalizar_por_rato(X, rato):
    """z-score de cada (canal, frequência) dentro de cada rato, sobre janelas e quadros.

    Usa só o sinal (nunca o rótulo), então pode ser feito também no rato de teste.
    """
    Z = np.empty(X.shape, np.float32)
    for r in np.unique(rato):
        i = rato == r
        xr = X[i].astype(np.float32)
        mu = np.nanmean(xr, axis=(0, 2), keepdims=True)
        sd = np.nanstd(xr, axis=(0, 2), keepdims=True) + 1e-6
        Z[i] = (xr - mu) / sd
    return Z


# ----------------------------------------------------------------------------- modelo

def criar_modelo(n_freqs, n_quadros, d=32, cabecas=4, camadas=2, dropout=0.2):
    import torch
    from torch import nn

    class TransformerEspec(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(n_freqs, d)
            self.emb_canal = nn.Parameter(torch.randn(N_CANAIS, d) * 0.02)
            self.emb_tempo = nn.Parameter(torch.randn(n_quadros, d) * 0.02)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            camada = nn.TransformerEncoderLayer(d, cabecas, 2 * d, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(camada, camadas, enable_nested_tensor=False)
            self.saida = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, 1))

        def forward(self, x, ligado):
            # x [B, 16, T, F] (canal desligado já zerado), ligado [B, 16] bool
            B, C, T, _ = x.shape
            tok = self.proj(x) + self.emb_canal[None, :, None] + self.emb_tempo[None, None]
            tok = torch.cat([self.cls.expand(B, -1, -1), tok.reshape(B, C * T, -1)], 1)
            ignorar = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device),
                                 (~ligado)[:, :, None].expand(B, C, T).reshape(B, C * T)], 1)
            h = self.enc(tok, src_key_padding_mask=ignorar)
            return self.saida(h[:, 0]).squeeze(-1)

    return TransformerEspec()


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


def _prever(modelo, X, L, lote=256):
    import torch
    modelo.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            out.append(torch.sigmoid(modelo(X[i:i + lote], L[i:i + lote])))
    return torch.cat(out).numpy()


def _auc_sessao(y, p, stem):
    s = pd.DataFrame({'y': y, 'p': p, 's': stem}).groupby('s').agg(y=('y', 'first'), p=('p', 'mean'))
    return vl.auc(s.y, s.p)


def treinar_dobra(Xtr, Ltr, ytr, Xte=None, Lte=None, yte=None, ste=None, epocas=25, lote=64, lr=1e-3,
                  wd=1e-2, tirar_canal=0.2, semente=0, cfg_modelo=None, ao_fim_da_epoca=None):
    """Treina um modelo do zero. Devolve (modelo, histórico por época).

    O histórico traz a perda de treino e, se houver dados de teste, a AUC por sessão no rato de
    teste a cada época. Ela serve só para acompanhar: o nº de épocas é fixo e não é escolhido por ela.
    tirar_canal: fração de canais ligados escondidos ao acaso em cada janela de treino (regularização).
    """
    import torch
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    Xtr, Ltr = torch.from_numpy(np.nan_to_num(Xtr)), torch.from_numpy(Ltr)
    ytr_t = torch.from_numpy(ytr.astype(np.float32))
    if Xte is not None:
        Xte, Lte = torch.from_numpy(np.nan_to_num(Xte)), torch.from_numpy(Lte)
    modelo = criar_modelo(Xtr.shape[-1], Xtr.shape[2], **(cfg_modelo or {}))
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epocas * int(np.ceil(len(Xtr) / lote)))
    pos = float(ytr.mean())
    perda_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    hist = []
    for ep in range(epocas):
        modelo.train()
        ordem = torch.from_numpy(rng.permutation(len(Xtr)))
        soma = 0.0
        for i in range(0, len(Xtr), lote):
            b = ordem[i:i + lote]
            lig = Ltr[b].clone()
            if tirar_canal:
                esconder = torch.from_numpy(rng.random(lig.shape) < tirar_canal) & lig
                manter = lig & ~esconder
                lig = torch.where(manter.any(1, keepdim=True), manter, lig)   # nunca esconde todos
            perda = perda_fn(modelo(Xtr[b], lig), ytr_t[b])
            opt.zero_grad()
            perda.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            sched.step()
            soma += perda.item() * len(b)
        h = {'epoca': ep + 1, 'perda_treino': soma / len(Xtr)}
        if Xte is not None:
            h['auc_teste'] = _auc_sessao(yte, _prever(modelo, Xte, Lte), ste)
        hist.append(h)
        if ao_fim_da_epoca:
            ao_fim_da_epoca(h)
    return modelo, pd.DataFrame(hist)


def importancia_frequencias(modelo, X, L, lote=128):
    """|gradiente x entrada| médio por frequência (o quanto cada frequência mexe na saída)."""
    import torch
    modelo.eval()
    Xt, Lt = torch.from_numpy(np.nan_to_num(X)), torch.from_numpy(L)
    acum = np.zeros(X.shape[-1])
    for i in range(0, len(Xt), lote):
        xb = Xt[i:i + lote].clone().requires_grad_(True)
        modelo(xb, Lt[i:i + lote]).sum().backward()
        g = (xb.grad * xb).abs() * Lt[i:i + lote][:, :, None, None]
        acum += g.sum((0, 1, 2)).detach().numpy()
    return acum / acum.sum()


def validar_deixando_rato(D, Z, epocas=25, semente=0, cfg_treino=None, rotulos=None, progresso=None,
                          importancia=False):
    """Deixa um rato de fora: treina nos outros, prevê as janelas do rato de fora.

    rotulos: y alternativo por janela (para o teste de permutação). progresso(rato, h) é chamado a
    cada época. Devolve (sessões com y e p, histórico, importância por frequência ou None).
    """
    y = D['y'] if rotulos is None else rotulos
    prev, hist, imp = [], [], []
    for r in sorted(np.unique(D['rato']), key=lambda r: int(r[1:])):
        te = D['rato'] == r
        tr = ~te
        cb = (lambda h, r=r: progresso(r, h)) if progresso else None
        modelo, h = treinar_dobra(Z[tr], D['ligado'][tr], y[tr], Z[te], D['ligado'][te], y[te], D['stem'][te],
                                  epocas=epocas, semente=semente, ao_fim_da_epoca=cb, **(cfg_treino or {}))
        import torch
        p = _prever(modelo, torch.from_numpy(np.nan_to_num(Z[te])), torch.from_numpy(D['ligado'][te]))
        prev.append(pd.DataFrame({'rato': r, 'stem': D['stem'][te], 'condicao': D['condicao'][te],
                                  'trial': D['trial'][te], 'y': y[te], 'p': p}))
        hist.append(h.assign(rato=r))
        if importancia:
            imp.append(importancia_frequencias(modelo, Z[te], D['ligado'][te]))
    jan = pd.concat(prev, ignore_index=True)
    sess = jan.groupby(['rato', 'stem', 'condicao', 'trial'], as_index=False).agg(
        y=('y', 'first'), p=('p', 'mean'), n_janelas=('p', 'size'))
    return sess, pd.concat(hist, ignore_index=True), (np.mean(imp, 0) if importancia else None)


def metricas(sess):
    return {'auc_sessao': vl.auc(sess.y, sess.p),
            'acc_bal_sessao': vl.acuracia_balanceada(sess.y, (sess.p > 0.5).astype(int)),
            'acc_sessao': float(((sess.p > 0.5) == sess.y).mean()),
            'maioria_sessao': float(max(sess.y.mean(), 1 - sess.y.mean()))}


def rotulos_embaralhados(D, rng):
    """Embaralha o rótulo das sessões dentro de cada rato; todas as janelas da sessão seguem juntas."""
    s = pd.DataFrame({'s': D['stem'], 'r': D['rato'], 'y': D['y']}).drop_duplicates('s')
    s['yp'] = s.groupby('r')['y'].transform(lambda v: rng.permutation(v.values))
    return pd.Series(D['stem']).map(dict(zip(s['s'], s['yp']))).values.astype(int)
