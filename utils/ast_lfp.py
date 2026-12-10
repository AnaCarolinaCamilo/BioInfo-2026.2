"""AST (Audio Spectrogram Transformer, um ViT de áudio) aplicado ao espectrograma do LFP.

Usado por ast_espectrograma.ipynb. O AST (Gong et al., Interspeech 2021) é um Vision Transformer
pré-treinado em espectrogramas de som (AudioSet, 2 milhões de clipes). Ele lê o espectrograma como
uma imagem: corta em pedaços (patches) de 16 x 16 e usa atenção entre eles.

Entrada de uma janela de 5 s:
    - sinal limpo pelo SPARQ, notch 60 Hz quando precisou (sparq_mat), janelas com <= 20% de ruído
    - STFT de 1 s com passo de 50 ms -> 81 quadros no tempo
    - 1 a 140 Hz (até gama rápida), reamostrado para as 128 faixas que o AST espera
    - log da potência, z-score dentro de cada rato (por canal e faixa), média dos canais ligados
      (o AST é "mono": recebe um espectrograma por vez)
    -> imagem [81 tempo x 128 frequência]

Duas formas de usar, comparadas no notebook:
    congelado   AST inteiro congelado; o vetor final vai para a sonda linear (como o BrainBERT)
    ajustado    as 11 primeiras camadas congeladas; a ÚLTIMA camada de atenção e a cabeça de
                classificação são treinadas com os seus dados (fine-tune parcial, viável em CPU)

Para caber em CPU, a saída da camada 11 de cada janela é calculada uma vez e guardada em disco;
o treino só passa pela última camada.
"""
import copy

import numpy as np
import pandas as pd

from utils import vit_lfp as vl

REPO = 'MIT/ast-finetuned-audioset-10-10-0.4593'
FS = 1000
JANELA_S = 5
NPERSEG = 1000          # 1 s -> 1 Hz de resolução
PASSO = 50              # 50 ms entre quadros -> 81 quadros em 5 s
FMIN, FMAX = 1, 140
N_FAIXAS = 128          # o AST espera 128 faixas de frequência
N_CANAIS = 16

BANDAS = {'delta': (1, 4), 'teta': (4, 12), 'beta': (12, 30), 'gama lenta': (30, 55),
          'notch 60 Hz': (55, 65), 'gama rápida': (65, 140)}


# ----------------------------------------------------------------------------- espectrograma

def faixas_hz(fmin=FMIN, fmax=FMAX, n=N_FAIXAS):
    return np.linspace(fmin, fmax, n)


def espectrograma(w, fs=FS):
    """Janela [canais, amostras] -> log10 potência [canais, quadros, 128 faixas de FMIN a FMAX Hz]."""
    from scipy.signal import spectrogram
    f, _, s = spectrogram(w, fs=fs, nperseg=NPERSEG, noverlap=NPERSEG - PASSO, axis=-1)
    alvo = faixas_hz()
    ls = np.log10(s + 1e-12)                                     # [canais, freqs, quadros]
    W = np.stack([np.interp(alvo, f, e) for e in np.eye(len(f))], 1)   # interpolação linear como matriz
    return np.einsum('af,cft->cta', W, ls).astype(np.float32)   # [canais, quadros, 128]


def _salvar(cache, d):
    """np.savez num arquivo temporário e troca no fim (duas execuções em paralelo não corrompem o cache)."""
    import os
    tmp = f'{cache}.{os.getpid()}.tmp.npz'
    np.savez(tmp, **d)
    os.replace(tmp, cache)


def montar_dataset(dados, max_janelas=12, cache=None, progresso=True):
    """Espectrograma (16 canais) de até max_janelas janelas limpas por sessão, espalhadas na sessão.

    Devolve dict: X [janelas, 16, quadros, 128] float16 (desligado = NaN), ligado, y, rato, stem,
    condicao, trial e freqs.
    """
    from pathlib import Path
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        if set(d['stem']) >= set(dados['stem']) and int(d['max_janelas']) == (max_janelas or 0):
            sel = np.isin(d['stem'], dados['stem'].values)
            return {k: (v[sel] if np.ndim(v) and len(v) == len(sel) else v) for k, v in d.items()}
    it = dados.iterrows()
    if progresso:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(dados), desc='espectrogramas')
    X, lig, meta = [], [], []
    for _, s in it:
        ligados = list(s['ligados'])
        x = vl.carregar_sinal(s['sinal'], ligados)
        ws, _ = vl.janelas(x, JANELA_S, max_janelas, ligados=ligados)
        for w in ws:
            X.append(vl.para_16(espectrograma(w), ligados).astype(np.float16))
            lig.append(np.isin(np.arange(1, N_CANAIS + 1), ligados))
            meta.append((int(s['lembrou']), s['rato'], s['stem'], s['condicao'], s['trial']))
    m = np.array(meta, dtype=object)
    d = {'X': np.stack(X), 'ligado': np.stack(lig), 'y': m[:, 0].astype(int), 'rato': m[:, 1].astype(str),
         'stem': m[:, 2].astype(str), 'condicao': m[:, 3].astype(str), 'trial': m[:, 4].astype(str),
         'freqs': faixas_hz(), 'max_janelas': np.array(max_janelas or 0)}
    if cache:
        _salvar(cache, d)
    return d


def imagem_por_janela(X, rato):
    """z-score por rato (canal x faixa, sobre janelas e tempo), média dos canais ligados, x 0,5.

    O 0,5 deixa a escala parecida com a que o AST viu no pré-treino (média 0, desvio 0,5).
    Devolve [janelas, quadros, 128] float32.
    """
    out = np.empty((X.shape[0], X.shape[2], X.shape[3]), np.float32)
    for r in np.unique(rato):
        i = np.flatnonzero(rato == r)
        xr = X[i].astype(np.float32)
        mu = np.nanmean(xr, axis=(0, 2), keepdims=True)
        sd = np.nanstd(xr, axis=(0, 2), keepdims=True) + 1e-6
        out[i] = np.nanmean((xr - mu) / sd, axis=1) * 0.5
    return out


# ----------------------------------------------------------------------------- modelo

def carregar_ast(n_quadros):
    """AST pré-treinado (AudioSet) com o embedding de posição recortado para n_quadros no tempo.

    O AST foi treinado com 1024 quadros; para entradas mais curtas, o artigo original recorta a
    grade de posições (12 faixas x 101 tempos) nas primeiras colunas de tempo. Fazemos o mesmo.
    """
    import os
    import warnings
    import torch
    from transformers import ASTModel
    from transformers.utils import logging as hf_logging
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    warnings.filterwarnings('ignore', message='.*unauthenticated requests.*')
    hf_logging.set_verbosity_error()
    m = ASTModel.from_pretrained(REPO)
    cfg = m.config
    nf, nt = m.embeddings.get_shape(cfg)
    nt_novo = (n_quadros - cfg.patch_size) // cfg.time_stride + 1
    pos = m.embeddings.position_embeddings.data
    grade = pos[:, 2:].reshape(1, nf, nt, cfg.hidden_size)[:, :, :nt_novo].reshape(1, nf * nt_novo, -1)
    m.embeddings.position_embeddings = torch.nn.Parameter(torch.cat([pos[:, :2], grade], 1))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def tokens_camada(modelo, imgs, camada=11, lote=16, progresso=True):
    """Saída da camada `camada` (antes das últimas) para cada janela: [janelas, tokens, 768] float16."""
    import torch
    it = range(0, len(imgs), lote)
    if progresso:
        from tqdm.auto import tqdm
        it = tqdm(it, desc=f'AST camadas 1-{camada}')
    out = []
    with torch.no_grad():
        for i in it:
            h = modelo(torch.from_numpy(imgs[i:i + lote]), output_hidden_states=True).hidden_states[camada]
            out.append(h.half().numpy())
    return np.concatenate(out)


class Cabeca:
    """Últimas camadas do AST (cópias treináveis) + LayerNorm + classificador binário."""

    @staticmethod
    def criar(modelo, camada=11, dropout=0.2):
        import torch
        from torch import nn

        class _Cabeca(nn.Module):
            def __init__(self):
                super().__init__()
                self.camadas = nn.ModuleList(copy.deepcopy(l) for l in modelo.encoder.layer[camada:])
                self.norm = copy.deepcopy(modelo.layernorm)
                self.saida = nn.Sequential(nn.Dropout(dropout), nn.Linear(modelo.config.hidden_size, 1))
                for p in self.parameters():
                    p.requires_grad_(True)

            def vetor(self, h):
                for l in self.camadas:
                    h = l(h)
                    h = h[0] if isinstance(h, tuple) else h
                h = self.norm(h)
                return (h[:, 0] + h[:, 1]) / 2          # como o AST: média dos tokens [CLS] e [DIST]

            def forward(self, h):
                return self.saida(self.vetor(h)).squeeze(-1)

        return _Cabeca()


def vetores_congelados(modelo, H, camada=11, lote=64):
    """Vetor final do AST congelado (passa as últimas camadas sem treinar): [janelas, 768]."""
    import torch
    cab = Cabeca.criar(modelo, camada)
    cab.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(H), lote):
            out.append(cab.vetor(torch.from_numpy(H[i:i + lote].astype(np.float32))).numpy())
    return np.concatenate(out)


def _auc_sessao(y, p, stem):
    s = pd.DataFrame({'y': y, 'p': p, 's': stem}).groupby('s').agg(y=('y', 'first'), p=('p', 'mean'))
    return vl.auc(s.y, s.p)


def _prever(cab, H, lote=64):
    import torch
    cab.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(H), lote):
            out.append(torch.sigmoid(cab(torch.from_numpy(H[i:i + lote].astype(np.float32)))))
    return torch.cat(out).numpy()


def treinar_dobra(modelo, Htr, ytr, Hte, yte, ste, camada=11, epocas=6, lote=32, lr=1e-4, lr_cabeca=1e-3,
                  wd=1e-2, semente=0, ao_fim_da_epoca=None, ao_fim_do_lote=None):
    """Treina as últimas camadas + classificador. Número de épocas fixo (a AUC no teste só é mostrada)."""
    import torch
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    cab = Cabeca.criar(modelo, camada)
    grupos = [{'params': cab.camadas.parameters(), 'lr': lr},
              {'params': list(cab.norm.parameters()) + list(cab.saida.parameters()), 'lr': lr_cabeca}]
    opt = torch.optim.AdamW(grupos, weight_decay=wd)
    passos = epocas * int(np.ceil(len(Htr) / lote))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr_cabeca], total_steps=passos)
    pos = float(ytr.mean())
    perda_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    yt = torch.from_numpy(ytr.astype(np.float32))
    hist = []
    for ep in range(epocas):
        cab.train()
        ordem = rng.permutation(len(Htr))
        soma = 0.0
        for i in range(0, len(Htr), lote):
            b = ordem[i:i + lote]
            perda = perda_fn(cab(torch.from_numpy(Htr[b].astype(np.float32))), yt[b])
            opt.zero_grad()
            perda.backward()
            torch.nn.utils.clip_grad_norm_(cab.parameters(), 1.0)
            opt.step()
            sched.step()
            soma += perda.item() * len(b)
            if ao_fim_do_lote:
                ao_fim_do_lote()
        h = {'epoca': ep + 1, 'perda_treino': soma / len(Htr), 'auc_teste': _auc_sessao(yte, _prever(cab, Hte), ste)}
        hist.append(h)
        if ao_fim_da_epoca:
            ao_fim_da_epoca(h)
    return cab, pd.DataFrame(hist)


def validar_deixando_rato(modelo, D, H, camada=11, epocas=6, semente=0, progresso=None, ao_fim_do_lote=None,
                          **kw):
    """Deixa um rato de fora com fine-tune das últimas camadas. Devolve (sessões com y e p, histórico)."""
    prev, hist = [], []
    for r in sorted(np.unique(D['rato']), key=lambda r: int(r[1:])):
        te = D['rato'] == r
        cb = (lambda h, r=r: progresso(r, h)) if progresso else None
        cab, h = treinar_dobra(modelo, H[~te], D['y'][~te], H[te], D['y'][te], D['stem'][te], camada=camada,
                               epocas=epocas, semente=semente, ao_fim_da_epoca=cb, ao_fim_do_lote=ao_fim_do_lote, **kw)
        prev.append(pd.DataFrame({'rato': r, 'stem': D['stem'][te], 'condicao': D['condicao'][te],
                                  'trial': D['trial'][te], 'y': D['y'][te], 'p': _prever(cab, H[te])}))
        hist.append(h.assign(rato=r))
    jan = pd.concat(prev, ignore_index=True)
    sess = jan.groupby(['rato', 'stem', 'condicao', 'trial'], as_index=False).agg(
        y=('y', 'first'), p=('p', 'mean'), n_janelas=('p', 'size'))
    return sess, pd.concat(hist, ignore_index=True)


def metricas(sess):
    return {'auc_sessao': vl.auc(sess.y, sess.p),
            'acc_bal_sessao': vl.acuracia_balanceada(sess.y, (sess.p > 0.5).astype(int)),
            'acc_sessao': float(((sess.p > 0.5) == sess.y).mean()),
            'maioria_sessao': float(max(sess.y.mean(), 1 - sess.y.mean()))}
