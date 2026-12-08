"""Modelos que leem o sinal bruto do LFP (sem espectrograma, sem imagem).

Usado por minirocket_riemann.ipynb e lstm_sinal_bruto.ipynb.

Janelas (iguais às dos outros notebooks):
    - sinal limpo pelo SPARQ, notch 60 Hz quando precisou (sparq_mat), 16 canais na posição fixa
    - janelas de 5 s com <= 20% de ruído, até 12 por sessão, espalhadas pela sessão
    - reamostradas de 1000 para 500 Hz (filtro anti-aliasing; ainda cobre até gama rápida, 140 Hz)
    - média de cada canal na janela tirada (remove o deslocamento DC)
    - z-score por rato e canal (tira ganho/impedância de cada animal); canal desligado = NaN

Dois modelos aqui:
    MiniRocket   ~10 mil filtros aleatórios FIXOS (nada é treinado neles) passam pelo sinal; cada um
                 vira um número (fração do tempo em que a saída do filtro passa de um limiar).
                 Só um classificador linear (ridge) é treinado em cima. Dempster et al., KDD 2021.
    Riemanniano  matriz de covariância 16 x 16 entre os canais de cada janela; cada rato é
                 "recentrado" (sua covariância média vira a identidade) e as matrizes vão para o
                 espaço tangente, onde uma regressão logística separa as classes. Barachant et al.
"""
import numpy as np
import pandas as pd

from utils import vit_lfp as vl

FS_ORIGEM = 1000
FS = 500
JANELA_S = 5
N_CANAIS = 16
BANDAS = {'teta': (4, 12), 'beta': (12, 30), 'gama lenta': (30, 55), 'gama rápida': (65, 140)}


# ----------------------------------------------------------------------------- janelas

def _salvar(cache, d):
    """np.savez num arquivo temporário e troca no fim (duas execuções em paralelo não corrompem o cache)."""
    import os
    tmp = f'{cache}.{os.getpid()}.tmp.npz'
    np.savez(tmp, **d)
    os.replace(tmp, cache)


def montar_dataset(dados, max_janelas=12, cache=None, progresso=True):
    """Janelas brutas [janelas, 16, 2500] float32 a 500 Hz (canal desligado = NaN) + metadados."""
    from pathlib import Path
    from scipy.signal import resample_poly
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        if set(d['stem']) >= set(dados['stem']) and int(d['max_janelas']) == (max_janelas or 0):
            sel = np.isin(d['stem'], dados['stem'].values)
            return {k: (v[sel] if np.ndim(v) and len(v) == len(sel) else v) for k, v in d.items()}
    it = dados.iterrows()
    if progresso:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(dados), desc='janelas brutas')
    X, meta = [], []
    for _, s in it:
        ligados = list(s['ligados'])
        x = vl.carregar_sinal(s['sinal'], ligados)
        ws, ini = vl.janelas(x, JANELA_S, max_janelas, ligados=ligados)
        for w, t0 in zip(ws, ini):
            w = resample_poly(w, FS, FS_ORIGEM, axis=-1).astype(np.float32)
            w -= w.mean(-1, keepdims=True)
            X.append(vl.para_16(w, ligados))
            meta.append((int(s['lembrou']), s['rato'], s['stem'], s['condicao'], s['trial'], t0))
    m = np.array(meta, dtype=object)
    d = {'X': np.stack(X).astype(np.float32), 'y': m[:, 0].astype(int), 'rato': m[:, 1].astype(str),
         'stem': m[:, 2].astype(str), 'condicao': m[:, 3].astype(str), 'trial': m[:, 4].astype(str),
         't_ini': m[:, 5].astype(float), 'max_janelas': np.array(max_janelas or 0)}
    if cache:
        _salvar(cache, d)
    return d


def zscore_por_rato(X, rato):
    """z-score de cada canal dentro de cada rato (sobre todas as janelas e amostras). NaN continua NaN."""
    out = np.empty_like(X)
    for r in np.unique(rato):
        i = rato == r
        mu = np.nanmean(X[i], axis=(0, 2), keepdims=True)
        sd = np.nanstd(X[i], axis=(0, 2), keepdims=True)
        sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
        out[i] = (X[i] - np.nan_to_num(mu)) / sd
    return out


# ----------------------------------------------------------------------------- MiniRocket (multicanal)

def _combinacoes():
    from itertools import combinations
    return np.array(list(combinations(range(9), 3)))      # 84 núcleos: posições com peso +2


class MiniRocket:
    """MiniRocket multicanal (Dempster, Schmidt & Webb, 2021), em torch.

    84 núcleos de 9 pontos (pesos -1 e +2, soma zero) x várias dilatações (enxergam desde ~2 ms até
    ~1 s do sinal). Cada combinação núcleo x dilatação soma a saída de um subconjunto aleatório de
    canais e gera alguns atributos PPV (fração de pontos acima de um limiar). Os limiares saem de
    quantis da saída em janelas aleatórias do TREINO; nenhum rótulo é usado.
    """

    def __init__(self, n_atributos=10_000, max_dilatacoes=32, semente=0, lote=8):
        self.n_atributos, self.max_dil, self.semente, self.lote = n_atributos, max_dilatacoes, semente, lote

    def _pesos(self):
        import torch
        w = -np.ones((84, 9), np.float32)
        for k, c in enumerate(_combinacoes()):
            w[k, c] = 2.0
        return torch.from_numpy(w).unsqueeze(1)          # [84, 1, 9]

    def fit(self, X):
        """X [janelas, canais, tempo] (sem NaN)."""
        import torch
        rng = np.random.default_rng(self.semente)
        n, c, L = X.shape
        por_nucleo = self.n_atributos // 84
        dil_max = np.log2((L - 1) / 8)
        dil, conta = np.unique(np.floor(2 ** np.linspace(0, dil_max, min(self.max_dil, por_nucleo))).astype(int),
                               return_counts=True)
        conta = conta * (por_nucleo // conta.sum())
        conta[: por_nucleo - conta.sum()] += 1                  # quantos limiares por (núcleo, dilatação)
        self.dilatacoes, self.n_por_dil = dil, conta
        self.W = self._pesos()
        quantis_base = (np.arange(1, por_nucleo * 84 + 1) * ((np.sqrt(5) + 1) / 2)) % 1
        self.canais, self.limiares = [], []
        q = 0
        with torch.no_grad():
            for di, (d, nq) in enumerate(zip(dil, conta)):
                # subconjunto de canais por núcleo (1 a 9 canais, como no MiniRocket multivariado)
                n_c = np.floor(2 ** rng.uniform(0, np.log2(min(c, 9) + 1), 84)).astype(int)
                masc = np.zeros((84, c), np.float32)
                for k in range(84):
                    masc[k, rng.choice(c, n_c[k], replace=False)] = 1
                self.canais.append(torch.from_numpy(masc))
                ex = X[rng.integers(0, n, 84)]                      # uma janela de treino por núcleo
                C = []
                for i in range(0, 84, self.lote):                   # núcleo k aplicado à janela k
                    Ci = self._conv(torch.from_numpy(np.ascontiguousarray(ex[i:i + self.lote])), di)
                    C.append(Ci[np.arange(len(Ci)), np.arange(i, i + len(Ci))].numpy())
                C = np.concatenate(C)
                qs = quantis_base[q: q + 84 * nq].reshape(84, nq)
                q += 84 * nq
                self.limiares.append(torch.from_numpy(
                    np.stack([np.quantile(C[k], qs[k]) for k in range(84)]).astype(np.float32)))
        return self

    def _conv(self, xb, di):
        import torch.nn.functional as Fn
        import torch
        d = int(self.dilatacoes[di])
        pad = (8 * d) // 2 if di % 2 == 0 else 0                # metade das dilatações com preenchimento
        # a convolução é linear: somar os canais antes de filtrar dá o mesmo que filtrar e somar depois
        z = torch.einsum('kc,ncl->nkl', self.canais[di], xb)                    # [n, 84, L]
        return Fn.conv1d(z, self.W, dilation=d, padding=pad, groups=84)         # [n, 84, L']

    def transform(self, X, progresso=None):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(X), self.lote):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + self.lote]))
                f = []
                for di in range(len(self.dilatacoes)):
                    C = self._conv(xb, di)                                        # [n, 84, L']
                    f.append((C[:, :, None, :] > self.limiares[di][None, :, :, None]).float().mean(-1).flatten(1))
                out.append(torch.cat(f, 1).numpy())
                if progresso:
                    progresso(len(xb))
        return np.concatenate(out)


def ridge():
    """Classificador padrão do MiniRocket: padronização + ridge com alpha escolhido por validação interna."""
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-1, 5, 13), class_weight='balanced'))


def _sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def atributos_minirocket(Xz, D, n_atributos=10_000, semente=0, progresso=None):
    """Atributos MiniRocket de todas as janelas, padronizados dentro de cada rato.

    Os filtros são aleatórios e os limiares vêm de quantis do sinal (nenhum rótulo é usado),
    então podem ser calculados uma vez para todas as janelas, como o z-score por rato.
    """
    X0 = np.nan_to_num(Xz)
    mr = MiniRocket(n_atributos, semente=semente).fit(X0)
    return vl.normalizar_por_rato(mr.transform(X0, progresso=progresso), D['rato'])


class _RidgeProba:
    """Ridge com saída em 'probabilidade' (sigmoide da decisão), para a média por sessão."""

    def __init__(self):
        self.m = ridge()

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        p = _sigmoide(self.m.decision_function(X))
        return np.c_[1 - p, p]


def validar_minirocket(D, A):
    """Deixa um rato de fora: ridge treinado nos 7 ratos, testado no 8º. Devolve (sessões, janelas)."""
    return validar_linear(D, A, _RidgeProba)


# ----------------------------------------------------------------------------- riemanniano

def covariancias(Xz, D, banda=None):
    """Covariância 16 x 16 por janela (OAS). Canais desligados viram identidade (variância 1, sem
    covariância), de forma que não puxam a matriz para lado nenhum."""
    from pyriemann.estimation import Covariances
    from scipy.signal import butter, sosfiltfilt
    X = Xz.copy()
    lig = np.isfinite(X).all(-1)                                  # [janelas, 16]
    X = np.nan_to_num(X)
    if banda:
        sos = butter(4, banda, btype='bandpass', fs=FS, output='sos')
        X = sosfiltfilt(sos, X, axis=-1).astype(np.float32)
    C = Covariances('oas').fit_transform(X.astype(np.float64))
    for i in range(len(C)):
        off = ~lig[i]
        if off.any():
            v = np.mean(np.diag(C[i])[~off]) if (~off).any() else 1.0
            C[i][off, :] = 0
            C[i][:, off] = 0
            C[i][off, off] = v
    return C + 1e-6 * np.eye(N_CANAIS)


def recentrar_por_rato(C, rato):
    """Cada rato: C -> M^-1/2 C M^-1/2, com M a média riemanniana das janelas dele (sem rótulo).
    Equivale ao z-score por rato, só que para matrizes de covariância."""
    from pyriemann.utils.base import invsqrtm
    from pyriemann.utils.mean import mean_riemann
    out = np.empty_like(C)
    for r in np.unique(rato):
        i = rato == r
        P = invsqrtm(mean_riemann(C[i]))
        out[i] = P @ C[i] @ P
    return out


def espaco_tangente(C):
    """Matrizes já recentradas -> vetores no espaço tangente na identidade (136 números para 16 canais)."""
    from pyriemann.utils.tangentspace import tangent_space
    return tangent_space(C, np.eye(C.shape[-1]))


def logistica(C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=5000))


def validar_linear(D, A, clf_fn=logistica):
    """Deixa um rato de fora com um classificador linear em atributos já calculados."""
    prev = []
    for r in sorted(np.unique(D['rato']), key=lambda r: int(r[1:])):
        te = D['rato'] == r
        clf = clf_fn().fit(A[~te], D['y'][~te])
        prev.append(_tabela(D, te, clf.predict_proba(A[te])[:, 1]))
    return _sessoes(prev)


# ----------------------------------------------------------------------------- comum

def _tabela(D, te, p):
    return pd.DataFrame({'rato': D['rato'][te], 'stem': D['stem'][te], 'condicao': D['condicao'][te],
                         'trial': D['trial'][te], 'y': D['y'][te], 'p': p})


def _sessoes(prev):
    jan = pd.concat(prev, ignore_index=True)
    sess = jan.groupby(['rato', 'stem', 'condicao', 'trial'], as_index=False).agg(
        y=('y', 'first'), p=('p', 'mean'), n_janelas=('p', 'size'))
    return sess, jan


def metricas(sess):
    from scipy.stats import mannwhitneyu
    return {'auc_sessao': vl.auc(sess.y, sess.p),
            'acc_bal_sessao': vl.acuracia_balanceada(sess.y, (sess.p > 0.5).astype(int)),
            'acc_sessao': float(((sess.p > 0.5) == sess.y).mean()),
            'maioria_sessao': float(max(sess.y.mean(), 1 - sess.y.mean())),
            'p_mann_whitney': mannwhitneyu(sess.p[sess.y == 1], sess.p[sess.y == 0], alternative='greater').pvalue}


def so_condicao(dados):
    """Régua sem sinal (condição + trial), no mesmo formato de sessões."""
    Xc, yc, rc, sc = vl.so_condicao(dados)
    s, _ = vl.validar(Xc, yc, rc, sc, 'so_condicao')
    return s.merge(dados[['stem', 'condicao', 'trial']], on='stem')


def tabela_por(sess, col):
    return sess.groupby(col).apply(lambda g: pd.Series({'sessoes': len(g), 'auc': vl.auc(g.y, g.p),
                                                        'acuracia': ((g.p > 0.5) == g.y).mean()}),
                                   include_groups=False)
