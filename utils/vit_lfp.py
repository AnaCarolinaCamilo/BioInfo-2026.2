"""LFP -> transformer pré-treinado em sinal intracraniano -> embeddings -> classificador lembrou/não lembrou.

Usado por vit_representacoes.ipynb. O alvo vem de dados/discrimina_por_sessao.xlsx: a sessão de teste
discriminou o objeto novo (lembrou = 1) ou não (0).

Modelos (pesos do Hugging Face via braindecode, encoder congelado):

    brainbert  BrainBERT (Wang et al., ICLR 2023), pré-treinado em LFP/sEEG intracraniano humano.
               Calcula o espectrograma (STFT, 0-200 Hz) dentro do modelo e trata cada canal
               separadamente, então aceita qualquer conjunto de canais. Entrada a 2048 Hz.
               43M parâmetros, roda em CPU.
    brant      Brant (Zhang et al., NeurIPS 2023), pré-treinado em sEEG intracraniano.
               Entrada a 250 Hz em patches de 6 s. ~508M parâmetros (~2 GB): lento em CPU.

As gravações têm durações diferentes. O encoder vê janelas de duração fixa; as representações
comparadas no notebook diferem em como juntam janelas e canais:

    janela             1 amostra por janela (média dos canais ativos); a sessão é a média das probabilidades
    sessao_media       1 amostra por sessão: média de todas as janelas e canais
    sessao_media_dp    1 amostra por sessão: média e desvio-padrão entre janelas (variabilidade no tempo)
    sessao_canais16    1 amostra por sessão: embedding médio de CADA canal na sua posição (16 x dim);
                       canal desligado fica vazio (NaN) e é imputado pela média do treino
    psd_bandas         linha de base sem modelo: log-potência em bandas clássicas, média dos canais
    psd_canais16       linha de base sem modelo: log-potência por banda em cada um dos 16 canais
    so_condicao        controle: só a condição e o trial (sem sinal). Se ele acerta tanto quanto o
                       modelo, o modelo pode estar reconhecendo a condição e não a memória

Canais: o mapa dados/saida_canais/mapa_canais_mat.csv (gerado por canais_desligados.ipynb) diz quais dos
16 canais estavam ligados em cada .int. Todo sinal é posto no formato fixo de 16 canais (canal N na
linha N-1); canal desligado = linha vazia (NaN), nunca zero.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

FS = 1000
MAX_NAN_JANELA = 0.20      # janela com mais de 20% de ruído (NaN do SPARQ) é descartada

MODELOS = {
    'brainbert': {'repo': 'braindecode/brainbert-pretrained', 'classe': 'BrainBERT', 'fs': 2048, 'janela_s': 5},
    'brant':     {'repo': 'braindecode/brant-pretrained',     'classe': 'Brant',     'fs': 250,  'janela_s': 30},
}

BANDAS = {'delta': (1, 4), 'teta': (4, 12), 'beta': (12, 30), 'gama_baixa': (30, 55), 'gama_alta': (65, 100)}


# ----------------------------------------------------------------------------- rótulos

def carregar_rotulos(xlsx):
    """Lê dados/discrimina_por_sessao.xlsx -> rato, condicao (NOR/25/50/75), trial (T1..T4), lembrou, d2."""
    bruto = pd.read_excel(xlsx, header=None)
    cab = bruto.index[bruto.iloc[:, 0].astype(str).str.strip().str.startswith('Condi')][0]
    df = bruto.iloc[cab + 1:].copy()
    df.columns = [str(c).strip() for c in bruto.iloc[cab]]
    col_cond, col_rato = df.columns[0], df.columns[1]
    df = df[df[col_cond].astype(str).str.strip().isin(['NOR', '25%', '50%', '75%'])]
    linhas = []
    for _, r in df.iterrows():
        for s in range(1, 5):
            linhas.append({
                'rato': str(r[col_rato]).strip().upper(),
                'condicao': str(r[col_cond]).strip().rstrip('%'),
                'trial': f'T{s}',
                'lembrou': {'Sim': 1, 'Não': 0}.get(str(r[f'S{s}']).strip(), np.nan),
                'd2': pd.to_numeric(r.get(f'D2 S{s}'), errors='coerce'),
            })
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------------- sinal

N_CANAIS = 16


def carregar_mapa_canais(csv):
    """Lê dados/saida_canais/mapa_canais_mat.csv (uma linha por .int, ch01..ch16 vazio = desligado)."""
    return pd.read_csv(csv, sep=';', encoding='utf-8-sig')


def ligados_da_sessao(mapa, stem, rato=None, condicao=None, trial=None):
    """Canais ligados (1..16) da sessão, pelo nome do .int; se não achar, por rato/condição/trial."""
    m = mapa[mapa['arquivo_int'] == stem]
    if m.empty and rato is not None:
        m = mapa[(mapa['rato'] == rato) & (mapa['condicao'].astype(str) == str(condicao))
                 & (mapa['trial'] == trial) & mapa['principal']]
    if m.empty:
        return None
    r = m.iloc[0]
    return [c for c in range(1, N_CANAIS + 1) if pd.notna(r[f'ch{c:02d}'])]


def carregar_sinal(caminho, ligados=None):
    """[16, amostras] float32 no formato fixo: canal N na linha N-1.

    NaN = ruído marcado pelo SPARQ. Com ligados (lista 1..16, do mapa de canais), as linhas dos
    canais desligados viram NaN inteiras, em vez de zero.
    """
    x = np.load(caminho, allow_pickle=False).astype(np.float32)
    if ligados is not None:
        desl = [c - 1 for c in range(1, N_CANAIS + 1) if c not in ligados]
        x[desl] = np.nan
    return x


def canais_ativos(x, ligados=None):
    """Máscara [16] dos canais ligados: pelo mapa de canais, se dado; senão, canal não zerado."""
    if ligados is not None:
        return np.isin(np.arange(1, N_CANAIS + 1), ligados)
    return np.nansum(np.abs(x), axis=1) > 0


def para_16(valores, ligados, fill=np.nan):
    """[n_ligados, ...] -> [16, ...] com cada canal na sua posição e os desligados vazios."""
    valores = np.asarray(valores)
    out = np.full((N_CANAIS,) + valores.shape[1:], fill, dtype=np.float32)
    out[np.asarray(ligados) - 1] = valores
    return out


def janelas(x, janela_s, max_janelas=None, fs=FS, ligados=None, info=False):
    """Janelas não sobrepostas de janela_s segundos, só dos canais ativos.

    Descarta janelas com mais de MAX_NAN_JANELA de ruído; o ruído restante vira 0.
    Com max_janelas, escolhe janelas espalhadas pela sessão inteira.
    Devolve (lista de [canais_ligados, amostras], inícios em s). Com info=True devolve também
    um DataFrame com todas as janelas possíveis, a fração de ruído e se foi usada.
    """
    ativos = canais_ativos(x, ligados)
    xa = x[ativos]
    n = int(janela_s * fs)
    ruido = ~np.isfinite(xa).all(0)
    todas = list(range(0, xa.shape[1] - n + 1, n))
    inicios = [i for i in todas if ruido[i:i + n].mean() <= MAX_NAN_JANELA]
    if max_janelas and len(inicios) > max_janelas:
        inicios = [inicios[k] for k in np.linspace(0, len(inicios) - 1, max_janelas).round().astype(int)]
    out = [np.nan_to_num(xa[:, i:i + n]) for i in inicios]
    if info:
        usadas = set(inicios)
        tab = pd.DataFrame({'t_ini': np.array(todas) / fs, 'frac_ruido': [ruido[i:i + n].mean() for i in todas],
                            'usada': [i in usadas for i in todas]})
        return out, np.array(inicios) / fs, tab
    return out, np.array(inicios) / fs


def reamostrar(w, fs_saida, fs=FS):
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(fs_saida), int(fs))
    return resample_poly(w, int(fs_saida) // g, int(fs) // g, axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------- modelo pré-treinado

def carregar_modelo(nome='brainbert'):
    """Carrega o encoder pré-treinado (pesos do Hugging Face) em modo de avaliação, congelado."""
    import os
    import warnings
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    warnings.filterwarnings('ignore', message='.*unauthenticated requests.*')
    import braindecode.models as bm
    cfg = MODELOS[nome]
    modelo = getattr(bm, cfg['classe']).from_pretrained(cfg['repo'], n_outputs=2)
    modelo.eval()
    for p in modelo.parameters():
        p.requires_grad_(False)
    return modelo


def entrada_do_modelo(modelo, w, nome='brainbert'):
    """O que o transformer recebe para uma janela [canais, amostras a 1 kHz].

    BrainBERT: espectrograma interno [canais, quadros, 40 freq] (z-score por frequência, 0-200 Hz).
    """
    import torch
    x = torch.tensor(reamostrar(w, MODELOS[nome]['fs']))[None]
    with torch.no_grad():
        if hasattr(modelo, 'spectrogram'):
            return modelo.spectrogram(x)[0].numpy()
        return x[0].numpy()


def extrair_embeddings(sessoes, nome='brainbert', janela_s=None, max_janelas=12, cache=None,
                       modelo=None, progresso=True):
    """Embedding de cada (sessão, janela, canal) com o encoder congelado.

    Devolve DataFrame com uma linha por janela: rato, stem, lembrou, t_ini, emb (array [canais, dim]).
    Com cache (arquivo .pkl), reaproveita sessões já processadas.
    """
    import torch
    cfg = MODELOS[nome]
    janela_s = janela_s or cfg['janela_s']
    cache = Path(cache) if cache else None
    feito = pd.read_pickle(cache) if cache and cache.exists() else pd.DataFrame()
    chave = f'{nome}|{janela_s}|{max_janelas}'
    outros = pd.DataFrame()
    if len(feito):                                  # o cache guarda várias configurações lado a lado
        outros = feito[feito['config'] != chave]
        feito = feito[feito['config'] == chave]
    pendentes = sessoes[~sessoes['stem'].isin(set(feito.get('stem', [])))]
    pedidas = set(sessoes['stem'])
    if len(pendentes) == 0:
        return feito[feito['stem'].isin(pedidas)].reset_index(drop=True)

    modelo = modelo or carregar_modelo(nome)
    it = pendentes.iterrows()
    if progresso:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(pendentes), desc=f'embeddings {nome}')
    linhas = []
    for _, s in it:
        lig = list(s['ligados']) if 'ligados' in s and s['ligados'] is not None else None
        x = carregar_sinal(s['sinal'], lig)
        lig = lig or [c + 1 for c in np.where(canais_ativos(x))[0]]
        ws, t0 = janelas(x, janela_s, max_janelas, ligados=lig)
        for w, t in zip(ws, t0):
            x = torch.tensor(reamostrar(w, cfg['fs']))[None]
            with torch.no_grad():
                tok = modelo(x, return_features=True)['tokens'][0]          # [canais, quadros, dim]
            linhas.append({'config': chave, 'rato': s['rato'], 'stem': s['stem'], 'condicao': s['condicao'],
                           'trial': s['trial'], 'lembrou': int(s['lembrou']), 't_ini': t,
                           'canais': lig, 'emb': tok.mean(1).numpy().astype(np.float32)})
        if cache:                                                            # salva a cada sessão
            pd.concat([outros, feito, pd.DataFrame(linhas)], ignore_index=True).to_pickle(cache)
    tudo = pd.concat([feito, pd.DataFrame(linhas)], ignore_index=True)
    return tudo[tudo['stem'].isin(pedidas)].reset_index(drop=True)


# ----------------------------------------------------------------------------- representações

def emb_16(linha):
    """Embedding de uma janela no formato [16, dim], canal desligado = NaN."""
    return para_16(linha['emb'], linha['canais'])


def representacao(emb, nome):
    """Transforma a tabela de embeddings por janela em (X, y, rato, sessao)."""
    if nome == 'sessao_canais16':
        X, y, r, s = [], [], [], []
        for stem, g in emb.groupby('stem', sort=False):
            e16 = np.stack([emb_16(l) for _, l in g.iterrows()])             # [janelas, 16, dim]
            with np.errstate(all='ignore'):
                X.append(np.nanmean(e16, 0).ravel())                         # canal desligado continua NaN
            y.append(g['lembrou'].iloc[0]); r.append(g['rato'].iloc[0]); s.append(stem)
        return np.stack(X), np.array(y), np.array(r), np.array(s)
    m = np.stack([e.mean(0) for e in emb['emb']])                            # média dos canais ligados
    if nome == 'janela':
        return m, emb['lembrou'].values, emb['rato'].values, emb['stem'].values
    g = pd.DataFrame({'stem': emb['stem'].values, 'i': range(len(emb))}).groupby('stem', sort=False)['i']
    X, y, r, s = [], [], [], []
    for stem, idx in g:
        idx = idx.values
        v = [m[idx].mean(0)]
        if nome == 'sessao_media_dp':
            v.append(m[idx].std(0))
        elif nome != 'sessao_media':
            raise ValueError(nome)
        X.append(np.concatenate(v))
        y.append(emb['lembrou'].values[idx[0]]); r.append(emb['rato'].values[idx[0]]); s.append(stem)
    return np.stack(X), np.array(y), np.array(r), np.array(s)


def bandas_por_canal(sessoes):
    """[sessões, 16, bandas]: log-potência relativa por banda de cada canal; desligado = NaN."""
    from scipy.signal import welch
    out = []
    for _, s in sessoes.iterrows():
        lig = list(s['ligados']) if 'ligados' in s and s['ligados'] is not None else None
        x = carregar_sinal(s['sinal'], lig)
        at = canais_ativos(x, lig)
        f, p = welch(np.nan_to_num(x[at]), fs=FS, nperseg=2048)
        p = p / p[:, (f >= 1) & (f <= 100)].sum(1, keepdims=True)
        b = np.stack([np.log10(p[:, (f >= a) & (f < c)].sum(1)) for a, c in BANDAS.values()], 1)
        out.append(para_16(b, np.where(at)[0] + 1))
    return np.stack(out)


def psd_bandas(sessoes, por_canal=False, bandas=None):
    """Linha de base sem modelo: log-potência relativa por banda (sessão inteira).

    por_canal=False: média dos canais ligados (5 números). True: os 16 canais na posição (80 números, NaN = desligado).
    """
    b = bandas if bandas is not None else bandas_por_canal(sessoes)
    with np.errstate(all='ignore'):
        X = b.reshape(len(b), -1) if por_canal else np.nanmean(b, 1)
    return X, sessoes['lembrou'].values.astype(int), sessoes['rato'].values, sessoes['stem'].values


def so_condicao(sessoes):
    """Controle sem sinal: condição (NOR/25/50/75) e trial (T1..T4) em one-hot."""
    X = pd.get_dummies(sessoes[['condicao', 'trial']].astype(str)).values.astype(float)
    return X, sessoes['lembrou'].values.astype(int), sessoes['rato'].values, sessoes['stem'].values


# ----------------------------------------------------------------------------- classificador e validação

def auc(y, p):
    """AUC pela estatística de Mann-Whitney (NaN se só houver uma classe)."""
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))


def acuracia_balanceada(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(np.mean([(yhat[y == c] == c).mean() for c in np.unique(y)]))


def classificador(C=0.1):
    """Sonda linear: padronização + PCA (até 32 componentes) + regressão logística balanceada."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class _PCAseguro(PCA):          # nunca pede mais componentes que amostras/atributos
        def fit(self, X, y=None):
            self.n_components = min(32, X.shape[0] - 1, X.shape[1])
            return super().fit(X, y)

        def fit_transform(self, X, y=None):
            self.n_components = min(32, X.shape[0] - 1, X.shape[1])
            return super().fit_transform(X, y)

    from sklearn.impute import SimpleImputer
    # o imputador preenche canais desligados (NaN) com a média do treino; colunas todas vazias saem
    return make_pipeline(SimpleImputer(strategy='mean'), StandardScaler(), _PCAseguro(),
                         LogisticRegression(C=C, class_weight='balanced', max_iter=2000))


def validar(X, y, ratos, sessoes, nome, C=0.1):
    """Validação cruzada em grupos: deixa um rato de fora quando há vários ratos,
    ou uma sessão de fora quando há um só. Nenhuma janela do grupo de teste entra no treino.

    Métricas por sessão (média das probabilidades das janelas, quando houver).
    """
    por_rato = len(np.unique(ratos)) > 1
    grupos = ratos if por_rato else sessoes
    linhas = []
    for g in np.unique(grupos):
        te, tr = grupos == g, grupos != g
        if len(np.unique(y[tr])) < 2:
            continue
        clf = classificador(C).fit(X[tr], y[tr])
        linhas.append(pd.DataFrame({'rato': ratos[te], 'stem': sessoes[te], 'y': y[te],
                                    'p': clf.predict_proba(X[te])[:, 1]}))
    am = pd.concat(linhas, ignore_index=True)
    sess = am.groupby(['rato', 'stem'], as_index=False).agg(y=('y', 'first'), p=('p', 'mean'),
                                                            n_janelas=('p', 'size'))
    met = {
        'representacao': nome, 'validacao': 'deixa um rato de fora' if por_rato else 'deixa uma sessão de fora',
        'dim': X.shape[1], 'amostras': len(am), 'sessoes': len(sess),
        'auc_sessao': auc(sess.y, sess.p),
        'acc_bal_sessao': acuracia_balanceada(sess.y, (sess.p > 0.5).astype(int)),
        'acc_sessao': float(((sess.p > 0.5) == sess.y).mean()),
        'maioria_sessao': float(max(sess.y.mean(), 1 - sess.y.mean())),
    }
    if por_rato:
        acc = sess.groupby('rato').apply(lambda g: ((g.p > 0.5) == g.y).mean(), include_groups=False)
        met['acc_por_rato'] = ' '.join(f'{k}:{v:.2f}' for k, v in acc.items())
    return sess, met


def pca2(X):
    Xc = (X - X.mean(0)) / (X.std(0) + 1e-8)
    u, s, _ = np.linalg.svd(Xc, full_matrices=False)
    return u[:, :2] * s[:2], s[:2] ** 2 / (s ** 2).sum()


def permutacao(X, y, ratos, sessoes, n=200, C=0.1, semente=0):
    """AUC por sessão com os rótulos embaralhados (dentro de cada rato), n vezes.

    Devolve as AUCs nulas. p-valor = fração das nulas >= AUC real.
    """
    rng = np.random.default_rng(semente)
    # embaralha por sessão (todas as janelas de uma sessão ficam com o mesmo rótulo)
    s_unicas = pd.DataFrame({'s': sessoes, 'r': ratos, 'y': y}).drop_duplicates('s')
    nulas = []
    for _ in range(n):
        yp = s_unicas.groupby('r')['y'].transform(lambda v: rng.permutation(v.values))
        mapa = dict(zip(s_unicas['s'], yp))
        _, met = validar(X, np.array([mapa[s] for s in sessoes]), ratos, sessoes, 'perm', C)
        nulas.append(met['auc_sessao'])
    return np.array(nulas)


def completar_cache(cache, mapa):
    """Acrescenta a coluna 'canais' (ligados, pelo mapa de canais) a caches antigos."""
    cache = Path(cache)
    if not cache.exists():
        return
    c = pd.read_pickle(cache)
    if 'canais' in c and c['canais'].notna().all():
        return
    lig = {st: ligados_da_sessao(mapa, st, g['rato'].iloc[0], g['condicao'].iloc[0], g['trial'].iloc[0])
           for st, g in c.groupby('stem')}
    novos = []
    for st, e, old in zip(c['stem'], c['emb'], c.get('canais', [None] * len(c))):
        l = old if isinstance(old, list) else lig[st]
        if l is None or len(l) != e.shape[0]:
            raise ValueError(f'{st}: {e.shape[0]} canais no cache, mapa diz {l}')
        novos.append(l)
    c['canais'] = novos
    c.to_pickle(cache)


def normalizar_por_rato(X, ratos):
    """z-score de cada atributo dentro de cada rato (média 0, desvio 1 por rato).

    Tira a "assinatura" do animal (impedância dos eletrodos, posição, ganho) antes do
    classificador. Usa só o sinal, nunca o rótulo: no rato de teste as estatísticas vêm
    das próprias sessões dele, sem olhar se lembrou ou não. NaN (canal desligado) continua NaN.
    """
    X = np.asarray(X, dtype=np.float64).copy()
    for r in np.unique(ratos):
        m = ratos == r
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)       # canal desligado no rato inteiro: tudo NaN
            mu, dp = np.nanmean(X[m], 0), np.nanstd(X[m], 0)
        dp = np.where(np.isfinite(dp) & (dp > 1e-12), dp, 1.0)
        X[m] = (X[m] - mu) / dp
    return X


# ----------------------------------------------------------------------------- regressão do D2 (vit_regressao_d2.ipynb)

def matriz_condicao(sessoes):
    """One-hot de condição (NOR/25/50/75) e trial (T1..T4), indexado pelo stem da sessão."""
    Z = pd.get_dummies(sessoes[['condicao', 'trial']].astype(str)).astype(float)
    Z.index = sessoes['stem'].values
    return Z


def regressor(alphas=(1, 10, 100, 1000, 10000)):
    """Sonda linear para valor contínuo: imputa canais vazios -> padroniza -> PCA (até 32) -> ridge.

    A força da regularização (alpha) é escolhida por validação interna só com os ratos de treino.
    """
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class _PCAseguro(PCA):
        def fit(self, X, y=None):
            self.n_components = min(32, X.shape[0] - 1, X.shape[1])
            return super().fit(X, y)

        def fit_transform(self, X, y=None):
            self.n_components = min(32, X.shape[0] - 1, X.shape[1])
            return super().fit_transform(X, y)

    return make_pipeline(SimpleImputer(strategy='mean'), StandardScaler(), _PCAseguro(),
                         RidgeCV(alphas=np.asarray(alphas, float)))


def _spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def _r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def validar_regressao(X, d2, ratos, sessoes, Z, nome='', sem_condicao=False):
    """Prevê o D2 deixando um rato de fora, em duas etapas ajustadas só com os ratos de treino:

    1. modelo da condição: D2 ~ condição + trial (regressão linear com ridge leve);
    2. modelo do LFP: resíduo (D2 - previsão da condição) ~ atributos do sinal (regressor()).
    Previsão completa = condição + LFP. Com X=None, só a etapa 1 (controle sem sinal).
    Com sem_condicao=True, o LFP prevê o D2 direto, sem a etapa 1.

    X, d2, ratos e sessoes têm uma linha por amostra (janela ou sessão); Z é matriz_condicao().
    As métricas são por sessão (média das previsões das janelas):
      r2_condicao, r2_completo, delta_r2 (ganho do LFP sobre a condição),
      spearman (D2 previsto x real) e spearman_parcial (parte prevista pelo LFP x D2 menos a
      previsão da condição: "o LFP acerta o que a condição não explica?").
    """
    from sklearn.linear_model import Ridge
    d2, ratos, sessoes = np.asarray(d2, float), np.asarray(ratos), np.asarray(sessoes)
    Zr = Z.loc[sessoes].values
    linhas = []
    for g in np.unique(ratos):
        te, tr = ratos == g, ratos != g
        if sem_condicao:
            pc_tr, pc_te = np.full(tr.sum(), d2[tr].mean()), np.full(te.sum(), d2[tr].mean())
        else:
            mc = Ridge(alpha=1.0).fit(Zr[tr], d2[tr])
            pc_tr, pc_te = mc.predict(Zr[tr]), mc.predict(Zr[te])
        pl_te = np.zeros(te.sum())
        if X is not None:
            ml = regressor().fit(X[tr], d2[tr] - pc_tr)
            pl_te = ml.predict(X[te])
        linhas.append(pd.DataFrame({'rato': ratos[te], 'stem': sessoes[te], 'd2': d2[te],
                                    'p_cond': pc_te, 'p_lfp': pl_te, 'p': pc_te + pl_te}))
    am = pd.concat(linhas, ignore_index=True)
    s = am.groupby(['rato', 'stem'], as_index=False).agg(d2=('d2', 'first'), p_cond=('p_cond', 'mean'),
                                                         p_lfp=('p_lfp', 'mean'), p=('p', 'mean'),
                                                         n=('p', 'size'))
    s['residuo'] = s['d2'] - s['p_cond']
    met = {'representacao': nome, 'dim': 0 if X is None else X.shape[1], 'amostras': len(am), 'sessoes': len(s),
           'r2_condicao': _r2(s.d2, s.p_cond), 'r2_completo': _r2(s.d2, s.p),
           'spearman': _spearman(s.p, s.d2),
           'spearman_parcial': _spearman(s.p_lfp, s.residuo) if X is not None else np.nan,
           'acerta_sinal': float(((s.p > 0) == (s.d2 > 0)).mean())}
    met['delta_r2'] = met['r2_completo'] - met['r2_condicao']
    met['spearman_por_rato'] = ' '.join(f"{r}:{_spearman(g.p, g.d2):.2f}" for r, g in s.groupby('rato'))
    return s, met


def permutacao_d2(X, d2, ratos, sessoes, Z, grupos, n=100, semente=0, sem_condicao=False):
    """Nulo do ganho do LFP: embaralha o D2 entre sessões do mesmo grupo (rato x condição).

    Mantém o efeito da condição (e do rato) e quebra só a ligação LFP -> D2.
    grupos: dict stem -> rótulo do grupo. Devolve DataFrame com delta_r2 e spearman_parcial nulos.
    """
    rng = np.random.default_rng(semente)
    sessoes = np.asarray(sessoes)
    u = pd.DataFrame({'s': sessoes, 'd2': d2}).drop_duplicates('s')
    u['g'] = u['s'].map(grupos)
    out = []
    for _ in range(n):
        dp = u.groupby('g')['d2'].transform(lambda v: rng.permutation(v.values))
        m = dict(zip(u['s'], dp))
        _, met = validar_regressao(X, np.array([m[s] for s in sessoes]), ratos, sessoes, Z, sem_condicao=sem_condicao)
        out.append({'delta_r2': met['delta_r2'], 'spearman_parcial': met['spearman_parcial'],
                    'spearman': met['spearman']})
    return pd.DataFrame(out)
