"""Grade de estratégias para o BrainBERT congelado + seleção aninhada (honesta) por rato.

Para cada candidato (janela x trecho x atributo x normalização x classificador x com/sem condição):
  - AUC deixando um rato de fora (o número "otimista" se escolhermos o melhor depois);
  - previsões aninhadas: para cada rato de teste k, o candidato é escolhido só pelos outros 7 ratos
    (com modelos que nunca viram k). A AUC dessas previsões é a estimativa honesta da busca inteira.
"""
import os, sys, warnings, contextlib, io, itertools, pickle
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
BASE = Path(os.environ.get('BIOINFO_BASE_DIR') or Path(__file__).resolve().parents[3]); sys.path.insert(0, str(BASE))
(BASE / 'saida_varredura_janelas').mkdir(exist_ok=True)
warnings.filterwarnings('ignore')
from utils import sparq_mat as sm, vit_lfp as vl
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

SAIDA = BASE / 'saida_varredura_janelas'
with contextlib.redirect_stdout(io.StringIO()):
    ses = sm.preparar_sessoes(BASE/'dados/saida_canais/mapa_canais_mat.csv', BASE/'dados/saida_canais/canais_testes.csv', pasta=BASE/'dados_sparq_mat', limiar=3.0)
dados = ses.merge(vl.carregar_rotulos(BASE/'dados/discrimina_por_sessao.xlsx'), on=['rato','condicao','trial'], how='left').dropna(subset=['lembrou']).reset_index(drop=True)
Z = vl.matriz_condicao(dados)
ORDEM = dados.stem.values                               # todas as matrizes nesta ordem de sessões
y = dados.lembrou.values.astype(int); r = dados.rato.values
COND = Z.loc[ORDEM].values

D = pd.read_pickle(BASE/'dados_sparq_mat/embeddings_brainbert_1s_180jan.pkl')
dur = D.groupby('stem').t_ini.max() + 1
ARQS = {0.5: '0p5s_120jan', 1: '1s_180jan', 1.5: '1p5s_40jan', 2: '2s_30jan'}
TRECHOS = {'inteira': 0, '2o+3o tercos': 1/3, '2a metade': 1/2, 'ultimo terco': 2/3}

def atributos(e, rep):
    if rep == 'canais16':
        X, _, _, s = vl.representacao(e, 'sessao_canais16')
    else:
        m = np.stack([x.mean(0) for x in e['emb']])
        g = pd.DataFrame({'stem': e.stem.values, 'i': range(len(e))}).groupby('stem', sort=False)['i']
        X, s = [], []
        for stem, idx in g:
            v = m[idx.values]
            partes = [v.mean(0)]
            if rep in ('media_dp', 'media_dp_q'): partes.append(v.std(0))
            if rep == 'media_dp_q': partes += [np.percentile(v, 10, 0), np.percentile(v, 90, 0)]
            X.append(np.concatenate(partes)); s.append(stem)
        X, s = np.stack(X), np.array(s)
    return pd.DataFrame(X, index=s).reindex(ORDEM).values   # sessão sem janela no trecho -> NaN

FEATS = {}
for j, a in ARQS.items():
    e0 = pd.read_pickle(BASE/f'dados_sparq_mat/embeddings_brainbert_{a}.pkl')
    e0 = e0[e0.stem.isin(ORDEM)]
    rel = (e0.t_ini + j/2) / e0.stem.map(dur)
    for tn, ini in TRECHOS.items():
        e = e0[rel >= ini].reset_index(drop=True)
        for rep in ['media', 'media_dp', 'media_dp_q', 'canais16']:
            FEATS[(j, tn, rep)] = atributos(e, rep).astype(np.float32)
    print('atributos', j, flush=True)

CLFS = {'pca8_C0.1': (8, 0.1), 'pca32_C0.1': (32, 0.1), 'pca32_C0.01': (32, 0.01), 'pca32_C1': (32, 1.0), 'semPCA_C0.001': (None, 0.001)}

def montar(k, C, ncond):
    emb = [SimpleImputer(), StandardScaler()] + ([PCA(k)] if k else [])
    log = LogisticRegression(C=C, class_weight='balanced', max_iter=3000)
    if ncond == 0:
        return make_pipeline(*emb, log)
    ct = ColumnTransformer([('c', 'passthrough', list(range(ncond))), ('e', make_pipeline(*emb), slice(ncond, None))])
    return make_pipeline(ct, StandardScaler(), log)

RATOS = np.unique(r)
def prever(X, k, C, ncond):
    """Devolve (p_externo [n], p_interno dict[(k_fora, j_teste)] -> previsões no rato j treinando sem k e j)."""
    pe = np.zeros(len(y)); pi = {}
    for a in RATOS:
        te = r == a
        k_ = min(k, (~te).sum() - 1) if k else None
        pe[te] = montar(k_, C, ncond).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        for b in RATOS:
            if b == a: continue
            tr = (r != a) & (r != b); tb = r == b
            k_ = min(k, tr.sum() - 1) if k else None
            pi[(a, b)] = montar(k_, C, ncond).fit(X[tr], y[tr]).predict_proba(X[tb])[:, 1]
    return pe, pi

def candidato(chave):
    j, tn, rep, norm, clf, cond = chave
    X = FEATS[(j, tn, rep)]
    if norm: X = vl.normalizar_por_rato(X, r)
    k, C = CLFS[clf]
    if cond: X = np.hstack([COND, X])
    pe, pi = prever(X, k, C, COND.shape[1] if cond else 0)
    return chave, pe, pi

chaves = list(itertools.product(ARQS, TRECHOS, ['media', 'media_dp', 'media_dp_q', 'canais16'], [False, True], CLFS, [False, True]))
print(len(chaves), 'candidatos', flush=True)
res = Parallel(n_jobs=7, verbose=5)(delayed(candidato)(c) for c in chaves)
# só condição, como candidato também
pe, pi = prever(COND, None, 0.1, 0)
res.append((('-', '-', 'so_condicao', False, 'semPCA_C0.1', True), pe, pi))
pickle.dump(res, open(SAIDA/'grade_brainbert.pkl', 'wb'))

# ---- AUC por candidato (otimista se escolher o máximo) e seleção aninhada (honesta)
tab = pd.DataFrame([dict(janela=c[0], trecho=c[1], atributo=c[2], norm_rato=c[3], clf=c[4], com_condicao=c[5],
                         auc=vl.auc(y, pe)) for c, pe, _ in res])
tab.sort_values('auc', ascending=False).to_csv(SAIDA/'grade_brainbert.csv', index=False)

def aninhado(sub):
    p = np.zeros(len(y)); escolhas = {}
    for a in RATOS:
        m = r != a
        melhor, best = None, -1
        for c, pe, pi in sub:
            pin = np.zeros(len(y))
            for b in RATOS:
                if b != a: pin[r == b] = pi[(a, b)]
            s = vl.auc(y[m], pin[m])
            if s > best: best, melhor = s, (c, pe)
        p[r == a] = melhor[1][r == a]; escolhas[a] = melhor[0]
    return vl.auc(y, p), escolhas

sem_cond = [x for x in res if not x[0][5]]
com_cond = [x for x in res if x[0][5]]
for nome, sub in [('só BrainBERT (sem condição)', sem_cond), ('BrainBERT + condição (inclui só condição)', com_cond), ('tudo', res)]:
    a, esc = aninhado(sub)
    print(f'\n[{nome}] máximo da grade = {max(vl.auc(y, pe) for _, pe, _ in sub):.3f} | AUC aninhada (honesta) = {a:.3f}')
    for k, v in esc.items(): print('   ', k, v)
print(tab.sort_values('auc', ascending=False).head(25).to_string())
