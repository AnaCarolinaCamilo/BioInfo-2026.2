"""O BrainBERT acrescenta algo além da condição? Modelo condição + embeddings vs. só condição.
Nulo: embaralha os embeddings entre as sessões do mesmo rato (rótulo e condição ficam fixos)."""
import os, sys, warnings, contextlib, io
from pathlib import Path
import numpy as np, pandas as pd
BASE = Path(os.environ.get('BIOINFO_BASE_DIR') or Path(__file__).resolve().parents[3]); sys.path.insert(0, str(BASE))
(BASE / 'saida_varredura_janelas').mkdir(exist_ok=True)
warnings.filterwarnings('ignore')
from utils import sparq_mat as sm, vit_lfp as vl
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

with contextlib.redirect_stdout(io.StringIO()):
    ses = sm.preparar_sessoes(BASE/'dados/saida_canais/mapa_canais_mat.csv', BASE/'dados/saida_canais/canais_testes.csv', pasta=BASE/'dados_sparq_mat', limiar=3.0)
dados = ses.merge(vl.carregar_rotulos(BASE/'dados/discrimina_por_sessao.xlsx'), on=['rato','condicao','trial'], how='left').dropna(subset=['lembrou']).reset_index(drop=True)
Z = vl.matriz_condicao(dados)            # one-hot por stem

def modelo(n_cond, k):
    emb = make_pipeline(SimpleImputer(), StandardScaler(), PCA(k))
    ct = ColumnTransformer([('cond', 'passthrough', list(range(n_cond))),
                            ('emb', emb, list(range(n_cond, n_cond + NE)))])
    return make_pipeline(ct, StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000))

def auc_loro(X, y, r, fazer):
    p = np.zeros(len(y))
    for g in np.unique(r):
        te = r == g
        p[te] = fazer().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return vl.auc(y, p)

D = pd.read_pickle(BASE/'dados_sparq_mat/embeddings_brainbert_1s_180jan.pkl')
dur = D.groupby('stem').t_ini.max() + 1
def carregar(a, j, trecho):
    e = pd.read_pickle(BASE/f'dados_sparq_mat/embeddings_brainbert_{a}.pkl')
    e = e[e.stem.isin(dados.stem)]
    if trecho == '2a metade':
        e = e[(e.t_ini + j/2) / e.stem.map(dur) >= 0.5]
    return e.reset_index(drop=True)

CONFIGS = {'1 s, 60 s (varredura)': ('1s_60jan', 1, 'inteira'),
           '1 s, sessão inteira':   ('1s_180jan', 1, 'inteira'),
           '1 s, 2a metade':        ('1s_180jan', 1, '2a metade'),
           '0,5 s, 60 s':           ('0p5s_120jan', 0.5, 'inteira'),
           '2 s, 60 s':             ('2s_30jan', 2, 'inteira')}
rng = np.random.default_rng(0); N = 1000; out = []
for nome, (a, j, tr) in CONFIGS.items():
    E, y, r, s = vl.representacao(carregar(a, j, tr), 'sessao_media_dp')
    C = Z.loc[s].values
    NE = E.shape[1]
    so_c = auc_loro(C, y, r, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000)))
    for k in (8, 32):
        real = auc_loro(np.hstack([C, E]), y, r, lambda: modelo(C.shape[1], k))
        linha = dict(config=nome, pca=k, so_condicao=round(so_c, 3), condicao_mais_emb=round(real, 3), ganho=round(real - so_c, 3))
        if k == 8:
            nul = []
            for _ in range(N):
                idx = np.arange(len(y))
                for g in np.unique(r):
                    m = np.where(r == g)[0]; idx[m] = rng.permutation(m)
                nul.append(auc_loro(np.hstack([C, E[idx]]), y, r, lambda: modelo(C.shape[1], k)))
            nul = np.array(nul)
            linha.update(nulo_mediana=round(np.median(nul), 3), nulo_p95=round(np.percentile(nul, 95), 3),
                         p=round((np.sum(nul >= real) + 1) / (N + 1), 3))
        out.append(linha); print(linha, flush=True)
pd.DataFrame(out).to_csv(BASE/'saida_varredura_janelas/condicao_mais_brainbert.csv', index=False)
