"""Camada treinável sobre o BrainBERT congelado: atenção sobre as janelas da sessão (MIL).
Cada sessão = conjunto de embeddings de janelas [n, 768]. Treina-se, em cada dobra (rato fora):
proj 768->32 + atenção (qual janela pesa mais) + saída, opcionalmente com a condição na saída.
Ensemble de 5 sementes. Permutação (rótulos embaralhados dentro do rato) para a melhor variante."""
import os, sys, warnings, contextlib, io
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
BASE = Path(os.environ.get('BIOINFO_BASE_DIR') or Path(__file__).resolve().parents[3]); sys.path.insert(0, str(BASE))
(BASE / 'saida_varredura_janelas').mkdir(exist_ok=True)
warnings.filterwarnings('ignore'); torch.set_num_threads(2)
from utils import sparq_mat as sm, vit_lfp as vl
with contextlib.redirect_stdout(io.StringIO()):
    ses = sm.preparar_sessoes(BASE/'dados/saida_canais/mapa_canais_mat.csv', BASE/'dados/saida_canais/canais_testes.csv', pasta=BASE/'dados_sparq_mat', limiar=3.0)
dados = ses.merge(vl.carregar_rotulos(BASE/'dados/discrimina_por_sessao.xlsx'), on=['rato','condicao','trial'], how='left').dropna(subset=['lembrou']).reset_index(drop=True)
COND = vl.matriz_condicao(dados).loc[dados.stem].values.astype(np.float32)
y = dados.lembrou.values.astype(int); r = dados.rato.values
E = pd.read_pickle(BASE/'dados_sparq_mat/embeddings_brainbert_1s_180jan.pkl')
E = E[E.stem.isin(dados.stem)]
dur = E.groupby('stem').t_ini.max() + 1
rel = (E.t_ini + 0.5) / E.stem.map(dur)

def bolsas(ini):
    e = E[rel >= ini]
    g = {s: np.stack([x.mean(0) for x in d.emb]).astype(np.float32) for s, d in e.groupby('stem')}
    return [g.get(s, np.zeros((1, 768), np.float32)) for s in dados.stem]

class MIL(nn.Module):
    def __init__(s, ncond, h=32, p=0.3):
        super().__init__()
        s.proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(p), nn.Linear(768, h), nn.GELU())
        s.att = nn.Linear(h, 1); s.out = nn.Linear(h + ncond, 1)
    def forward(s, x, c):
        h = s.proj(x); a = torch.softmax(s.att(h).squeeze(-1), 0)
        z = (a[:, None] * h).sum(0)
        return s.out(torch.cat([z, c]) if c.numel() else z)

def treinar(B, C, yy, idx, sem, ep=40, wd=1e-2):
    torch.manual_seed(sem); rng = np.random.default_rng(sem)
    m = MIL(C.shape[1]); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=wd)
    pw = torch.tensor((yy[idx] == 0).sum() / max(1, (yy[idx] == 1).sum()))
    for _ in range(ep):
        m.train()
        for i in rng.permutation(idx):
            x = torch.from_numpy(B[i]); 
            if len(x) > 8: x = x[torch.randperm(len(x))[:max(8, int(len(x) * 0.7))]]   # subamostra janelas
            l = nn.functional.binary_cross_entropy_with_logits(m(x, torch.from_numpy(C[i])).squeeze(), torch.tensor(float(yy[i])), pos_weight=pw)
            opt.zero_grad(); l.backward(); opt.step()
    return m

def auc_loro(B, C, yy, sementes=(0, 1, 2, 3, 4)):
    p = np.zeros(len(yy))
    for a in np.unique(r):
        te = np.where(r == a)[0]; tr = np.where(r != a)[0]
        ps = []
        for s in sementes:
            m = treinar(B, C, yy, tr, s); m.eval()
            with torch.no_grad():
                ps.append([torch.sigmoid(m(torch.from_numpy(B[i]), torch.from_numpy(C[i]))).item() for i in te])
        p[te] = np.mean(ps, 0)
    return vl.auc(yy, p)

SEM_C = np.zeros((len(y), 0), np.float32)
out = []
for tn, ini in [('inteira', 0), ('2o+3o tercos', 1/3), ('2a metade', 1/2)]:
    B = bolsas(ini)
    for cn, C in [('sem condicao', SEM_C), ('com condicao', COND)]:
        a = auc_loro(B, C, y); out.append(dict(trecho=tn, condicao=cn, auc=round(a, 3))); print(out[-1], flush=True)
res = pd.DataFrame(out); res.to_csv(BASE/'saida_varredura_janelas/cabeca_mil.csv', index=False)
# permutação da melhor variante (100 sorteios, 1 semente para caber no tempo)
best = res.sort_values('auc').iloc[-1]
B = bolsas({'inteira': 0, '2o+3o tercos': 1/3, '2a metade': 1/2}[best.trecho]); C = COND if best.condicao == 'com condicao' else SEM_C
real1 = auc_loro(B, C, y, sementes=(0,))
rng = np.random.default_rng(1); nul = []
for k in range(100):
    yp = y.copy()
    for a in np.unique(r):
        m = r == a; yp[m] = rng.permutation(y[m])
    nul.append(auc_loro(B, C, yp, sementes=(0,)))
nul = np.array(nul)
print(f'melhor: {dict(best)} | 1 semente: {real1:.3f} | nulo mediana {np.median(nul):.3f} p95 {np.percentile(nul,95):.3f} | p = {(np.sum(nul >= real1)+1)/101:.3f}')
