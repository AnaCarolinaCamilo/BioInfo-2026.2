import os, sys, warnings, contextlib, io
from pathlib import Path
import numpy as np, pandas as pd
BASE = Path(os.environ.get('BIOINFO_BASE_DIR') or Path(__file__).resolve().parents[3]); sys.path.insert(0, str(BASE))
(BASE / 'saida_varredura_janelas').mkdir(exist_ok=True)
warnings.filterwarnings('ignore')
from utils import sparq_mat as sm, vit_lfp as vl
with contextlib.redirect_stdout(io.StringIO()):
    ses = sm.preparar_sessoes(BASE/'dados/saida_canais/mapa_canais_mat.csv', BASE/'dados/saida_canais/canais_testes.csv', pasta=BASE/'dados_sparq_mat', limiar=3.0)
dados = ses.merge(vl.carregar_rotulos(BASE/'dados/discrimina_por_sessao.xlsx'), on=['rato','condicao','trial'], how='left').dropna(subset=['lembrou'])
D = pd.read_pickle(BASE/'dados_sparq_mat/embeddings_brainbert_1s_180jan.pkl')
dur = D.groupby('stem').t_ini.max() + 1
arqs = {0.5:'0p5s_120jan',1:'1s_180jan',1.5:'1p5s_40jan',2:'2s_30jan',5:'5s_12jan',10:'10s_6jan',20:'20s_3jan'}
out=[]
for j,a in arqs.items():
    e = pd.read_pickle(BASE/f'dados_sparq_mat/embeddings_brainbert_{a}.pkl')
    e = e[e.stem.isin(dados.stem)].copy()
    rel = (e.t_ini + j/2) / e.stem.map(dur)
    trechos = [('2a metade', rel>=0.5)] + ([('1a metade', rel<0.5)] if j in (1, 2) else [])
    for trecho, m in trechos:
        X,y,r,s = vl.representacao(e[m].reset_index(drop=True), 'sessao_media_dp')
        _, met = vl.validar(X,y,r,s,'x')
        nul = vl.permutacao(X,y,r,s,n=1000)
        p = (np.sum(nul >= met['auc_sessao'])+1)/1001
        out.append(dict(janela=j, trecho=trecho, auc=round(met['auc_sessao'],3), p95_nulas=round(np.percentile(nul,95),3), p=round(p,3)))
        print(out[-1], flush=True)
pd.DataFrame(out).to_csv(BASE/'saida_varredura_janelas/metade_permutacoes.csv', index=False)
