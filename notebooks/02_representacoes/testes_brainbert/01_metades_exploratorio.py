import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
BASE = Path(os.environ.get('BIOINFO_BASE_DIR') or Path(__file__).resolve().parents[3]); sys.path.insert(0, str(BASE))
(BASE / 'saida_varredura_janelas').mkdir(exist_ok=True)
warnings.filterwarnings('ignore')
from utils import sparq_mat as sm, vit_lfp as vl
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    ses = sm.preparar_sessoes(BASE/'dados/saida_canais/mapa_canais_mat.csv', BASE/'dados/saida_canais/canais_testes.csv', pasta=BASE/'dados_sparq_mat', limiar=3.0)
dados = ses.merge(vl.carregar_rotulos(BASE/'dados/discrimina_por_sessao.xlsx'), on=['rato','condicao','trial'], how='left').dropna(subset=['lembrou'])
D = pd.read_pickle(BASE/'dados_sparq_mat/embeddings_brainbert_1s_180jan.pkl')
dur = D.groupby('stem').t_ini.max() + 1
print('duração (s): mediana', dur.median(), 'min', dur.min(), 'max', dur.max())
arqs = {0.5:'0p5s_120jan',1:'1s_180jan',1.5:'1p5s_40jan',2:'2s_30jan',5:'5s_12jan',10:'10s_6jan',20:'20s_3jan'}
out=[]
for j,a in arqs.items():
    e = pd.read_pickle(BASE/f'dados_sparq_mat/embeddings_brainbert_{a}.pkl')
    e = e[e.stem.isin(dados.stem)].copy()
    rel = (e.t_ini + j/2) / e.stem.map(dur)          # posição do centro da janela na sessão
    for trecho, m in [('inteira', rel>=0), ('1a metade', rel<0.5), ('2a metade', rel>=0.5), ('ultimo terco', rel>=2/3)]:
        ee = e[m].reset_index(drop=True)
        for rep in ['sessao_media_dp','sessao_media']:
            X,y,r,s = vl.representacao(ee, rep)
            _, met = vl.validar(X,y,r,s,rep)
            out.append(dict(janela=j, trecho=trecho, rep=rep, jan_por_sessao=round(len(ee)/ee.stem.nunique(),1), auc=round(met['auc_sessao'],3)))
    print(j, 'ok', flush=True)
res=pd.DataFrame(out); res.to_csv(BASE/'saida_varredura_janelas/metade_exploratorio.csv', index=False)
pd.set_option('display.width',200)
print(res.pivot_table(index=['rep','trecho'], columns='janela', values='auc'))
print(res[res.rep=='sessao_media_dp'].pivot_table(index='trecho', columns='janela', values='jan_por_sessao'))
