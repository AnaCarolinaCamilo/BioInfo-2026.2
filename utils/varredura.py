"""Varredura do tamanho da janela: roda os notebooks de classificação com janelas de 1, 2, 5, 10 e 20 s.

Usado por notebooks/03_modelos/varredura_janelas.ipynb. Para cada (notebook, janela), faz uma cópia do
notebook em saida_varredura_janelas/ com os parâmetros trocados, executa num kernel separado e guarda a tabela de
resultado em saida_varredura_janelas/resultados/<notebook>_<janela>s.csv. Execuções já feitas (CSV
existente) são puladas, então dá para parar e continuar.

Quantidade de sinal igual em todos os tamanhos: cada sessão contribui com até 60 s de sinal limpo
(MAX_JANELAS = 60 / janela, janelas espalhadas pela sessão). Assim 1 s usa até 60 janelas por
sessão, 5 s usa 12 (como os notebooks originais de AST, MiniRocket e LSTM) e 20 s usa 3.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import nbformat as nbf
import pandas as pd

SINAL_POR_SESSAO_S = 60
KERNEL = 'bioinfo-venv'

# AST: o espectrograma precisa de >= 16 quadros (tamanho do pedaço do AST). Para janelas curtas,
# a STFT fica mais curta (menos resolução em frequência) e o passo menor.
AST_STFT = {1: (250, 25), 2: (500, 25)}          # janela_s -> (nperseg, passo) em amostras; o resto: (1000, 50)

NOTEBOOKS = {
    'vit_representacoes': {
        'pasta': 'notebooks/02_representacoes',
        'titulo': 'BrainBERT congelado e potência por banda',
        'resultado': 'resultados',
        'params': lambda J: f"""
BAIXAR = False
JANELA_S = {J}
MAX_JANELAS = {SINAL_POR_SESSAO_S // J}
CACHE = DADOS / f'embeddings_{{MODELO}}_{J}s_{{MAX_JANELAS}}jan.pkl'
N_PERMUTACOES = 50
""",
        'patch': lambda J: "",
        'trocas': [],
    },
    'transformer_espectrograma': {
        'pasta': 'notebooks/03_modelos',
        'titulo': 'transformer pequeno (espectrograma)',
        'resultado': 'resultado',
        'params': lambda J: f"""
JANELA_S = {J}
MAX_JANELAS = {SINAL_POR_SESSAO_S // J}
SEMENTES = [0]
N_PERMUTACOES = 0
""",
        'patch': lambda J: "te.JANELA_S = JANELA_S\nte.MAX_JANELAS = MAX_JANELAS\n",
        'trocas': [("f'espectrogramas_tf_{FMAX}hz.npz'", "f'espectrogramas_tf_{FMAX}hz_{JANELA_S}s_{MAX_JANELAS}jan.npz'")],
    },
    'ast_espectrograma': {
        'pasta': 'notebooks/03_modelos',
        'titulo': 'AST (ViT de áudio)',
        'resultado': 'resultado',
        'params': lambda J: f"""
JANELA_S = {J}
MAX_JANELAS = {SINAL_POR_SESSAO_S // J}
""",
        'patch': lambda J: (f"al.JANELA_S = JANELA_S\nal.NPERSEG, al.PASSO = {AST_STFT.get(J, (1000, 50))}\n"),
        'trocas': [("f'espectrogramas_ast_{MAX_JANELAS}jan.npz'", "f'espectrogramas_ast_{JANELA_S}s_{MAX_JANELAS}jan.npz'")],
    },
    'minirocket_riemann': {
        'pasta': 'notebooks/03_modelos',
        'titulo': 'MiniRocket e riemanniano (sinal bruto)',
        'resultado': 'resultado',
        'params': lambda J: f"""
JANELA_S = {J}
MAX_JANELAS = {SINAL_POR_SESSAO_S // J}
""",
        'patch': lambda J: "sb.JANELA_S = JANELA_S\n",
        'trocas': [("f'janelas_brutas_500hz_{MAX_JANELAS}jan.npz'", "f'janelas_brutas_500hz_{JANELA_S}s_{MAX_JANELAS}jan.npz'")],
    },
    'lstm_sinal_bruto': {
        'pasta': 'notebooks/03_modelos',
        'titulo': 'LSTM (sinal bruto)',
        'resultado': 'resultado',
        'params': lambda J: f"""
JANELA_S = {J}
MAX_JANELAS = {SINAL_POR_SESSAO_S // J}
""",
        'patch': lambda J: "sb.JANELA_S = JANELA_S\n",
        'trocas': [("f'janelas_brutas_500hz_{MAX_JANELAS}jan.npz'", "f'janelas_brutas_500hz_{JANELA_S}s_{MAX_JANELAS}jan.npz'")],
    },
}


def pastas(base):
    out = Path(base) / 'saida_varredura_janelas'
    (out / 'resultados').mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    return out


def preparar(base, nome, J, threads=4, extra_params=''):
    """Cópia do notebook `nome` com janela de J s. Devolve (caminho do notebook, caminho do CSV)."""
    cfg = NOTEBOOKS[nome]
    out = pastas(base)
    nb = nbf.read(Path(base) / cfg['pasta'] / f'{nome}.ipynb', as_version=4)
    for c in nb.cells:
        if c.cell_type == 'code':
            c.outputs = []
            c.execution_count = None
    codigo = [i for i, c in enumerate(nb.cells) if c.cell_type == 'code']
    i_par = next(i for i in codigo if 'BASE_DIR' in nb.cells[i].source)
    i_imp = next(i for i in codigo if 'from utils import' in nb.cells[i].source and i != i_par)
    nb.cells[i_par].source += (f"\n\n# --- varredura de janelas (varredura_janelas.ipynb) ---"
                               + cfg['params'](J) + f"THREADS = {threads}\n" + extra_params)
    for i in codigo:
        for a, b in cfg['trocas']:
            nb.cells[i].source = nb.cells[i].source.replace(a, b)
    patch = (f"# --- varredura de janelas: janela de {J} s, até {SINAL_POR_SESSAO_S // J} janelas por sessão ---\n"
             f"import torch\ntorch.set_num_threads({threads})\n" + cfg['patch'](J))
    nb.cells.insert(i_imp + 1, nbf.v4.new_code_cell(patch))
    csv = out / 'resultados' / f'{nome}_{J}s.csv'
    nb.cells.insert(0, nbf.v4.new_markdown_cell(
        f"> **Varredura de janelas:** cópia de `{nome}.ipynb` com **janela de {J} s** (até "
        f"{SINAL_POR_SESSAO_S // J} janelas por sessão = {SINAL_POR_SESSAO_S} s de sinal). "
        f"Gerada e executada por `varredura_janelas.ipynb`."))
    nb.cells.append(nbf.v4.new_code_cell(
        f"# --- varredura de janelas: guarda a tabela de resultado ---\n"
        f"_r = {cfg['resultado']}.copy()\n"
        f"_r.index.name = 'modelo'\n"
        f"_r = _r.reset_index()\n"
        f"_r.insert(0, 'janela_s', {J}); _r.insert(0, 'notebook', '{nome}')\n"
        f"_r.to_csv(r'{csv}', index=False)\n"
        f"print('resultado salvo:', r'{csv}')"))
    caminho = out / f'{nome}_{J}s.ipynb'
    nbf.write(nb, caminho)
    return caminho, csv


def executar(base, caminho, timeout_h=6):
    """Executa o notebook num kernel novo (nbconvert) e salva as saídas nele mesmo. Devolve (ok, segundos)."""
    log = Path(caminho).parent / 'logs' / (Path(caminho).stem + '.log')
    env = dict(os.environ, BIOINFO_BASE_DIR=str(base), PYTHONIOENCODING='utf-8')
    t0 = time.time()
    with open(log, 'w', encoding='utf-8') as f:
        r = subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
                            f'--ExecutePreprocessor.timeout={int(timeout_h * 3600)}',
                            f'--ExecutePreprocessor.kernel_name={KERNEL}', str(caminho)],
                           cwd=str(base), env=env, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode == 0, time.time() - t0


def juntar(base):
    """Todos os CSVs de resultado numa tabela só."""
    arqs = sorted((pastas(base) / 'resultados').glob('*.csv'))
    return pd.concat([pd.read_csv(a) for a in arqs], ignore_index=True) if arqs else pd.DataFrame()
