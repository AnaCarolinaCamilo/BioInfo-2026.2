"""Quais canais estavam ligados em cada gravação Intan (.int), lendo só o necessário do Drive.

O .int começa com um cabeçalho de 67 bytes: 3 de versão e 64 flags, uma por canal
(1 = gravado). Depois vêm registros de (n_canais float32 + 1 byte digital) a 25 kHz.
Como o Drive aceita downloads parciais (HTTP Range), dá para ler o cabeçalho e os
primeiros segundos de sinal sem baixar o arquivo inteiro.

Usado por canais_desligados.ipynb.
"""
import html
import re

import numpy as np
import pandas as pd

PASTA_BRUTO = '1-5FCUo-BOvnJ_217twbcyIjEVflm2NQu'   # pasta dos ratos (.int) no Drive
FS_INT = 25000
TAM_CABECALHO = 67
N_CANAIS = 16
URL = 'https://drive.usercontent.google.com/download'


def _sessao():
    import requests
    s = requests.Session()
    s.headers['User-Agent'] = 'bioinfo-canais'
    return s


def _listar_pasta(sessao, pasta_id):
    """Itens de uma pasta pública do Drive: [(nome, 'd' pasta | 'f' arquivo, id)]."""
    r = sessao.get('https://drive.google.com/embeddedfolderview', params={'id': pasta_id}, timeout=60)
    r.raise_for_status()
    itens = []
    for m in re.finditer(r'<a href="([^"]*)"[^>]*>.*?class="flip-entry-title">([^<]*)<', r.text, re.S):
        href, nome = m.group(1), html.unescape(m.group(2)).strip()
        d = re.search(r'/folders/([\w-]+)', href)
        f = re.search(r'/file/d/([\w-]+)', href)
        if d or f:
            itens.append((nome, 'd' if d else 'f', (d or f).group(1)))
    return itens


def listar_drive(pasta, ratos):
    """{rato: [(caminho_relativo, id_do_arquivo), ...]} percorrendo as subpastas de cada rato."""
    sessao = _sessao()

    def andar(pid, rel):
        out = []
        for nome, tipo, iid in _listar_pasta(sessao, pid):
            out += andar(iid, f'{rel}/{nome}') if tipo == 'd' else [(f'{rel}/{nome}', iid)]
        return out

    raiz = {n: i for n, t, i in _listar_pasta(sessao, pasta) if t == 'd'}
    faltando = [r for r in ratos if r not in raiz]
    if faltando:
        raise ValueError(f"Rato(s) não encontrado(s) no Drive: {faltando}. Disponíveis: {sorted(raiz)}")
    return {r: andar(raiz[r], r) for r in ratos}


def _baixar_trecho(sessao, file_id, inicio, fim):
    r = sessao.get(URL, params={'id': file_id, 'export': 'download', 'confirm': 't'},
                   headers={'Range': f'bytes={inicio}-{fim}'}, timeout=120)
    r.raise_for_status()
    return r.content, r.headers.get('content-range', '')


def chave_sessao(nome, rato=None):
    """(rato, condicao, trial, extra) a partir de nomes como R4D25T2, R4D50NORT4_..., R3D75DIA2ST1_...

    condicao: NOR, 25, 50 ou 75; trial: T1..T4 ou A1..A4; extra: DIA2 quando houver.
    """
    s = nome.upper().split('_')[0]
    rato = rato or (re.match(r'R\d+', s).group(0) if re.match(r'R\d+', s) else '')
    m = re.search(r'D(25|50|75)', s)
    cond = m.group(1) if m else ('NOR' if 'NOR' in s else '')
    t = re.search(r'S?([TA])([1-4])$', s)
    trial = f'{t.group(1)}{t.group(2)}' if t else ''
    extra = 'DIA2' if 'DIA2' in s else ''
    return rato, cond, trial, extra


def listar_int(ratos, pasta=PASTA_BRUTO, so_sessoes=True):
    """Arquivos .int dos ratos no Drive. Com so_sessoes, só treinos (A) e testes (T)."""
    linhas = []
    for rato, arquivos in listar_drive(pasta, ratos).items():
        for caminho, fid in arquivos:
            if not caminho.lower().endswith('.int'):
                continue
            nome = caminho.split('/')[-1][:-4]
            _, cond, trial, extra = chave_sessao(nome, rato)
            if so_sessoes and not (cond and trial):
                continue
            linhas.append({'rato': rato, 'condicao': cond, 'trial': trial, 'extra': extra,
                           'arquivo': nome, 'caminho': caminho, 'id': fid})
    return pd.DataFrame(linhas)


def ler_cabecalhos(arquivos, progresso=True):
    """Para cada .int, lê os 67 bytes do cabeçalho: canais ligados, desligados e duração."""
    sessao = _sessao()
    it = arquivos.iterrows()
    if progresso:
        from tqdm.auto import tqdm
        it = tqdm(it, total=len(arquivos), desc='cabeçalhos')
    out = []
    for _, a in it:
        cab, faixa = _baixar_trecho(sessao, a['id'], 0, TAM_CABECALHO - 1)
        cab = np.frombuffer(cab[:TAM_CABECALHO], np.uint8)
        ligados = [int(c) + 1 for c in np.nonzero(cab[3:67])[0]]
        tamanho = int(faixa.split('/')[-1]) if '/' in faixa else np.nan
        dur = (tamanho - TAM_CABECALHO) / (len(ligados) * 4 + 1) / FS_INT if ligados else np.nan
        out.append({**a.to_dict(), 'versao_ok': bool(cab[0] == 128),
                    'ligados': ligados, 'desligados': [c for c in range(1, N_CANAIS + 1) if c not in ligados],
                    'n_ligados': len(ligados), 'duracao_s': round(dur, 1), 'tamanho_mb': round(tamanho / 1e6, 1)})
    return pd.DataFrame(out)


def ler_inicio(file_id, ligados, segundos=10, fs_saida=1000):
    """Primeiros `segundos` de sinal de um .int, a fs_saida, como [16, amostras] (desligado = NaN)."""
    from scipy.signal import decimate
    n = len(ligados)
    tam_reg = n * 4 + 1
    n_reg = int(segundos * FS_INT)
    dados, _ = _baixar_trecho(_sessao(), file_id, TAM_CABECALHO, TAM_CABECALHO + n_reg * tam_reg - 1)
    n_reg = len(dados) // tam_reg
    reg = np.frombuffer(dados[:n_reg * tam_reg], dtype=np.dtype([('amps', '<f4', (n,)), ('aux', 'u1')]))
    amps = reg['amps'].T.astype(np.float64)
    q = FS_INT // fs_saida                     # 25: decima em dois passos (5 x 5) para estabilidade
    y = decimate(decimate(amps, 5, axis=1, zero_phase=True), q // 5, axis=1, zero_phase=True)
    x = np.full((N_CANAIS, y.shape[1]), np.nan, dtype=np.float32)
    for k, c in enumerate(ligados):
        if c <= N_CANAIS:
            x[c - 1] = y[k]
    return x
