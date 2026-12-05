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


def listar_drive(pasta, ratos='all'):
    """{rato: [(caminho_relativo, id_do_arquivo), ...]} percorrendo as subpastas de cada rato.

    ratos: 'all' (todas as pastas R<n>) ou lista, ex.: ['R3', 'R4'].
    """
    sessao = _sessao()

    def andar(pid, rel):
        out = []
        for nome, tipo, iid in _listar_pasta(sessao, pid):
            out += andar(iid, f'{rel}/{nome}') if tipo == 'd' else [(f'{rel}/{nome}', iid)]
        return out

    raiz = {n: i for n, t, i in _listar_pasta(sessao, pasta) if t == 'd' and re.fullmatch(r'R\d+', n)}
    if isinstance(ratos, str):
        ratos = sorted(raiz, key=lambda n: int(n[1:])) if ratos.lower() == 'all' else [ratos]
    ratos = [r.upper() for r in ratos]
    faltando = [r for r in ratos if r not in raiz]
    if faltando:
        raise ValueError(f"Rato(s) não encontrado(s) no Drive: {faltando}. Disponíveis: {sorted(raiz)}")
    return {r: andar(raiz[r], r) for r in ratos}


def _baixar_trecho(sessao, file_id, inicio, fim):
    r = sessao.get(URL, params={'id': file_id, 'export': 'download', 'confirm': 't'},
                   headers={'Range': f'bytes={inicio}-{fim}'}, timeout=120)
    r.raise_for_status()
    return r.content, r.headers.get('content-range', '')


def chave_sessao(nome, rato=None, pasta=''):
    """(rato, condicao, trial, extra) a partir do nome do arquivo e, se dada, da pasta.

    Aceita os vários padrões de nome do experimento: R4D25T2, R4D50NORT4_..., R3D75DIA2ST1_...,
    R8D25ST1_..., R2D25%T1_..., 'r1 25% t1_...', norT1_... (condição pela pasta '25% registros').
    condicao: NOR, 25, 50 ou 75; trial: T1..T4 (teste) ou A1..A4 (treino); extra: DIA2 quando houver.
    """
    base = re.split(r'_\d{6}', nome)[0].upper().replace(' ', '').replace('%', '')
    pasta = pasta.upper()
    if rato is None:
        m = re.match(r'R\d+', nome.upper())
        rato = m.group(0) if m else ''
    m = (re.search(r'D(25|50|75)', base) or re.search(r'(25|50|75)\s*%', nome)
         or re.search(r'(25|50|75)\s*%', pasta) or re.search(r'(?:^|/)D(25|50|75)', pasta))
    cond = m.group(1) if m else ('NOR' if 'NOR' in base or 'NOR' in pasta else '')
    t = re.search(r'S?([TA])([1-4])$', base)
    nao_sessao = re.search(r'SONO|PART|MOD|PRE|POS|CAIXA|SIGNAL', base)   # sono, modelagem, partes de arquivo
    trial = f'{t.group(1)}{t.group(2)}' if t and not nao_sessao else ''
    extra = 'DIA2' if 'DIA2' in base else ''
    return rato, cond, trial, extra


def listar_int(ratos='all', pasta=PASTA_BRUTO, so_sessoes=True):
    """Arquivos .int dos ratos no Drive. Com so_sessoes, só treinos (A) e testes (T)."""
    linhas = []
    for rato, arquivos in listar_drive(pasta, ratos).items():
        for caminho, fid in arquivos:
            if not caminho.lower().endswith('.int'):
                continue
            nome = caminho.split('/')[-1][:-4]
            _, cond, trial, extra = chave_sessao(nome, rato, caminho.rsplit('/', 1)[0])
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


# ----------------------------------------------------------------------------- .mat -> 16 canais

def nome_mat(rato, condicao, trial):
    """Nome do .mat de LFP da sessão, no padrão de comparacao_preproc: R4D25T2, R4NORT3..."""
    return f"{rato}{'NOR' if condicao == 'NOR' else 'D' + str(condicao)}{trial}"


def mapa_mat(cabecalhos):
    """Uma linha por .int de teste: em qual linha do .mat está cada canal físico (vazio = desligado).

    As linhas do .mat seguem a ordem crescente dos canais ligados no cabeçalho do .int,
    que é a ordem em que read_intan_data devolve os canais.
    """
    t = cabecalhos[cabecalhos['trial'].str.startswith('T')].copy()
    t['nome_mat'] = [nome_mat(r, c, tr) for r, c, tr in zip(t['rato'], t['condicao'], t['trial'])]
    chave = ['rato', 'condicao', 'trial', 'extra']
    t['_ordem'] = range(len(t))
    # sessão com mais de um .int: o mais longo é o da sessão (os curtos são gravações reiniciadas)
    t['principal'] = t.groupby(chave)['duracao_s'].transform('max').eq(t['duracao_s'])
    t.loc[t.duplicated(chave + ['arquivo', 'duracao_s']), 'principal'] = False   # cópia idêntica no Drive
    obs = []
    for _, r in t.iterrows():
        o = []
        if (t[chave].eq(r[chave]).all(axis=1)).sum() > 1:
            o.append('principal da sessão' if r['principal'] else 'arquivo extra da sessão (curto ou cópia)')
        if (t['nome_mat'].eq(r['nome_mat']) & t['principal']).sum() > 1 and r['principal']:
            o.append('mesmo nome_mat em dias diferentes (DIA2): confira o nº de linhas do .mat')
        obs.append('; '.join(o))
    t['obs'] = obs
    for c in range(1, N_CANAIS + 1):
        t[f'ch{c:02d}'] = [pd.NA if c not in lig else lig.index(c) + 1 for lig in t['ligados']]
        t[f'ch{c:02d}'] = t[f'ch{c:02d}'].astype('Int64')
    colunas = (['nome_mat', 'rato', 'condicao', 'trial', 'extra', 'arquivo', 'n_ligados', 'principal', 'obs']
               + [f'ch{c:02d}' for c in range(1, N_CANAIS + 1)])
    return t.sort_values('_ordem')[colunas].rename(columns={'arquivo': 'arquivo_int', 'n_ligados': 'linhas_mat'})


def mat_para_16(lfp, linha_por_canal):
    """Matriz do .mat [linhas, amostras] -> [16, amostras], canal N na linha N-1, desligado = NaN.

    linha_por_canal: {canal: linha_do_mat (1-based)} ou a linha do CSV de mapa (colunas ch01..ch16).
    """
    lfp = np.asarray(lfp, dtype=np.float32)
    if isinstance(linha_por_canal, pd.Series):
        linha_por_canal = {c: linha_por_canal[f'ch{c:02d}'] for c in range(1, N_CANAIS + 1)}
    linhas = {c: int(l) for c, l in linha_por_canal.items() if pd.notna(l)}
    if lfp.shape[0] != len(linhas) and lfp.shape[1] == len(linhas):   # .mat salvo como [amostras, canais]
        lfp = lfp.T
    if len(linhas) != lfp.shape[0]:
        raise ValueError(f'o .mat tem {lfp.shape[0]} linhas, mas o mapa tem {len(linhas)} canais ligados: '
                         'confira se é o .int certo (ex.: DIA2).')
    x = np.full((N_CANAIS, lfp.shape[1]), np.nan, dtype=np.float32)
    for c, l in linhas.items():
        x[c - 1] = lfp[l - 1]
    return x


def carregar_mat_16(caminho_mat, mapa, variavel='LFP'):
    """Lê um .mat de LFP e devolve [16, amostras] usando o CSV de mapa (DataFrame).

    Procura pelo nome do arquivo (R4D25T2.mat -> nome_mat R4D25T2); se houver mais de um
    .int com esse nome, usa o que tem o mesmo número de canais que o .mat.
    """
    import scipy.io as sio
    from pathlib import Path
    lfp = sio.loadmat(caminho_mat, variable_names=[variavel])[variavel]
    n = min(lfp.shape)
    nome = Path(caminho_mat).stem
    cands = mapa[(mapa['nome_mat'] == nome) & mapa['principal']]
    cands = cands[cands['linhas_mat'] == n] if len(cands) > 1 else cands
    if len(cands) != 1:
        raise ValueError(f'{nome}: {len(cands)} candidatos no mapa com {n} canais')
    return mat_para_16(lfp, cands.iloc[0])
