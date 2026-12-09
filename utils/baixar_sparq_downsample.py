"""Baixa os resultados SPARQ + downsample do Drive e garante que o LFP está sem ruído de 60 Hz.

Uso (a partir da raiz do repositório):
    python utils/baixar_sparq_downsample.py --listar          # o que cada rato tem no Drive
    python utils/baixar_sparq_downsample.py R4                # baixa um rato
    python utils/baixar_sparq_downsample.py ALL               # baixa todos
    python utils/baixar_sparq_downsample.py R4 --com-mat      # inclui as máscaras _clean.mat

No notebook:
    from utils.baixar_sparq_downsample import baixar, preparar_sessoes
    baixar('R4')                 # ou baixar('all'), baixar(['R2', 'R4'])
    sessoes = preparar_sessoes() # verifica 55-65 Hz e aplica o notch quando precisa

A pasta do Drive é pública, então não precisa de rclone nem de login: o script lê a listagem
pública da pasta e baixa arquivo por arquivo. Os arquivos vão para dados_sparq/<rato>/...,
mantendo as subpastas do Drive. Rodar de novo pula o que já foi baixado.

Nem todo rato tem o LFP no Drive. Em dez/2026: R2, R4 e R7 têm _downsample.npy; R3, R5 e R8
só têm a máscara _clean.mat (sem o sinal); R1 só tem imagens, mas o seu downsample é gerado
localmente por limpeza_intan.ipynb em saida_limpeza_intan/R1/. preparar_sessoes() procura nas
duas pastas.
"""
import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

PASTA_PADRAO = '1DvnO0U7aqN1uD4BJerjw3cWHyHiQQNob'   # SPARQ_results (limpeza SPARQ + downsample)
FS_PADRAO    = 1000
BANDA_NOTCH  = (55.0, 65.0)
LIMIAR_LINHA = 3.0     # potência 58-62 Hz / vizinhança (45-55 e 65-75 Hz) acima disto => precisa de notch
SUFIXO_NOTCH = '_notch.npy'


# ----------------------------------------------------------------------------- caminhos

def base_dir():
    """BIOINFO_BASE_DIR, ou a raiz do repositório (pasta acima de utils/)."""
    base = os.environ.get('BIOINFO_BASE_DIR')
    return Path(base) if base else Path(__file__).resolve().parent.parent


def destino_padrao():
    return base_dir() / 'dados_sparq'


def id_da_pasta(link):
    link = link.strip()
    m = re.search(r'/folders/([\w-]+)', link) or re.search(r'[?&]id=([\w-]+)', link)
    return m.group(1) if m else link


# ----------------------------------------------------------------------------- Drive

def _sessao():
    import requests
    s = requests.Session()
    s.headers['User-Agent'] = 'bioinfo-downloader'
    return s


def _listar_pasta(sessao, pasta_id):
    """Itens de uma pasta pública: [(nome, 'd'|'f', id)]."""
    r = sessao.get('https://drive.google.com/embeddedfolderview', params={'id': pasta_id}, timeout=60)
    r.raise_for_status()
    itens = []
    for m in re.finditer(r'<a href="([^"]*)"[^>]*>.*?class="flip-entry-title">([^<]*)<', r.text, re.S):
        href, nome = m.group(1), html.unescape(m.group(2)).strip()
        d = re.search(r'/folders/([\w-]+)', href)
        f = re.search(r'/file/d/([\w-]+)', href)
        if d:
            itens.append((nome, 'd', d.group(1)))
        elif f:
            itens.append((nome, 'f', f.group(1)))
    return itens


def listar_drive(pasta=PASTA_PADRAO, ratos=None):
    """Árvore de arquivos da pasta: {rato: [(caminho_relativo, id), ...]}."""
    sessao = _sessao()
    raiz = _listar_pasta(sessao, id_da_pasta(pasta))
    pastas_ratos = {n: i for n, t, i in raiz if t == 'd' and re.fullmatch(r'R\d+', n)}
    if ratos is not None:
        pastas_ratos = {r: pastas_ratos[r] for r in ratos if r in pastas_ratos}

    def andar(pid, rel):
        out = []
        for nome, tipo, iid in _listar_pasta(sessao, pid):
            if tipo == 'd':
                out += andar(iid, f'{rel}/{nome}')
            else:
                out.append((f'{rel}/{nome}', iid))
        return out

    return {r: andar(pid, r) for r, pid in sorted(pastas_ratos.items(), key=lambda kv: int(kv[0][1:]))}


def _normalizar_ratos(ratos, disponiveis):
    if ratos is None or (isinstance(ratos, str) and ratos.lower() == 'all'):
        return list(disponiveis)
    if isinstance(ratos, str):
        ratos = [ratos]
    ratos = [r.upper() for r in ratos]
    if ratos == ['ALL']:
        return list(disponiveis)
    faltando = [r for r in ratos if r not in disponiveis]
    if faltando:
        raise ValueError(f"Rato(s) não encontrado(s) no Drive: {', '.join(faltando)}. "
                         f"Disponíveis: {', '.join(disponiveis)}")
    return ratos


def _baixar_arquivo(sessao, file_id, alvo):
    alvo.parent.mkdir(parents=True, exist_ok=True)
    tmp = alvo.with_suffix(alvo.suffix + '.part')
    with sessao.get('https://drive.usercontent.google.com/download',
                    params={'id': file_id, 'export': 'download', 'confirm': 't'},
                    stream=True, timeout=600) as r:
        r.raise_for_status()
        if 'text/html' in r.headers.get('content-type', ''):
            raise RuntimeError('o Drive devolveu uma página HTML (limite de downloads ou arquivo sem acesso)')
        with open(tmp, 'wb') as f:
            for bloco in r.iter_content(1 << 20):
                f.write(bloco)
    tmp.replace(alvo)


def _arquivo_ok(caminho):
    """Confere se um arquivo baixado é legível (evita pular arquivos truncados)."""
    if not caminho.exists() or caminho.stat().st_size == 0:
        return False
    try:
        if caminho.suffix == '.npy':
            np.load(caminho, mmap_mode='r')
        elif caminho.suffix == '.json':
            json.loads(caminho.read_text(encoding='utf-8'))
    except Exception:
        return False
    return True


def baixar(ratos='all', destino=None, pasta=PASTA_PADRAO, com_mat=False, com_imagens=False,
           dry_run=False, verbose=True):
    """Baixa o downsample (.npy + .json) de um rato, de uma lista ou de todos ('all').

    Devolve um resumo por rato: {rato: {'baixados', 'existentes', 'sem_downsample', 'falhas'}}.
    """
    destino = Path(destino) if destino else destino_padrao()
    raiz = _listar_pasta(_sessao(), id_da_pasta(pasta))
    disponiveis = sorted((n for n, t, _ in raiz if t == 'd' and re.fullmatch(r'R\d+', n)), key=lambda n: int(n[1:]))
    pedidos = _normalizar_ratos(ratos, disponiveis)
    arvore = listar_drive(pasta, pedidos)          # só percorre as pastas dos ratos pedidos
    exts = {'.npy', '.json'} | ({'.mat'} if com_mat else set()) | ({'.png'} if com_imagens else set())

    sessao = _sessao()
    resumo = {}
    for rato in pedidos:
        arquivos = [(rel, i) for rel, i in arvore[rato] if Path(rel).suffix.lower() in exts]
        n_npy = sum(rel.endswith('_downsample.npy') for rel, _ in arquivos)
        info = {'baixados': 0, 'existentes': 0, 'sem_downsample': n_npy == 0, 'falhas': []}
        if verbose:
            aviso = '  (sem _downsample.npy no Drive)' if n_npy == 0 else ''
            print(f'=== {rato}: {n_npy} sessões com downsample, {len(arquivos)} arquivos{aviso}')
        for rel, fid in arquivos:
            alvo = destino / rel
            if _arquivo_ok(alvo):
                info['existentes'] += 1
                continue
            if dry_run:
                print('   baixaria', rel)
                continue
            try:
                _baixar_arquivo(sessao, fid, alvo)
                info['baixados'] += 1
                if verbose:
                    print('   ok', rel)
            except Exception as e:     # segue para os próximos e reporta no fim
                info['falhas'].append((rel, str(e)))
                print('   FALHOU', rel, '-', e)
        resumo[rato] = info
    return resumo


# ----------------------------------------------------------------------------- ruído de linha

def razao_linha(x, fs=FS_PADRAO, max_amostras=300_000):
    """Potência média em 58-62 Hz dividida pela vizinhança (45-55 e 65-75 Hz), por canal.

    Ignora canais zerados (NaN na saída). Valores perto de 1 = sem pico de linha;
    o downsample já filtrado fica em ~0,01 porque o notch cava a banda inteira.
    """
    from scipy.signal import welch
    x = np.asarray(x[:, :max_amostras], dtype=np.float64)
    x = np.where(np.isfinite(x), x, 0.0)
    f, p = welch(x, fs=fs, nperseg=min(4096, x.shape[1]))
    linha = (f >= 58) & (f <= 62)
    viz = ((f >= 45) & (f < 55)) | ((f > 65) & (f <= 75))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = p[:, linha].mean(1) / p[:, viz].mean(1)
    r[np.abs(x).sum(1) == 0] = np.nan
    return r


def aplicar_notch(x, fs=FS_PADRAO, banda=BANDA_NOTCH, ordem=4):
    """Rejeita-faixa Butterworth de fase zero. NaN (ruído do SPARQ) é preservado."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(ordem, banda, btype='bandstop', fs=fs, output='sos')
    nan = ~np.isfinite(x)
    y = sosfiltfilt(sos, np.where(nan, 0.0, x).astype(np.float64), axis=1).astype(np.float32)
    y[nan] = np.nan
    return y


def verificar_e_limpar(npy, limiar=LIMIAR_LINHA, sobrescrever=False):
    """Verifica o 60 Hz de uma sessão e, se precisar, salva <stem>_notch.npy ao lado.

    Devolve um dicionário com o caminho do sinal a usar e o diagnóstico.
    """
    npy = Path(npy)
    meta_path = npy.with_suffix('.json')
    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
    fs = int(meta.get('fs', FS_PADRAO))
    corrigido = npy.with_name(npy.stem + SUFIXO_NOTCH)

    x = np.load(npy)
    r_antes = razao_linha(x, fs)
    precisa = bool(np.nanmax(r_antes, initial=0) > limiar)
    r_depois = r_antes
    if precisa:
        if sobrescrever or not corrigido.exists():
            y = aplicar_notch(x, fs)
            np.save(corrigido, y)
        else:
            y = np.load(corrigido)
        r_depois = razao_linha(y, fs)
    return {
        'npy': npy, 'sinal': corrigido if precisa else npy, 'fs': fs, 'meta': meta,
        'razao_60hz_antes': float(np.nanmax(r_antes, initial=np.nan)),
        'razao_60hz_depois': float(np.nanmax(r_depois, initial=np.nan)),
        'notch_aplicado': precisa,
    }


# ----------------------------------------------------------------------------- sessões

def _condicao(npy, meta):
    """Condição pela pasta (NOR/25/50/75), com o JSON como reserva."""
    for parte in reversed(npy.parts[:-1]):
        if parte.upper() in {'NOR', '25', '50', '75'}:
            return parte.upper()
    c = str(meta.get('condicao', '')).upper()
    return {'0.25': '25', '0.5': '50', '0.75': '75'}.get(c, c)


def _trial(npy, meta):
    t = str(meta.get('trial', '')).upper()
    if re.fullmatch(r'T\d', t):
        return t
    m = re.search(r'T([1-4])(?:_|$)', npy.stem.upper().replace('_DOWNSAMPLE', ''))
    return f'T{m.group(1)}' if m else ''


def encontrar_sessoes(pastas=None, ratos='all'):
    """Todos os *_downsample.npy em dados_sparq/ e saida_limpeza_intan/ (sem duplicar sessões)."""
    pastas = pastas or [destino_padrao(), base_dir() / 'saida_limpeza_intan']
    vistos, out = set(), []
    for pasta in pastas:
        for npy in sorted(Path(pasta).rglob('*_downsample.npy')):
            rato = npy.relative_to(pasta).parts[0].upper()
            if ratos != 'all' and rato not in ({ratos.upper()} if isinstance(ratos, str) else {r.upper() for r in ratos}):
                continue
            if npy.stem in vistos:
                continue
            vistos.add(npy.stem)
            out.append((rato, npy))
    return out


def preparar_sessoes(ratos='all', pastas=None, limiar=LIMIAR_LINHA, sobrescrever=False, verbose=True):
    """Lista as sessões locais, verifica 55-65 Hz e aplica o notch onde precisa. Devolve um DataFrame."""
    import pandas as pd
    linhas = []
    for rato, npy in encontrar_sessoes(pastas, ratos):
        d = verificar_e_limpar(npy, limiar, sobrescrever)
        meta = d.pop('meta')
        canais = meta.get('canais_ativos') or []
        linhas.append({
            'rato': rato, 'condicao': _condicao(npy, meta), 'trial': _trial(npy, meta),
            'stem': npy.stem.replace('_downsample', ''),
            'duracao_s': meta.get('duracao_s'), 'frac_ruido': meta.get('frac_ruido'),
            'canais_ativos': canais, 'n_canais': len(canais), **d,
        })
    df = pd.DataFrame(linhas)
    if verbose and len(df):
        n = int(df['notch_aplicado'].sum())
        print(f'{len(df)} sessões; notch 55-65 Hz aplicado agora em {n} (limiar: razão 60 Hz > {limiar}).')
    return df


# ----------------------------------------------------------------------------- CLI

def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('ratos', nargs='*', help='ratos (ex.: R4 R7) ou ALL')
    p.add_argument('--pasta', default=os.environ.get('BIOINFO_SPARQ_PASTA', PASTA_PADRAO),
                   help='link ou ID da pasta SPARQ_results no Drive')
    p.add_argument('--destino', type=Path, default=destino_padrao())
    p.add_argument('--listar', action='store_true', help='mostra o que cada rato tem no Drive')
    p.add_argument('--com-mat', action='store_true', help='inclui as máscaras _clean.mat')
    p.add_argument('--com-imagens', action='store_true', help='inclui as figuras .png')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--sem-notch', action='store_true', help='só baixa, sem verificar 55-65 Hz')
    a = p.parse_args()

    if a.listar or not a.ratos:
        for rato, arqs in listar_drive(a.pasta).items():
            n = {e: sum(r.endswith(e) for r, _ in arqs) for e in ('_downsample.npy', '.mat', '.png')}
            print(f"{rato}: {n['_downsample.npy']} downsample, {n['.mat']} .mat, {n['.png']} .png")
        if not a.ratos:
            print('\nInforme os ratos a baixar, ex.: python utils/baixar_sparq_downsample.py R4 (ou ALL)')
        return

    pedidos = 'all' if [r.upper() for r in a.ratos] == ['ALL'] else a.ratos
    resumo = baixar(pedidos, a.destino, a.pasta, a.com_mat, a.com_imagens, a.dry_run)
    falhas = [f for r in resumo.values() for f in r['falhas']]
    if not a.dry_run and not a.sem_notch:
        df = preparar_sessoes(list(resumo), pastas=[a.destino])
        if len(df):
            print(df[['rato', 'condicao', 'trial', 'razao_60hz_antes', 'notch_aplicado']].to_string(index=False))
    if falhas:
        sys.exit(f'{len(falhas)} arquivo(s) falharam. Rode de novo para completar.')


if __name__ == '__main__':
    main()
