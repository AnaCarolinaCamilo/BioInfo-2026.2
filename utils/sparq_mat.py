"""LFP limpo pelo SPARQ a partir dos .mat da pasta dados_processado_mat do Drive.

A pasta pública (https://drive.google.com/drive/folders/191MHkwtB6SmccM1h6Z_8rZqeNzqOhdgH) tem, por
sessão:

    <rato>/<cond>_lfp/<sessao>.mat                                  LFP a 1 kHz, só os canais ligados
    <rato>/<cond>_lfp/SPARQ_results/<sessao>/<sessao>_clean.mat     máscara de ruído do SPARQ
    _sparq_faltando/...                                             sessões que o SPARQ rodou depois

O .mat (MATLAB v5) guarda LFP [linhas, amostras] float32, fs, duration_s e os tempos do vídeo. A
_clean.mat (v7.3/HDF5) guarda SPARQ_result/noiseMask [amostras, 1], 1 = ruído.

As linhas do .mat são só os canais ligados. dados/saida_canais/mapa_canais_mat.csv diz qual canal (1..16)
é cada linha (coluna chNN = nº da linha; vazio = desligado). Aqui o sinal vira o formato fixo
[16, amostras] usado por vit_lfp: canal N na linha N-1, desligado = NaN, ruído do SPARQ = NaN.

Uso:
    from utils import sparq_mat as sm
    sm.baixar()                                   # só as sessões de teste (T1..T4), .mat + _clean.mat
    sessoes = sm.preparar_sessoes(mapa_csv, testes_csv)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from utils import baixar_sparq_downsample as bsd

PASTA_MAT = '191MHkwtB6SmccM1h6Z_8rZqeNzqOhdgH'   # dados_processado_mat (LFP .mat + SPARQ_results)
N_CANAIS = 16
_COND = {'NOR': 'NOR', 'D25': '25', 'D50': '50', 'D75': '75'}
_PADRAO = re.compile(r'(R\d+)(NOR|D25|D50|D75)T([1-4])$')


def destino_padrao():
    return bsd.base_dir() / 'dados_sparq_mat'


def identificar(stem):
    """'R3D75T1' -> ('R3', '75', 'T1'); None se não for sessão de teste."""
    m = _PADRAO.match(stem)
    return (m.group(1), _COND[m.group(2)], f'T{m.group(3)}') if m else None


# ----------------------------------------------------------------------------- Drive

def listar(pasta=PASTA_MAT):
    """[(caminho relativo, id)] de todos os arquivos da pasta pública (recursivo)."""
    s = bsd._sessao()

    def andar(pid, rel):
        out = []
        for nome, tipo, fid in bsd._listar_pasta(s, pid):
            out += andar(fid, f'{rel}{nome}/') if tipo == 'd' else [(f'{rel}{nome}', fid)]
        return out
    return andar(pasta, '')


def baixar(destino=None, pasta=PASTA_MAT, ratos='all', paralelo=8, verbose=True):
    """Baixa .mat + _clean.mat de todas as sessões de teste (T1..T4). Pula o que já existe."""
    from concurrent.futures import ThreadPoolExecutor
    destino = Path(destino or destino_padrao())
    quer = None if ratos == 'all' else {r.upper() for r in ([ratos] if isinstance(ratos, str) else ratos)}
    arqs = []
    for rel, fid in listar(pasta):
        nome = rel.split('/')[-1]
        if not nome.endswith('.mat'):
            continue
        k = identificar(nome[:-len('_clean.mat')] if nome.endswith('_clean.mat') else nome[:-4])
        if k and (quer is None or k[0] in quer):
            arqs.append((rel, fid))
    falta = [(r, f) for r, f in arqs if not ((destino / r).exists() and (destino / r).stat().st_size > 0)]

    def um(rf):
        rel, fid = rf
        for _ in range(3):
            try:
                bsd._baixar_arquivo(bsd._sessao(), fid, destino / rel)
                return None
            except Exception as e:                      # noqa: BLE001 - tenta de novo
                erro = f'{rel}: {e}'
        return erro
    with ThreadPoolExecutor(paralelo) as ex:
        erros = [e for e in ex.map(um, falta) if e]
    if verbose:
        print(f'{len(arqs)} arquivos de teste no Drive: {len(arqs) - len(falta)} já estavam aqui, '
              f'{len(falta) - len(erros)} baixados agora' + (f', {len(erros)} com erro' if erros else '') + '.')
        for e in erros:
            print('  ERRO', e)
    return erros


# ----------------------------------------------------------------------------- leitura

def ler_lfp(caminho):
    """(LFP [linhas, amostras] float32, fs, duracao_s) do .mat do Drive."""
    import scipy.io as sio
    m = sio.loadmat(caminho, squeeze_me=True, variable_names=['LFP', 'fs', 'duration_s'])
    x, fs = np.asarray(m['LFP'], np.float32), float(m['fs'])
    return x, fs, float(m['duration_s']) if 'duration_s' in m else x.shape[1] / fs   # 2 .mat não têm duration_s


def ler_mascara(caminho):
    """noiseMask do SPARQ como bool [amostras] (True = ruído)."""
    import h5py
    with h5py.File(caminho, 'r') as f:
        return np.asarray(f['SPARQ_result/noiseMask'][()]).ravel().astype(bool)


def encontrar(pasta=None):
    """Uma linha por sessão de teste local: .mat e a sua _clean.mat.

    Se a sessão aparece duas vezes (pasta do rato e _sparq_faltando), fica a que tem máscara;
    havendo as duas, a da pasta do rato.
    """
    pasta = Path(pasta or destino_padrao())
    mascaras = {p.name[:-len('_clean.mat')]: p for p in pasta.rglob('*_clean.mat')}
    linhas = []
    for mat in sorted(pasta.rglob('*.mat')):
        if mat.name.endswith('_clean.mat') or not identificar(mat.stem):
            continue
        rato, cond, trial = identificar(mat.stem)
        clean = mat.parent / 'SPARQ_results' / mat.stem / f'{mat.stem}_clean.mat'
        if not clean.exists():
            clean = mascaras.get(mat.stem)
        linhas.append({'rato': rato, 'condicao': cond, 'trial': trial, 'stem': mat.stem, 'mat': mat,
                       'mascara': clean, 'faltando': '_sparq_faltando' in mat.parts})
    df = pd.DataFrame(linhas)
    if df.empty:
        return df
    df = df.sort_values(['stem', 'faltando']).assign(tem=lambda d: d.mascara.notna())
    df = df.sort_values(['stem', 'tem', 'faltando'], ascending=[True, False, True])
    return df.drop_duplicates('stem').drop(columns='tem').reset_index(drop=True)


def linha_do_mapa(mapa, stem, n_linhas, duracao_s, testes=None):
    """Linha principal do mapa de canais para este .mat.

    Quando o mesmo nome aparece em dois dias (R3D75T1/T2: dia 1 e DIA2), escolhe pelo nº de linhas
    do .mat e, se ainda empatar, pela duração mais próxima à do .int (canais_testes.csv).
    """
    c = mapa[(mapa['nome_mat'] == stem) & mapa['principal'].astype(bool)]
    if len(c) > 1:
        c = c[c['linhas_mat'] == n_linhas] if (c['linhas_mat'] == n_linhas).any() else c
    if len(c) > 1 and testes is not None:
        dur = c['arquivo_int'].map(testes.drop_duplicates('arquivo').set_index('arquivo')['duracao_s'])
        c = c.loc[[(dur - duracao_s).abs().idxmin()]]
    return None if c.empty else c.iloc[0]


def montar_16(lfp, linha_mapa, ruido=None):
    """[16, amostras]: canal N na linha N-1 (pela coluna chNN do mapa), desligado e ruído = NaN."""
    x = np.full((N_CANAIS, lfp.shape[1]), np.nan, np.float32)
    for c in range(1, N_CANAIS + 1):
        r = linha_mapa[f'ch{c:02d}']
        if pd.notna(r):
            x[c - 1] = lfp[int(r) - 1]
    if ruido is not None:
        n = min(len(ruido), x.shape[1])
        x[:, :n][:, ruido[:n]] = np.nan
    return x


def preparar_sessoes(mapa_csv, testes_csv=None, pasta=None, limiar=bsd.LIMIAR_LINHA,
                     refazer=False, verbose=True):
    """Lê cada sessão de teste, monta o formato de 16 canais, aplica a máscara SPARQ e confere 60 Hz.

    Salva o resultado em <pasta>/sinal16/<rato>/<stem>.npy (e <stem>_notch.npy se precisar de
    notch) para os passos seguintes lerem rápido. Devolve um DataFrame no mesmo formato de
    baixar_sparq_downsample.preparar_sessoes: rato, condicao, trial, stem, duracao_s, n_canais,
    frac_ruido, canais_ativos, sinal, ..., mais ligados, arquivo_int, mat, mascara.
    """
    pasta = Path(pasta or destino_padrao())
    mapa = pd.read_csv(mapa_csv, sep=';', encoding='utf-8-sig')
    testes = pd.read_csv(testes_csv, sep=';', encoding='utf-8-sig') if testes_csv else None
    linhas = []
    for _, s in encontrar(pasta).iterrows():
        lfp, fs, dur = ler_lfp(s['mat'])
        m = linha_do_mapa(mapa, s['stem'], lfp.shape[0], dur, testes)
        if m is None or int(m['linhas_mat']) != lfp.shape[0]:
            raise ValueError(f"{s['stem']}: .mat tem {lfp.shape[0]} linhas, mapa diz "
                             f"{None if m is None else m['linhas_mat']}")
        ruido = ler_mascara(s['mascara']) if s['mascara'] is not None else None
        if ruido is not None and len(ruido) != lfp.shape[1]:
            raise ValueError(f"{s['stem']}: máscara com {len(ruido)} amostras, LFP com {lfp.shape[1]}")
        npy = pasta / 'sinal16' / s['rato'] / f"{s['stem']}.npy"
        if refazer or not npy.exists():
            npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy, montar_16(lfp, m, ruido))
        ligados = [c for c in range(1, N_CANAIS + 1) if pd.notna(m[f'ch{c:02d}'])]
        d = bsd.verificar_e_limpar(npy, limiar, sobrescrever=refazer)
        d.pop('meta')
        linhas.append({
            'rato': s['rato'], 'condicao': s['condicao'], 'trial': s['trial'], 'stem': s['stem'],
            'duracao_s': dur, 'frac_ruido': float(ruido.mean()) if ruido is not None else np.nan,
            'canais_ativos': ligados, 'n_canais': len(ligados), 'ligados': ligados,
            'linhas_mat': lfp.shape[0], 'arquivo_int': m['arquivo_int'], 'extra': m.get('extra'),
            'mat': s['mat'], 'mascara': s['mascara'], 'tem_mascara': ruido is not None, **d,
        })
    df = pd.DataFrame(linhas)
    if verbose and len(df):
        print(f"{len(df)} sessões de teste; {int((~df.tem_mascara).sum())} sem máscara SPARQ; "
              f"notch 55-65 Hz aplicado em {int(df.notch_aplicado.sum())} (razão 60 Hz > {limiar}).")
    return df
