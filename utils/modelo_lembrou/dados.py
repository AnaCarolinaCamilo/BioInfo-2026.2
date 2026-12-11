"""Sessões de teste (T) + rótulo "lembrou" + mapa de canais -> cache STFT por sessão.

Cada sessão vira  <cache>/<stem>.npz  com
    S       (16 eletrodos × 99 freqs × colunas) float32, em dB; NaN no eletrodo não gravado
    valido  (colunas,) bool: a janela de 1 s da coluna não encosta em ruído do SPARQ
    freqs   (99,)
e  <cache>/sessoes.csv  com rato, cond, trial, stem, n_ch, lembrou (-1 = sem rótulo), canais.

Uso (na raiz do repositório):
    python -m utils.modelo_lembrou.dados --baixar     # baixa as sessões A e T do Drive para dados_sparq_mat/
    python -m utils.modelo_lembrou.dados              # monta o cache (~10 min na 1ª vez)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from utils.modelo_lembrou import config as cfg
from utils.modelo_lembrou.espectro import ler_mascara, ler_mat

PADRAO = re.compile(r"^(R\d+)(D25|D50|D75|NOR)([AT])(\d)$")   # A = amostra (sem rótulo), T = teste


def carregar_rotulos(arq):
    """{(rato, cond, trial): (lembrou 0/1, d2)}.
    .xlsx: dados/discrimina_por_sessao.xlsx (linha "Condição | Animal | S1..S4 | Cumul. | D2 S1..D2 S4").
    .csv: colunas rato,cond,trial,d2,lembrou (lembrou = D2 > 0)."""
    arq = Path(arq)
    if not arq.exists():
        print(f"AVISO: rótulos não encontrados em {arq}; todas as sessões ficam com lembrou = -1")
        return {}
    if arq.suffix == ".csv":
        t = pd.read_csv(arq, dtype={"cond": str})
        return {(r.rato, r.cond, int(r.trial)): (int(r.lembrou), float(r.d2)) for r in t.itertuples()}
    bruto = pd.read_excel(arq, header=None)
    cab = bruto.index[bruto.iloc[:, 0].astype(str).str.strip().str.startswith("Condi")][0]
    plan = bruto.iloc[cab + 1:].copy()
    plan.columns = [str(c).strip() for c in bruto.iloc[cab]]
    cond, rato = plan.columns[0], plan.columns[1]
    plan = plan[plan[cond].astype(str).str.strip().isin(["NOR", "25%", "50%", "75%"])]
    return {(str(l[rato]).strip().upper(), str(l[cond]).strip().rstrip("%"), k):
            (int(str(l[f"S{k}"]).strip() == "Sim"), float(pd.to_numeric(l[f"D2 S{k}"], errors="coerce")))
            for _, l in plan.iterrows() for k in range(1, 5) if str(l[f"S{k}"]).strip() in ("Sim", "Não")}


def baixar(destino=cfg.DADOS, paralelo=8):
    """Baixa .mat + _clean.mat das sessões de amostra (A) e de teste (T) da pasta pública do Drive.
    Mesmo lugar e formato de utils.sparq_mat.baixar(), que baixa só as T; a normalização pelo dia precisa das A."""
    from concurrent.futures import ThreadPoolExecutor

    from utils import baixar_sparq_downsample as bsd
    from utils import sparq_mat as sm
    destino = Path(destino)
    arqs = [(rel, fid) for rel, fid in sm.listar()
            if PADRAO.match(rel.split("/")[-1].removesuffix(".mat").removesuffix("_clean"))]
    falta = [(r, f) for r, f in arqs if not ((destino / r).exists() and (destino / r).stat().st_size > 0)]

    def um(rf):
        for _ in range(3):
            try:
                bsd._baixar_arquivo(bsd._sessao(), rf[1], destino / rf[0])
                return None
            except Exception as e:  # noqa: BLE001  (tenta de novo)
                erro = f"{rf[0]}: {e}"
        return erro
    with ThreadPoolExecutor(paralelo) as ex:
        erros = [e for e in ex.map(um, falta) if e]
    print(f"{len(arqs)} arquivos de sessões A e T no Drive: {len(arqs) - len(falta)} já estavam aqui, "
          f"{len(falta) - len(erros)} baixados agora" + (f", {len(erros)} com erro" if erros else ""))
    for e in erros:
        print("  ERRO", e)


def listar_sessoes(dados, rotulos):
    linhas = []
    for mat in sorted(Path(dados).glob("R*/*_lfp/R*.mat")):
        m = PADRAO.match(mat.stem)
        clean = mat.parent / "SPARQ_results" / mat.stem / f"{mat.stem}_clean.mat"
        if m is None or not clean.exists():
            continue
        rato, cond, tipo, trial = m.group(1), m.group(2).replace("D", ""), m.group(3), int(m.group(4))
        # só as sessões de teste têm rótulo; a amostra A1 NÃO herda o rótulo da T1
        lembrou, d2 = rotulos.get((rato, cond, trial), (-1, np.nan)) if tipo == "T" else (-1, np.nan)
        linhas.append(dict(rato=rato, cond=cond, tipo=tipo, trial=trial, stem=mat.stem, mat=str(mat),
                           clean=str(clean), lembrou=lembrou, d2=d2))
    if not linhas:
        raise SystemExit(f"nenhuma sessão com máscara do SPARQ em {dados}/<rato>/<cond>_lfp/")
    return pd.DataFrame(linhas)


def ler_mapa(csv):
    """{chave: [opções]}, cada opção = lista de 16 itens com a linha (1-based) do .mat de cada eletrodo, ou None.
    A chave é o nome da sessão (R3D25T4) e também o dia (R3D25): o mapa só cobre as sessões T, e as sessões A
    usam o mapa das T do mesmo dia (mesmo implante, mesma gravação)."""
    m = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
    cand = {}
    for _, r in m[m.principal.astype(str) == "True"].iterrows():
        linhas = [int(r[f"ch{c:02d}"]) if pd.notna(r[f"ch{c:02d}"]) else None for c in range(1, 17)]
        cand.setdefault(r.nome_mat, []).append(linhas)
        cand.setdefault(r.nome_mat[:-2], []).append(linhas)          # dia = sessão sem "T4"
    return cand


def posicoes(stem, n_ch, cand):
    """Para cada linha do .mat, o eletrodo físico (0-based). Falha se o mapa for ambíguo ou não bater.
    Sessão A sem mapa próprio: usa as T do mesmo dia com o mesmo nº de canais, se todas concordarem."""
    if n_ch == cfg.N_ELETRODOS:
        return list(range(cfg.N_ELETRODOS))
    chave = stem if stem in cand or PADRAO.match(stem).group(3) == "T" else stem[:-2]
    opcoes = [o for o in cand.get(chave, []) if sum(x is not None for x in o) == n_ch]
    if not opcoes or any(o != opcoes[0] for o in opcoes):
        raise ValueError(f"{stem}: {n_ch} canais e sem mapa confiável em {cfg.MAPA_CANAIS.name}")
    eletrodo_da_linha = {linha: e for e, linha in enumerate(opcoes[0]) if linha is not None}
    return [eletrodo_da_linha[i + 1] for i in range(n_ch)]


def espectrograma(mat, clean, pos):
    """STFT padrão das linhas gravadas, posta na posição física de cada eletrodo (NaN nos ausentes)."""
    x = ler_mat(mat, "LFP").astype(np.float32)
    if x.shape[0] > x.shape[1]:
        x = x.T
    fs = float(np.ravel(ler_mat(mat, "fs"))[0])
    ruido = ler_mascara(clean)
    if fs != cfg.FS:
        raise ValueError(f"fs = {fs}")
    if ruido.size != x.shape[1]:
        raise ValueError(f"máscara {ruido.size} × sinal {x.shape[1]} amostras")
    limpo = ~ruido
    x[:, ruido] = 0.0                                   # colunas que tocam ruído saem como inválidas
    S, freqs, valido = cfg.rep.stft(x, limpo, cfg.JANELA_STFT_S)
    S16 = np.full((cfg.N_ELETRODOS, *S.shape[1:]), np.nan, np.float32)
    S16[pos] = cfg.rep.db(S)
    return S16, freqs, valido, float(limpo.mean()), x.shape[1] / fs


def construir(dados=cfg.DADOS, rotulos=cfg.ROTULOS, cache=cfg.CACHE):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    arq = cache / "parametros.json"
    if arq.exists() and json.loads(arq.read_text()) != cfg.PARAMETROS_CACHE:
        print("parâmetros mudaram: apagando o cache")
        for f in cache.glob("*.npz"):
            f.unlink()
    arq.write_text(json.dumps(cfg.PARAMETROS_CACHE))

    sessoes = listar_sessoes(dados, carregar_rotulos(rotulos))
    cand = ler_mapa(cfg.MAPA_CANAIS)
    linhas, pulados = [], []
    for s in sessoes.itertuples():
        alvo = cache / f"{s.stem}.npz"
        try:
            if alvo.exists():
                with np.load(alvo) as z:
                    pos = [int(p) for p in z["pos"]]
                    n_ch = len(pos)
                    limpo, dur = float(z["limpo"]), float(z["dur_s"])
            else:
                n_ch = int(ler_mat(s.mat, "LFP").shape[0])
                pos = posicoes(s.stem, n_ch, cand)
                S, freqs, valido, limpo, dur = espectrograma(s.mat, s.clean, pos)
                np.savez(alvo, S=S, freqs=freqs, valido=valido, pos=np.array(pos), limpo=limpo, dur_s=dur)
                print(f"{s.stem}: {n_ch:2d} canais, {dur:4.0f} s, {limpo:.0%} limpo, "
                      f"{valido.mean():.0%} colunas válidas", flush=True)
        except Exception as e:  # noqa: BLE001  (uma sessão ruim não derruba o resto)
            pulados.append((s.stem, str(e)))
            continue
        linhas.append(dict(rato=s.rato, cond=s.cond, tipo=s.tipo, trial=s.trial, stem=s.stem,
                           lembrou=s.lembrou, d2=s.d2,
                           n_ch=n_ch, canais=" ".join(str(p + 1) for p in sorted(pos)),
                           dur_s=round(dur, 1), limpo=round(limpo, 3)))
    tab = pd.DataFrame(linhas)
    tab.to_csv(cache / "sessoes.csv", index=False)

    print(f"\n{len(tab)} sessões no cache ({(tab.tipo == 'T').sum()} T, {(tab.tipo == 'A').sum()} A; "
          f"{tab.rato.nunique()} ratos, {tab.dur_s.sum() / 60:.0f} min); {(tab.lembrou >= 0).sum()} com rótulo")
    if (tab.tipo == "A").any():
        print("Sessões A por dia (rato × condição):")
        print(tab[tab.tipo == "A"].pivot_table(index="rato", columns="cond", values="stem", aggfunc="count",
                                               fill_value=0).to_string())
    if (tab.lembrou >= 0).any():
        r = tab[tab.lembrou >= 0]
        print(r.pivot_table(index="rato", columns=["cond", "lembrou"], values="stem", aggfunc="count",
                            fill_value=0).to_string())
    for stem, motivo in pulados:
        print(f"PULADA {stem}: {motivo}")
    return tab


def carregar_sessao(stem, cache=cfg.CACHE):
    with np.load(Path(cache) / f"{stem}.npz") as z:
        return z["S"], z["valido"], z["freqs"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default=cfg.DADOS)
    ap.add_argument("--rotulos", default=cfg.ROTULOS)
    ap.add_argument("--cache", default=cfg.CACHE)
    ap.add_argument("--baixar", action="store_true", help="baixa as sessões A e T do Drive antes")
    a = ap.parse_args()
    if a.baixar:
        baixar(a.dados)
    construir(a.dados, a.rotulos, a.cache)
