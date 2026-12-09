"""Converte a saída do Drive (sinal .mat + máscara do SPARQ) para o formato
que comparacao_preproc/avaliar.py lê.

Entrada (como baixado com rclone):
    <entrada>/<rato>/<cond>_lfp/<sessao>.mat                                   -> sinal (LFP 16 x N, fs)
    <entrada>/<rato>/<cond>_lfp/SPARQ_results/<sessao>/<sessao>_clean.mat      -> noiseMask (1 = ruído)

Saída:
    <saida>/<rato>/<cond>/<rato>__<sessao>/<sessao>_downsample.npy   (16 x N, float32, ruído = NaN)
    <saida>/<rato>/<cond>/<rato>__<sessao>/<sessao>_downsample.json  (rato, condicao, trial, stem, canais_ativos, fs)

Uso (na raiz do repositório):
    uv run --with h5py --with scipy python comparacao_preproc/converter_mat.py \
        --entrada comparacao_preproc/drive_bruto --saida saida_preprocessamento
"""
import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio

CONDICOES = {"25": "0.25", "50": "0.5", "75": "0.75", "NOR": "NOR"}


def ler_mat(caminho, chave):
    """Lê uma variável de um .mat antigo (scipy) ou v7.3 (h5py)."""
    try:
        return np.asarray(sio.loadmat(caminho, variable_names=[chave])[chave])
    except NotImplementedError:
        with h5py.File(caminho, "r") as f:
            return np.array(f[chave]).T  # h5py lê os arrays do MATLAB transpostos


def ler_mascara(caminho):
    try:
        with h5py.File(caminho, "r") as f:
            return np.array(f["SPARQ_result/noiseMask"]).ravel().astype(bool)
    except OSError:  # não é v7.3
        m = sio.loadmat(caminho, squeeze_me=True, struct_as_record=False)
        return np.asarray(m["SPARQ_result"].noiseMask).ravel().astype(bool)


def converter(entrada, saida, sobrescrever=False):
    entrada, saida = Path(entrada), Path(saida)
    sinais = sorted(p for p in entrada.glob("*/*_lfp/*.mat"))
    if not sinais:
        raise SystemExit(f"nenhum .mat em {entrada}/<rato>/<cond>_lfp/")
    feitos, pulados = 0, []
    for sinal in sinais:
        rato = sinal.parts[-3]
        cond_pasta = sinal.parent.name.removesuffix("_lfp")
        sessao = sinal.stem
        mascara = sinal.parent / "SPARQ_results" / sessao / f"{sessao}_clean.mat"
        if not mascara.exists():
            pulados.append((sessao, "sem máscara do SPARQ"))
            continue

        destino = saida / rato / cond_pasta / f"{rato}__{sessao}"
        npy = destino / f"{sessao}_downsample.npy"
        if npy.exists() and not sobrescrever:
            feitos += 1
            continue

        x = ler_mat(sinal, "LFP").astype(np.float32)
        if x.shape[0] > x.shape[1]:
            x = x.T  # garante canais x amostras
        fs = float(np.ravel(ler_mat(sinal, "fs"))[0])
        ruido = ler_mascara(mascara)

        if ruido.size != x.shape[1]:
            pulados.append((sessao, f"tamanhos diferentes: sinal {x.shape[1]}, máscara {ruido.size}"))
            continue
        if fs != 1000:
            pulados.append((sessao, f"fs = {fs} Hz (o avaliar.py supõe 1000 Hz)"))
            continue

        x[:, ruido] = np.nan
        limpo = x[:, ~ruido]
        # canal ativo: tem sinal (desvio-padrão finito e > 0) nos trechos limpos
        dp = np.nanstd(limpo, axis=1) if limpo.size else np.zeros(x.shape[0])
        ativos = [int(c + 1) for c in np.where(np.isfinite(dp) & (dp > 0))[0]]

        achado = re.search(r"([AT]\d+)$", sessao)
        meta = dict(
            rato=rato,
            condicao=CONDICOES.get(cond_pasta, cond_pasta),
            trial=achado.group(1) if achado else sessao,
            stem=sessao,
            canais_ativos=ativos,
            fs=fs,
            n_amostras=int(x.shape[1]),
            fracao_ruido=round(float(ruido.mean()), 4),
            origem_sinal=str(sinal),
            origem_mascara=str(mascara),
        )
        destino.mkdir(parents=True, exist_ok=True)
        np.save(npy, x)
        (destino / f"{sessao}_downsample.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        feitos += 1
        print(f"{rato} {meta['condicao']:>5} {sessao}: {x.shape[1] / fs:.0f} s, "
              f"{meta['fracao_ruido']:.1%} ruído, {len(ativos)} canais ativos", flush=True)

    print(f"\n{feitos} sessões convertidas em {saida}")
    for sessao, motivo in pulados:
        print(f"PULADA {sessao}: {motivo}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="comparacao_preproc/drive_bruto")
    ap.add_argument("--saida", default="saida_preprocessamento")
    ap.add_argument("--sobrescrever", action="store_true", help="refaz sessões já convertidas")
    a = ap.parse_args()
    converter(a.entrada, a.saida, a.sobrescrever)
