"""Três testes rápidos (fixados antes de rodar), todos com rato de fora e atributos área × banda (1–95 Hz, 4 s).

1. Sim × Não no mesmo dia: cada sessão T normalizada pelas T do mesmo rato × condição (sem rótulo).
   Métrica principal: AUC dentro do dia (dias com Sim e Não). Nula: rótulos embaralhados dentro do dia.
2. Teste × amostra: todas as sessões (A e T), y = 1 para T; cada sessão normalizada pelas A + T do mesmo dia.
   Métrica principal: AUC dentro do dia. Nula: T/A embaralhados dentro do dia.
   Atenção: as A vêm antes das T no mesmo dia; deriva no tempo (impedância, cansaço) também separa T de A.
3. Random Forest sobre os atributos normalizados pelo dia (sessões A). Nula: rótulos embaralhados no rato.

Uso: python -m utils.modelo_lembrou.testes_rapidos [--rapido]
"""
import argparse
import json
import time
from datetime import date

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from utils.modelo_lembrou import atributos as at
from utils.modelo_lembrou import avaliar as av
from utils.modelo_lembrou import config as cfg
from utils.modelo_lembrou.rodar import _json


def floresta():
    return make_pipeline(SimpleImputer(keep_empty_features=True),
                         RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                                class_weight="balanced", n_jobs=1, random_state=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    if a.rapido:
        cfg.N_PERM, cfg.N_BOOT = 50, 200
    saida = cfg.RESULTADOS / f"{date.today()}_testes_rapidos{'_rapido' if a.rapido else ''}"
    saida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:5.0f} s]", *x, flush=True)  # noqa: E731
    res = dict(config=dict(n_perm=cfg.N_PERM, n_boot=cfg.N_BOOT))

    # 1. Sim × Não no mesmo dia
    sess = at.sessoes_analise()
    dias_mistos = sess.groupby(["rato", "cond"]).lembrou.nunique().eq(2).sum()
    A, meta = at.montar(sess, modo="dia_proprio")
    s = av.por_sessao(av.rato_de_fora(A, meta)[0], meta)
    m = av.metricas(s)
    p, _ = av.permutacao(A, meta, ["rato", "cond"], m["auc_dentro_dia"], estat=av.auc_dentro_dia)
    res["1_sim_nao_mesmo_dia"] = dict(dias_com_sim_e_nao=int(dias_mistos), auc_dentro_dia=m["auc_dentro_dia"],
                                      auc_sessao=m["auc_sessao"], auc_por_rato=m["auc_por_rato_media"],
                                      permutacao_dentro_dia=p)
    log(f"1. Sim × Não no mesmo dia ({dias_mistos} dias com os dois): AUC dentro do dia "
        f"{m['auc_dentro_dia']:.3f} (nula {p['nula_media']:.2f}, p = {p['p']:.3f}); AUC por sessão {m['auc_sessao']:.3f}")

    # 2. Teste × amostra
    todas = at._tabela(cfg.CACHE)
    todas = todas[todas.rato.isin(sess.rato) & todas.set_index(["rato", "cond"]).index.isin(
        sess.set_index(["rato", "cond"]).index)].copy()
    todas["lembrou"] = (todas.tipo == "T").astype(int)          # aqui y = "é sessão de teste"
    A2, meta2 = at.montar(todas, modo="dia_proprio")
    s2 = av.por_sessao(av.rato_de_fora(A2, meta2)[0], meta2)
    m2 = av.metricas(s2)
    p2, _ = av.permutacao(A2, meta2, ["rato", "cond"], m2["auc_dentro_dia"], estat=av.auc_dentro_dia)
    res["2_teste_x_amostra"] = dict(n_T=int((todas.tipo == "T").sum()), n_A=int((todas.tipo == "A").sum()),
                                    auc_dentro_dia=m2["auc_dentro_dia"], auc_sessao=m2["auc_sessao"],
                                    auc_por_rato=m2["auc_por_rato"], permutacao_dentro_dia=p2)
    log(f"2. Teste × amostra: AUC dentro do dia {m2['auc_dentro_dia']:.3f} (nula {p2['nula_media']:.2f}, "
        f"p = {p2['p']:.3f}); AUC por sessão {m2['auc_sessao']:.3f}; por rato "
        + ", ".join(f"{r} {v['auc']:.2f}" for r, v in m2["auc_por_rato"].items()))

    # 3. Random Forest, normalização pelo dia (sessões A)
    A3, meta3 = at.montar(sess, modo="dia")
    s3 = av.por_sessao(av.rato_de_fora(A3, meta3, fabrica=floresta)[0], meta3)
    m3 = av.metricas(s3)
    p3, _ = av.permutacao(A3, meta3, ["rato"], m3["auc_sessao"], n=min(cfg.N_PERM, 200), fabrica=floresta)
    res["3_random_forest_dia"] = dict(auc_sessao=m3["auc_sessao"], ic95=m3["ic95_ratos"],
                                      auc_por_rato=m3["auc_por_rato_media"], auc_dentro_condicao=
                                      m3["auc_dentro_condicao_media"], permutacao_dentro_rato=p3)
    log(f"3. Random Forest (norm. dia): AUC {m3['auc_sessao']:.3f} (IC {m3['ic95_ratos'][0]:.2f}–"
        f"{m3['ic95_ratos'][1]:.2f}), por rato {m3['auc_por_rato_media']:.3f}, p = {p3['p']:.3f} ({p3['n']} perm.)")

    (saida / "resultados.json").write_text(json.dumps(_json(res), indent=1, ensure_ascii=False))
    log(f"pronto: {saida}")


if __name__ == "__main__":
    main()
