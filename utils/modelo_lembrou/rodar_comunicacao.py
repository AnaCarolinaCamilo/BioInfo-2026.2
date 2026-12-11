"""Tentativa 2 de melhoria: atributos de comunicação entre áreas (coerência teta + acoplamento teta-gama).

Fixado antes de rodar: normalização pelo dia (sessões A), janelas de 4 s, sessão inteira.
  R0  só a condição
  C1  comunicação (10 coerências + 8 acoplamentos)
  C2  áreas × bandas + comunicação
A normalização por rato é rodada só como referência, e entra na correção da seleção.

Uso: python -m utils.modelo_lembrou.comunicacao        (1x: cache dos atributos)
     python -m utils.modelo_lembrou.rodar_comunicacao [--rapido]
"""
import argparse
import json
import time
from datetime import date

import numpy as np

from utils.modelo_lembrou import atributos as at
from utils.modelo_lembrou import avaliar as av
from utils.modelo_lembrou import comunicacao as cm
from utils.modelo_lembrou import config as cfg
from utils.modelo_lembrou import modelos as md
from utils.modelo_lembrou.rodar import _json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    if a.rapido:
        cfg.N_PERM, cfg.N_BOOT = 50, 200
    saida = cfg.RESULTADOS / f"{date.today()}_comunicacao{'_rapido' if a.rapido else ''}"
    saida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:5.0f} s]", *x, flush=True)  # noqa: E731

    sess = at.sessoes_analise()
    X, meta = {}, None
    for modo in ("dia", "rato"):
        Aab, m1 = at.montar(sess, modo=modo)
        Acm, m2 = cm.montar(sess, modo=modo)
        assert m1[["sessao", "t0"]].equals(m2[["sessao", "t0"]]), "janelas diferentes entre os dois conjuntos"
        meta = m1
        X[f"C1_comunicacao_{modo}"] = Acm
        X[f"C2_areas_bandas_comunicacao_{modo}"] = np.hstack([Aab, Acm])
    X["R0_condicao"] = md.condicao(meta)
    log(f"{meta.sessao.nunique()} sessões, {len(meta)} janelas")

    res = dict(config=dict(n_perm=cfg.N_PERM, n_boot=cfg.N_BOOT, atributos_comunicacao=cm.NOMES))
    s_ = {}
    for nome in ("R0_condicao", "C1_comunicacao_dia", "C2_areas_bandas_comunicacao_dia",
                 "C1_comunicacao_rato", "C2_areas_bandas_comunicacao_rato"):
        prob, pesos = av.rato_de_fora(X[nome], meta)
        s_[nome] = av.por_sessao(prob, meta)
        res[nome] = av.metricas(s_[nome])
        if nome == "C1_comunicacao_dia":
            mesmo = (np.sign(pesos) == np.sign(pesos.mean(0))).sum(0)
            res["C1_pesos"] = {n: dict(peso=float(w), mesmo_sinal=f"{k}/{len(pesos)}")
                               for n, w, k in zip(cm.NOMES, pesos.mean(0), mesmo)}
        log(f"{nome}: AUC {res[nome]['auc_sessao']:.3f}, por rato {res[nome]['auc_por_rato_media']:.3f} "
            f"({res[nome]['ratos_acima_de_05']}), dentro da condição {res[nome]['auc_dentro_condicao_media']:.3f}")

    for nome in ("C1_comunicacao_dia", "C2_areas_bandas_comunicacao_dia"):
        obs = res[nome]["auc_sessao"]
        res[f"perm_A_{nome}"], _ = av.permutacao(X[nome], meta, ["rato"], obs)
        res[f"perm_B_{nome}"], _ = av.permutacao(X[nome], meta, ["rato", "cond"], obs)
        log(f"{nome}: p (dentro do rato) = {res[f'perm_A_{nome}']['p']:.3f}, "
            f"p (dentro de rato × condição) = {res[f'perm_B_{nome}']['p']:.3f}")
    olhados = [k for k in X if k != "R0_condicao"]
    res["perm_maximo"], _ = av.permutacao([X[k] for k in olhados], meta, ["rato"],
                                          max(res[k]["auc_sessao"] for k in olhados))
    log(f"melhor de {len(olhados)} (corrige a seleção): p = {res['perm_maximo']['p']:.3f}")

    Ac, mc = cm.montar(sess, modo="dia", controle_positivo=True)
    prob, pesos = av.rato_de_fora(Ac, mc)
    coh = [i for i, n in enumerate(cm.NOMES) if n.startswith("coh")]
    res["controle_positivo"] = dict(auc_sessao=av._auc(av.por_sessao(prob, mc)),
                                    peso_medio_coerencia=float(pesos.mean(0)[coh].mean()))
    log(f"controle positivo (teta comum nas sessões 'Sim'): AUC {res['controle_positivo']['auc_sessao']:.3f}, "
        f"peso médio das coerências {res['controle_positivo']['peso_medio_coerencia']:+.2f}")

    (saida / "resultados.json").write_text(json.dumps(_json(res), indent=1, ensure_ascii=False))
    print("\n| Modelo | AUC sessão | IC 95% | AUC por rato | ratos > 0,5 | dentro da condição | Spearman D2 |")
    print("|---|---|---|---|---|---|---|")
    for k in ("R0_condicao", "C1_comunicacao_dia", "C2_areas_bandas_comunicacao_dia",
              "C1_comunicacao_rato", "C2_areas_bandas_comunicacao_rato"):
        m = res[k]
        print(f"| {k} | {m['auc_sessao']:.2f} | {m['ic95_ratos'][0]:.2f}–{m['ic95_ratos'][1]:.2f} | "
              f"{m['auc_por_rato_media']:.2f} | {m['ratos_acima_de_05']} | {m['auc_dentro_condicao_media']:.2f} | "
              f"{m['spearman_d2']:.2f} |")
    print("\nPesos de C1 (norm. dia), maiores em módulo:")
    for n, v in sorted(res["C1_pesos"].items(), key=lambda kv: -abs(kv[1]["peso"]))[:6]:
        print(f"  {n:28s} {v['peso']:+.2f}  ({v['mesmo_sinal']})")
    log(f"pronto: {saida}")


if __name__ == "__main__":
    main()
