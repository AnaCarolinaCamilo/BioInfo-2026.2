"""Roda a entrega inteira: R0 × M1 × M2 com rato de fora, permutações, controle positivo e modelo final.

Uso (na raiz do repositório, depois de `python -m utils.modelo_lembrou.dados`):
    python -m utils.modelo_lembrou.rodar                  # configuração da entrega
    python -m utils.modelo_lembrou.rodar --rapido         # teste do código (50 permutações)
    python -m utils.modelo_lembrou.rodar --janela-s 3     # janela do notebook do Pedro
    python -m utils.modelo_lembrou.rodar --excluir R8     # sensibilidade
"""
import argparse
import json
import time
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from utils.modelo_lembrou import anotacoes as an  # noqa: E402
from utils.modelo_lembrou import atributos as at  # noqa: E402
from utils.modelo_lembrou import avaliar as av  # noqa: E402
from utils.modelo_lembrou import config as cfg  # noqa: E402
from utils.modelo_lembrou import modelos as md  # noqa: E402


def _json(o):
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return _json(o.tolist())
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


def figura_pesos(pesos, destino, titulo):
    w = pesos.mean(0).reshape(len(cfg.AREAS), len(cfg.BANDAS))
    mesmo = (np.sign(pesos) == np.sign(pesos.mean(0))).sum(0).reshape(w.shape)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    lim = np.abs(w).max()
    im = ax.imshow(w, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(cfg.BANDAS)), list(cfg.BANDAS), rotation=30, ha="right")
    ax.set_yticks(range(len(cfg.AREAS)), list(cfg.AREAS))
    for (i, j), v in np.ndenumerate(w):
        ax.text(j, i, f"{v:+.2f}\n{mesmo[i, j]}/{len(pesos)}", ha="center", va="center", fontsize=8)
    ax.set_title(titulo, fontsize=10)
    fig.colorbar(im, ax=ax, pad=0.01, label="peso (vermelho = maior no 'Sim')")
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="50 permutações e 200 bootstraps (só para testar)")
    ap.add_argument("--janela-s", type=float, default=cfg.N_COLS * cfg.HOP / cfg.FS)
    ap.add_argument("--excluir", nargs="*", default=[], help="ratos fora da análise (ex.: R8)")
    ap.add_argument("--normalizacao", choices=["rato", "dia"], default=cfg.NORMALIZACAO,
                    help="rato: todas as sessões T do rato; dia: as sessões de amostra (A) do mesmo rato × condição")
    ap.add_argument("--excluir-anotadas", choices=["comportamento", "sinal", "ambos"], default=None,
                    help="tira as sessões T com problema anotado na planilha de comportamento (utils/modelo_lembrou/anotacoes.py)")
    ap.add_argument("--ate-s", type=float, default=None,
                    help="só as janelas dos primeiros N segundos do teste (a normalização usa as sessões inteiras)")
    ap.add_argument("--saida", type=Path, default=None)
    a = ap.parse_args()
    if a.rapido:
        cfg.N_PERM, cfg.N_BOOT = 50, 200
    n_cols = int(a.janela_s * cfg.FS / cfg.HOP)
    tag = (f"janela{a.janela_s:g}s" + (f"_norm{a.normalizacao}" if a.normalizacao != cfg.NORMALIZACAO else "")
           + (f"_ate{a.ate_s:g}s" if a.ate_s else "")
           + (f"_sem_anotadas_{a.excluir_anotadas}" if a.excluir_anotadas else "")
           + (f"_sem{'_'.join(a.excluir)}" if a.excluir else "") + ("_rapido" if a.rapido else ""))
    saida = a.saida or cfg.RESULTADOS / f"{date.today()}_{tag}"
    saida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:5.0f} s]", *x, flush=True)  # noqa: E731

    sess = at.sessoes_analise(excluir_ratos=a.excluir)
    if a.excluir_anotadas:
        fora = an.excluir(a.excluir_anotadas)
        fora = fora[fora.stem.isin(sess.stem)]
        log(f"fora por anotação ({a.excluir_anotadas}): " + "; ".join(f"{r.stem} ({r.evento.strip()})" for r in fora.itertuples()))
        sess = sess[~sess.stem.isin(fora.stem)]
        ok = sess.groupby("rato").lembrou.nunique() == 2
        if (~ok).any():
            log(f"ratos fora por ficarem sem 'Sim' e 'Não': {', '.join(ok[~ok].index)}")
        sess = sess[sess.rato.isin(ok[ok].index)].reset_index(drop=True)
    amostra = at.sessoes_amostra()
    base = tuple(m for m in at.MODOS if m != "dia_proprio")      # as configurações já olhadas no rodar.py
    modos = base if len(amostra) else tuple(m for m in base if m != "dia")
    if len(amostra):   # mesmas sessões em todas as normalizações: só dias que têm sessão A
        dias = set(zip(amostra.rato, amostra.cond))
        fora = sess[[d not in dias for d in zip(sess.rato, sess.cond)]]
        if len(fora):
            log(f"fora por não ter sessão A no mesmo dia: {', '.join(fora.stem)}")
        sess = sess.drop(fora.index).reset_index(drop=True)
    elif a.normalizacao == "dia":
        raise SystemExit("normalização por dia precisa das sessões A no cache (baixe-as com dados.baixar() e rode python -m utils.modelo_lembrou.dados)")
    log(f"{len(sess)} sessões, {sess.rato.nunique()} ratos, {sess.lembrou.mean():.0%} 'Sim'; janela {a.janela_s:g} s; "
        f"{len(amostra)} sessões A de referência")

    # --- R0, M1, M2 na configuração escolhida
    A, meta = at.montar(sess, modo=a.normalizacao, n_cols=n_cols, ate_s=a.ate_s)
    log(f"{len(meta)} janelas × {A.shape[1]} atributos (norm. {a.normalizacao}, 1–{cfg.FMAX_MODELO} Hz)")
    res, s_ = dict(config=dict(janela_s=a.janela_s, normalizacao=a.normalizacao, fmax=cfg.FMAX_MODELO,
                               C=cfg.C_LOGISTICA, excluir=a.excluir, ate_s=a.ate_s, excluir_anotadas=a.excluir_anotadas, n_perm=cfg.N_PERM, n_boot=cfg.N_BOOT,
                               n_sessoes=meta.sessao.nunique(), n_janelas=len(meta))), {}
    pesos_m1 = None
    for nome, X in md.entradas(A, meta).items():
        prob, pesos = av.rato_de_fora(X, meta)
        s_[nome] = av.por_sessao(prob, meta)
        res[nome] = av.metricas(s_[nome])
        if nome.startswith("M1"):
            pesos_m1 = pesos
        log(f"{nome}: AUC {res[nome]['auc_sessao']:.3f}, por rato {res[nome]['auc_por_rato_media']:.3f} "
            f"({res[nome]['ratos_acima_de_05']} > 0,5), dentro da condição {res[nome]['auc_dentro_condicao_media']:.3f}")
    res["M2_menos_R0"] = av.diferenca(s_["M2_areas_bandas_condicao"], s_["R0_condicao"])
    res["M1_pesos"] = dict(nomes=at.NOMES, media=pesos_m1.mean(0),
                           mesmo_sinal=(np.sign(pesos_m1) == np.sign(pesos_m1.mean(0))).sum(0))
    figura_pesos(pesos_m1, saida / "pesos_M1.png",
                 f"M1: pesos por área × banda (média de {len(pesos_m1)} rodadas; n/{len(pesos_m1)} = mesmo sinal)")

    # --- Permutações
    obs = res["M1_areas_bandas"]["auc_sessao"]
    res["perm_A_dentro_rato"], _ = av.permutacao(A, meta, ["rato"], obs)
    log(f"permutação A (dentro do rato): p = {res['perm_A_dentro_rato']['p']:.3f}")
    res["perm_B_dentro_rato_cond"], _ = av.permutacao(A, meta, ["rato", "cond"], obs)
    log(f"permutação B (dentro de rato × condição): p = {res['perm_B_dentro_rato_cond']['p']:.3f}")
    X2 = md.entradas(A, meta)["M2_areas_bandas_condicao"]
    res["perm_B_M2"], _ = av.permutacao(X2, meta, ["rato", "cond"], res["M2_areas_bandas_condicao"]["auc_sessao"])
    log(f"permutação B do M2: p = {res['perm_B_M2']['p']:.3f}")

    # --- Correção da seleção: todas as configurações olhadas (as 6 do Pedro + normalização por dia)
    Xs, obs_k = [], {}
    for modo in modos:
        for fmax in (110, 95):
            Ak, mk = at.montar(sess, modo=modo, fmax=fmax, n_cols=n_cols, ate_s=a.ate_s)
            assert mk.sessao.equals(meta.sessao)
            Xs.append(Ak)
            obs_k[f"{modo}_{fmax}Hz"] = av._auc(av.por_sessao(av.rato_de_fora(Ak, meta)[0], meta))
    res["configuracoes"] = obs_k
    res["perm_maximo_configs"], _ = av.permutacao(Xs, meta, ["rato"], max(obs_k.values()))
    log(f"{len(obs_k)} configurações: {', '.join(f'{k} {v:.3f}' for k, v in obs_k.items())}; "
        f"p corrigido pela seleção = {res['perm_maximo_configs']['p']:.3f}")

    # --- Controle positivo
    Ac, mc = at.montar(sess, modo=a.normalizacao, n_cols=n_cols, controle_positivo=True, ate_s=a.ate_s)
    prob, pesos = av.rato_de_fora(Ac, mc)
    teta = [i for i, n in enumerate(at.NOMES) if n.endswith("_teta")]
    res["controle_positivo"] = dict(auc_sessao=av._auc(av.por_sessao(prob, mc)),
                                    peso_teta_por_area=dict(zip(cfg.AREAS, pesos.mean(0)[teta])))
    log(f"controle positivo: AUC {res['controle_positivo']['auc_sessao']:.3f}")

    # --- Modelo final (todos os ratos)
    if n_cols == cfg.N_COLS and a.normalizacao == cfg.NORMALIZACAO and a.ate_s is None and not a.excluir_anotadas:
        md.treinar_final(sess, saida / "modelo_final.joblib")

    (saida / "resultados.json").write_text(json.dumps(_json(res), indent=1, ensure_ascii=False))
    (saida / "tabela.md").write_text(tabela(res))
    log(f"pronto: {saida}")
    print("\n" + tabela(res))


def tabela(r):
    f = lambda v: "—" if v is None or not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
    L = [f"# Lembrou × não lembrou — rato de fora ({r['config']['n_sessoes']} sessões, janela "
         f"{r['config']['janela_s']:g} s, norm. {r['config']['normalizacao']}, 1–{r['config']['fmax']} Hz"
         + (f", só os primeiros {r['config']['ate_s']:g} s" if r['config'].get('ate_s') else "") + ")", "",
         "| Modelo | AUC sessão | IC 95% (ratos) | Acurácia bal. | AUC média por rato | ratos > 0,5 | AUC dentro da condição | Spearman com D2 |",
         "|---|---|---|---|---|---|---|---|"]
    for k in ("R0_condicao", "M1_areas_bandas", "M2_areas_bandas_condicao"):
        m = r[k]
        L.append(f"| {k} | {f(m['auc_sessao'])} | {f(m['ic95_ratos'][0])}–{f(m['ic95_ratos'][1])} | "
                 f"{f(m['bacc_sessao'])} | {f(m['auc_por_rato_media'])} | {m['ratos_acima_de_05']} | "
                 f"{f(m['auc_dentro_condicao_media'])} | {f(m['spearman_d2'])} |")
    d = r["M2_menos_R0"]
    L += ["", "*AUC dentro da condição do R0 não tem interpretação: dentro de uma condição a nota do R0 só muda "
          "de uma rodada (rato) para outra.*"]
    L += ["", f"**M2 − R0:** {d['diferenca']:+.2f} (IC 95% por rato {d['ic95_ratos'][0]:+.2f} a "
          f"{d['ic95_ratos'][1]:+.2f}; {d['prob_maior_que_0']:.0%} dos bootstraps > 0)", "",
          "| Teste de permutação | AUC observada | média da nula | p |", "|---|---|---|---|"]
    for k, nome in (("perm_A_dentro_rato", "M1, rótulos embaralhados dentro do rato"),
                    ("perm_B_dentro_rato_cond", "M1, dentro de rato × condição (além da condição?)"),
                    ("perm_B_M2", "M2, dentro de rato × condição"),
                    ("perm_maximo_configs", f"melhor de {len(r['configuracoes'])} configurações (corrige a seleção)")):
        p = r[k]
        L.append(f"| {nome} | {f(p['observado'])} | {f(p['nula_media'])} | {p['p']:.3f} |")
    L += ["", "**AUC por rato de teste (M1):**", "", "| Rato | AUC | Sim | Não |", "|---|---|---|---|"]
    for rt, v in r["M1_areas_bandas"]["auc_por_rato"].items():
        L.append(f"| {rt} | {f(v['auc'])} | {v['n_sim']} | {v['n_nao']} |")
    L += ["", "**AUC dentro de cada condição (M1):** " + ", ".join(
        f"{c}: {f(v['auc'])} (n={v['n']})" for c, v in r["M1_areas_bandas"]["auc_dentro_condicao"].items()),
        "", "**Todas as configurações (M1):** " + ", ".join(f"{k} {f(v)}" for k, v in r["configuracoes"].items()),
        "", f"**Controle positivo** (+6 dB de teta nas sessões 'Sim'): AUC {f(r['controle_positivo']['auc_sessao'])}; "
        "peso de teta por área: " + ", ".join(f"{a} {v:+.2f}" for a, v in
                                              r["controle_positivo"]["peso_teta_por_area"].items()), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
