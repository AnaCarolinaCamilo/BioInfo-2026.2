"""Rato de fora, nota por sessão, métricas, bootstrap por rato e testes de permutação."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from utils.modelo_lembrou import config as cfg
from utils.modelo_lembrou.modelos import logistica


def rato_de_fora(X, meta, y=None, fabrica=logistica):
    """Probabilidade de cada janela com o rato dela fora do treino; e os pesos de cada rodada."""
    y = meta.y.to_numpy() if y is None else y
    rato = meta.rato.to_numpy()
    prob, pesos = np.zeros(len(y)), []
    for rt in np.unique(rato):
        te = rato == rt
        mod = fabrica().fit(X[~te], y[~te])
        prob[te] = mod.predict_proba(X[te])[:, 1]
        if hasattr(mod[-1], "coef_"):
            pesos.append(mod[-1].coef_[0])
    return prob, np.array(pesos)


def por_sessao(prob, meta, y=None):
    """Nota da sessão = média das janelas."""
    m = meta.assign(p=prob, y=meta.y if y is None else y)
    return m.groupby("sessao").agg(p=("p", "mean"), y=("y", "first"), rato=("rato", "first"),
                                   cond=("cond", "first"), d2=("d2", "first"))


def _auc(s):
    return roc_auc_score(s.y, s.p) if s.y.nunique() == 2 else np.nan


def _boot_ratos(s, estat, n=None, semente=0):
    n = n or cfg.N_BOOT
    ratos = s.rato.unique()
    g = {r: s[s.rato == r] for r in ratos}
    rng, out = np.random.default_rng(semente), []
    for _ in range(n):
        b = pd.concat([g[r] for r in rng.choice(ratos, len(ratos))])
        v = estat(b)
        if np.isfinite(v):
            out.append(v)
    return np.array(out)


def metricas(s):
    boot = _boot_ratos(s, _auc)
    por_rato = {r: dict(auc=_auc(g), n_sim=int(g.y.sum()), n_nao=int((1 - g.y).sum()))
                for r, g in s.groupby("rato")}
    dentro = {c: dict(auc=_auc(g), n=len(g)) for c, g in s.groupby("cond")}
    val = [(v["auc"], v["n"]) for v in dentro.values() if np.isfinite(v["auc"])]
    aucs_rato = [v["auc"] for v in por_rato.values() if np.isfinite(v["auc"])]
    return dict(
        auc_sessao=_auc(s),
        ic95_ratos=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        bacc_sessao=balanced_accuracy_score(s.y, s.p > 0.5),
        auc_por_rato=por_rato,
        auc_por_rato_media=float(np.mean(aucs_rato)),
        ratos_acima_de_05=f"{sum(a > 0.5 for a in aucs_rato)} de {len(aucs_rato)}",
        auc_dentro_condicao=dentro,
        auc_dentro_condicao_media=sum(a * n for a, n in val) / sum(n for _, n in val),
        auc_dentro_dia=auc_dentro_dia(s),
        spearman_d2=float(spearmanr(s.p, s.d2, nan_policy="omit").statistic),
        n_sessoes=len(s),
    )


def auc_dentro_dia(s):
    """AUC em cada dia (rato × condição) que tem as duas classes, média ponderada pelo nº de sessões."""
    v = [(_auc(g), len(g)) for _, g in s.groupby(["rato", "cond"]) if g.y.nunique() == 2]
    return sum(a * n for a, n in v) / sum(n for _, n in v) if v else np.nan


def diferenca(s_a, s_b):
    """AUC(a) − AUC(b) nas mesmas sessões, com IC por bootstrap de ratos."""
    s = s_a[["y", "rato", "p"]].join(s_b[["p"]], rsuffix="_b")
    est = lambda b: _auc(b) - _auc(b.assign(p=b.p_b))  # noqa: E731
    boot = _boot_ratos(s, est)
    return dict(diferenca=est(s), ic95_ratos=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                prob_maior_que_0=float((boot > 0).mean()))


def embaralhar(meta, grupos, rng):
    """Rótulo de cada janela depois de embaralhar os rótulos das SESSÕES dentro de cada grupo."""
    s = meta.groupby("sessao").agg(y=("y", "first"), rato=("rato", "first"), cond=("cond", "first"))
    novo = s.y.copy()
    for _, idx in s.groupby(list(grupos)).groups.items():
        novo[idx] = rng.permutation(s.y[idx].to_numpy())
    return meta.sessao.map(novo).to_numpy()


def _auc_perm(Xs, meta, grupos, semente, fabrica=logistica, estat=None):
    with threadpool_limits(1):   # um núcleo por permutação; sem isso os processos disputam o BLAS
        y = embaralhar(meta, grupos, np.random.default_rng(semente))
        estat = estat or _auc
        return max(estat(por_sessao(rato_de_fora(X, meta, y, fabrica)[0], meta, y)) for X in Xs)


def permutacao(Xs, meta, grupos, observado, n=None, n_jobs=-1, fabrica=logistica, estat=None):
    """Nula da AUC por sessão com rótulos embaralhados dentro de `grupos`.
    Com várias matrizes em `Xs`, cada embaralhamento guarda a MAIOR AUC entre elas (corrige a seleção)."""
    n = n or cfg.N_PERM
    Xs = Xs if isinstance(Xs, list) else [Xs]
    nula = np.array(Parallel(n_jobs=n_jobs)(delayed(_auc_perm)(Xs, meta, grupos, k, fabrica, estat) for k in range(n)))
    return dict(observado=observado, p=float((1 + (nula >= observado).sum()) / (1 + n)),
                nula_media=float(nula.mean()), nula_p95=float(np.percentile(nula, 95)), n=n), nula
