import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import representacoes as r

RAIZ = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / "cache"
SAIDA = Path(__file__).resolve().parent / "resultados"
N_COLS = 16

REPS = {
    "A1_stft_1s": lambda x, l: r.stft(x, l, 1.0),
    "A2_stft_05s": lambda x, l: r.stft(x, l, 0.5),
    "B1_morlet_deepinsight": lambda x, l: r.morlet(x, l, 2),
    "B2_morlet_8vozes": lambda x, l: r.morlet(x, l, 8),
    "C_banco_log": lambda x, l: _banco(x, l),
}


def _banco(x, limpo):
    S, freqs, valido = r.stft(x, limpo, 1.0)
    return (*r.banco_log(S, freqs), valido)


def construir(dados):
    CACHE.mkdir(parents=True, exist_ok=True)
    arquivos = sorted(glob.glob(str(Path(dados) / "*/*/*/*_downsample.npy")))
    if not arquivos:
        raise SystemExit(f"nenhum _downsample.npy em {dados}/<rato>/<cond>/<rato>__<sessao>/")
    print(len(arquivos), "sessoes", flush=True)
    cobertura = {k: [] for k in REPS}
    custo = {k: [] for k in REPS}
    for nome, fn in REPS.items():
        alvo = CACHE / f"{nome}.npz"
        if alvo.exists():
            continue
        X, meta = [], []
        for f in arquivos:
            x, ativos, limpo, m = r.carregar_sessao(f)
            t = time.time()
            S, freqs, valido = fn(x, limpo)
            custo[nome].append(time.time() - t)
            ini = r.janelas(valido, N_COLS)
            cobertura[nome].append(dict(sessao=m["stem"], rato=m["rato"], dur_s=x.shape[1] / r.FS,
                                        limpo_s=float(limpo.sum() / r.FS), n_jan=len(ini),
                                        frames_validos=float(valido.mean()),
                                        **{f"n_jan_{s}s": len(r.janelas(valido, s * 4)) for s in (2, 4, 10)}))
            for i in ini:
                X.append(S[:, :, i:i + N_COLS].astype(np.float32))
                meta.append((m["rato"], m["stem"], m["condicao"], m["trial"], i, ativos))
        X = np.stack(X)
        np.savez(alvo, X=X, freqs=freqs, rato=[a[0] for a in meta], sessao=[a[1] for a in meta],
                 cond=[a[2] for a in meta], trial=[a[3] for a in meta], t0=[a[4] for a in meta],
                 ativos=np.stack([a[5] for a in meta]))
        (CACHE / f"{nome}_cobertura.json").write_text(json.dumps(
            dict(sessoes=cobertura[nome], seg_por_sessao=float(np.mean(custo[nome])),
                 bytes_por_exemplo=int(X[0].nbytes), forma=list(X.shape[1:]))))
        print(nome, X.shape, f"{np.mean(custo[nome]):.2f}s/sessao", flush=True)


def carregar(nome):
    d = np.load(CACHE / f"{nome}.npz")
    return {k: d[k] for k in d.files}


def normalizar(L, d, treino, esquema):
    Z = np.empty_like(L)
    if esquema == "treino":
        if d.get("robusta"):
            mu = np.median(L[treino], 0)
            sd = np.median(np.abs(L[treino] - mu), 0)
        else:
            mu, sd = L[treino].mean(0), L[treino].std(0)
        Z[:] = (L - mu) / (sd + 1e-6)
    else:
        grupos = d["sessao"] if esquema == "sessao" else d["rato"]
        for g in np.unique(grupos):
            i = grupos == g
            Z[i] = (L[i] - L[i].mean(0)) / (L[i].std(0) + 1e-6)
    Z[~d["ativos"]] = 0
    return Z


def features(d, treino, esquema, log=True):
    L = r.db(d["X"]).mean(-1) if log else d["X"].mean(-1)
    return normalizar(L, d, treino, esquema).reshape(len(L), -1)


def classificar(F, y, treino, teste):
    clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000)
    clf.fit(F[treino], y[treino])
    return clf.predict_proba(F[teste])


def folds(d, sel, tipo, seed=0):
    idx = np.where(sel)[0]
    if tipo == "aleatorio":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(idx)
        return [(np.setdiff1d(idx, p), p) for p in np.array_split(perm, 5)]
    if tipo == "blocos_temporais":
        bloco = np.zeros(len(d["sessao"]), int)
        for s in np.unique(d["sessao"][idx]):
            i = idx[d["sessao"][idx] == s]
            i = i[np.argsort(d["t0"][i])]
            for k, p in enumerate(np.array_split(i, 5)):
                bloco[p] = k
        return [(idx[bloco[idx] != k], idx[bloco[idx] == k]) for k in range(5)]
    grupos = d["sessao"] if tipo == "sessao" else d["rato"]
    return [(idx[grupos[idx] != g], idx[grupos[idx] == g]) for g in np.unique(grupos[idx])]


def tarefa_50_75(d, esquema, tipo, log=True):
    sel = np.isin(d["cond"], ["0.5", "0.75"])
    y = (d["cond"] == "0.75").astype(int)
    if len(np.unique(y[sel])) < 2 or (tipo == "rato" and len(np.unique(d["rato"][sel])) < 2):
        return None
    prob = np.full(len(y), np.nan)
    for treino, teste in folds(d, sel, tipo):
        if len(np.unique(y[treino])) < 2:
            continue
        F = features(d, treino, esquema, log)
        prob[teste] = classificar(F, y, treino, teste)[:, 1]
    ok = sel & ~np.isnan(prob)
    if len(np.unique(y[ok])) < 2:
        return None
    res = dict(bacc_janela=balanced_accuracy_score(y[ok], prob[ok] > 0.5),
               auc_janela=roc_auc_score(y[ok], prob[ok]))
    if tipo in ("sessao", "rato"):
        ss = np.unique(d["sessao"][ok])
        ys = np.array([y[d["sessao"] == s][0] for s in ss])
        ps = np.array([(prob[(d["sessao"] == s) & ok] > 0.5).mean() > 0.5 for s in ss])
        res["bacc_sessao_voto"] = balanced_accuracy_score(ys, ps)
        res["n_sessoes"] = len(ss)
    return {k: round(float(v), 3) for k, v in res.items()}


def impressao_digital(d, esquema, log=True):
    metade = np.zeros(len(d["sessao"]), bool)
    for s in np.unique(d["sessao"]):
        i = np.where(d["sessao"] == s)[0]
        metade[i[d["t0"][i] >= np.median(d["t0"][i])]] = True
    treino, teste = np.where(~metade)[0], np.where(metade)[0]
    F = features(d, treino, esquema, log)
    y = np.unique(d["sessao"], return_inverse=True)[1]
    clf = LogisticRegression(C=0.01, max_iter=3000)
    clf.fit(F[treino], y[treino])
    return round(float((clf.predict(F[teste]) == y[teste]).mean()), 3)


def avaliar():
    SAIDA.mkdir(exist_ok=True)
    resultados = {}
    for nome in REPS:
        d = carregar(nome)
        cob = json.loads((CACHE / f"{nome}_cobertura.json").read_text())
        variantes = [("treino", True), ("sessao", True), ("rato", True)]
        if nome.startswith("B1"):
            d["robusta"] = True
            variantes.append(("treino", False))
        res = dict(forma=cob["forma"], bytes_por_exemplo=cob["bytes_por_exemplo"],
                   seg_por_sessao=round(cob["seg_por_sessao"], 2), n_exemplos=len(d["X"]),
                   cobertura=cob["sessoes"], n_sessoes=len(np.unique(d["sessao"])))
        for esquema, log in variantes:
            chave = esquema + ("" if log else "_potencia_mediana_mad")
            res[f"digital_{chave}"] = impressao_digital(d, esquema, log)
            for tipo in ("aleatorio", "blocos_temporais", "sessao", "rato"):
                res[f"50v75_{chave}_{tipo}"] = tarefa_50_75(d, esquema, tipo, log)
            print(nome, chave, res[f"digital_{chave}"],
                  {t: res[f"50v75_{chave}_{t}"] for t in ("aleatorio", "sessao", "rato")}, flush=True)
        resultados[nome] = res
    (SAIDA / "resultados.json").write_text(json.dumps(resultados, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etapas", nargs="+", choices=["construir", "avaliar"])
    ap.add_argument("--dados", default=RAIZ / "saida_preprocessamento",
                    help="pasta no formato <rato>/<cond>/<rato>__<sessao>/*_downsample.npy")
    ap.add_argument("--cache", default=CACHE, help="onde salvar os exemplos (apague ao trocar os dados)")
    ap.add_argument("--saida", default=SAIDA)
    a = ap.parse_args()
    CACHE, SAIDA = Path(a.cache), Path(a.saida)
    if "construir" in a.etapas:
        construir(a.dados)
    if "avaliar" in a.etapas:
        avaliar()
