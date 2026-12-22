#!/usr/bin/env python3
"""
64c_common_gene_signature.py — is part of the cohort gap just a different LABEL?

Each cohort measures a different gene panel: the 760-gene programme is found on 465 up + 292 down
(KPMP), 449 + 281 (GSE250138) and 451 + 285 (GSE304669) — i.e. the UCell score is computed on a
slightly different signature in each cohort. This script removes that label-side confound: it
restricts the signature to the genes measured in ALL THREE human cohorts and re-scores every spot
with the identical UCell recipe, then re-runs the transfer matrix on the re-scored labels.

Pipeline (identical estimator to 56a/57a/61a):
  * UCell signed score (up - down), MAXRANK 1500, seed tie-break, maxU = n*MAXRANK
  * MIN_COUNTS_SPOT 200, slope-only depth residual on log1p(total counts)

Outputs (prefix 64c_):
  Tables/64c_common_gene_panel.csv        gene-coverage summary (up/down per cohort, common set)
  Tables/64c_common_signature_scores.csv  the re-scored residual label per spot
  Tables/64c_common_signature_transfer.csv   transfer matrix on the common-gene label
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: cohorts scored in parallel (joblib, N_JOBS = 3).
"""
from __future__ import annotations

import glob
import os
import time

import gzip
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, OBJ, MAXRANK, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
MIN_COUNTS_SPOT = 200
CHUNK = 2000
ALPHAS = np.logspace(-1, 4, 11)


def ucell_pair(csr, masks, maxrank=MAXRANK, chunk=CHUNK, seed=SEED):
    rng = np.random.default_rng(seed)
    G = csr.shape[1]
    N = min(maxrank, G)
    ns = [int(m.sum()) for m in masks]
    outs = [np.empty(csr.shape[0], np.float32) for _ in masks]
    for i in range(0, csr.shape[0], chunk):
        blk = csr[i:i + chunk].toarray().astype(np.float32)
        blk += rng.random(blk.shape, dtype=np.float32) * 1e-4
        order = np.argsort(-blk, axis=1, kind="quicksort")
        ranks = np.empty(blk.shape, np.float32)
        ranks[np.arange(blk.shape[0])[:, None], order] = np.arange(1, G + 1, dtype=np.float32)[None, :]
        np.minimum(ranks, maxrank, out=ranks)
        for j, (m, n) in enumerate(zip(masks, ns)):
            U = ranks[:, m].sum(1)
            minU, maxU = n * (n + 1) / 2.0, n * float(N)
            outs[j][i:i + chunk] = (maxU - U) / (maxU - minU)
    return outs


# --------------------------------------------------------------------- per-cohort loaders
def load_kpmp_genes():
    h5 = sorted(glob.glob(f"{DATA}/GSE183456/*/filtered_feature_bc_matrix.h5"))
    import scanpy as sc
    a = sc.read_10x_h5(h5[0])
    return set(map(str, a.var_names))


def load_prefix_genes(path):
    feat = pd.read_csv(path, sep="\t", header=None)
    return set(feat[1].astype(str))


def score_cohort(cohort, up_common, dn_common):
    """Return DataFrame(gsm, barcode, y_common_resid)."""
    rows = []
    if cohort == "KPMP":
        root = f"{DATA}/GSE183456"
        files = sorted(glob.glob(f"{root}/**/filtered_feature_bc_matrix.h5", recursive=True))
        import scanpy as sc
        for f in files:
            gsm = os.path.relpath(f, root).split(os.sep)[0].split("_")[0]
            A = sc.read_10x_h5(f)
            A.var_names_make_unique()
            sym = np.asarray(A.var_names.astype(str))
            C = A.X.tocsr().astype(np.float32) if sp.issparse(A.X) else sp.csr_matrix(np.asarray(A.X, np.float32))
            bc = np.asarray(A.obs_names.astype(str))
            rows.append(_score_one(gsm, bc, sym, C, up_common, dn_common))
    elif cohort == "GSE250138":
        gse = f"{DATA}/GSE250138"
        pres = sorted(os.path.basename(p).split("_scalefactors_json")[0]
                      for p in glob.glob(f"{gse}/*_scalefactors_json.json.gz"))
        for pre in pres:
            mtx = scipy.io.mmread(os.path.join(gse, pre + "_matrix.mtx.gz")).tocsc()
            bc = pd.read_csv(os.path.join(gse, pre + "_barcodes.tsv.gz"), header=None)[0].astype(str).to_numpy()
            feat = pd.read_csv(os.path.join(gse, pre + "_features.tsv.gz"), sep="\t", header=None)
            sym = feat[1].astype(str).to_numpy()
            C = sp.csr_matrix(mtx.T.astype(np.float32))
            rows.append(_score_one(pre.split("_")[0], bc, sym, C, up_common, dn_common))
    elif cohort == "GSE304669":
        gse = f"{DATA}/GSE304669"
        pres = sorted(os.path.basename(p).replace("_matrix.mtx", "")
                      for p in glob.glob(f"{gse}/*_matrix.mtx"))
        for pre in pres:
            mtx = scipy.io.mmread(os.path.join(gse, pre + "_matrix.mtx")).tocsc()
            bc = pd.read_csv(os.path.join(gse, pre + "_barcodes.tsv"), header=None)[0].astype(str).to_numpy()
            feat = pd.read_csv(os.path.join(gse, pre + "_features.tsv"), sep="\t", header=None)
            sym = feat[1].astype(str).to_numpy()
            C = sp.csr_matrix(mtx.T.astype(np.float32))
            rows.append(_score_one(pre.split("_")[0], bc, sym, C, up_common, dn_common))
    return pd.concat(rows, ignore_index=True)


def _score_one(gsm, bc, sym, C, up_common, dn_common):
    tot = np.asarray(C.sum(1)).ravel().astype(np.float64)
    keep = tot >= MIN_COUNTS_SPOT
    C, bc, tot = C[keep], bc[keep], tot[keep]

    s2i = {s: i for i, s in enumerate(sym)}
    u_f = [g for g in up_common if g in s2i]
    d_f = [g for g in dn_common if g in s2i]

    def mask(gl):
        m = np.zeros(C.shape[1], bool)
        m[[s2i[g] for g in gl]] = True
        return m

    su, sd = ucell_pair(C, [mask(u_f), mask(d_f)])
    full = (su - sd).astype(np.float64)
    lc = np.log1p(tot)
    b = np.polyfit(lc, full, 1)[0]
    resid = full - b * (lc - lc.mean())
    print(f"[{gsm}] n={len(full)} up={len(u_f)} dn={len(d_f)} mean={full.mean():+.4f}", flush=True)
    return pd.DataFrame(dict(gsm=gsm, barcode=bc, y_common_resid=resid, y_common_raw=full,
                             total_counts=tot))


# --------------------------------------------------------------------- transfer eval
def metrics(y, pred, sample):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    per_s = [spearmanr(y[sample == s], pred[sample == s]).statistic for s in np.unique(sample)
             if len(np.unique(y[sample == s])) > 1]
    sm_y = pd.Series(y).groupby(sample).mean()
    sm_p = pd.Series(pred).groupby(sample).mean()
    aucs = []
    for s in np.unique(sample):
        m = sample == s
        thr = np.quantile(y[m], 0.75)
        if (y[m] > thr).sum() > 3:
            aucs.append(roc_auc_score(y[m] > thr, pred[m]))
    return dict(spearman_pooled=round(float(spearmanr(y, pred).statistic), 4),
                spearman_per_sample_median=round(float(np.median(per_s)), 4),
                auc_topquartile_median=round(float(np.median(aucs)), 4),
                between_sample=round(float(spearmanr(sm_y, sm_p).statistic), 4))


def main():
    from joblib import Parallel, delayed
    t0 = time.time()
    prog = pd.read_csv(f"{BASE}/Tables/31c_conserved_program.csv")
    up = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    dn = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))

    kpmp_genes = load_kpmp_genes()
    f25 = sorted(glob.glob(f"{DATA}/GSE250138/*_features.tsv.gz"))
    f30 = sorted(glob.glob(f"{DATA}/GSE304669/*_features.tsv"))
    g25 = load_prefix_genes(f25[0])
    g30 = load_prefix_genes(f30[0])
    print(f"[check] GSE250138 features identical across {len(f25)} samples: "
          f"{all(load_prefix_genes(f) == g25 for f in f25)}", flush=True)
    print(f"[check] GSE304669 features identical across {len(f30)} samples: "
          f"{all(load_prefix_genes(f) == g30 for f in f30)}", flush=True)
    common = kpmp_genes & g25 & g30
    up_c = [g for g in up if g in common]
    dn_c = [g for g in dn if g in common]
    print(f"[genes] KPMP {len(kpmp_genes)} · GSE250138 {len(g25)} · GSE304669 {len(g30)} · "
          f"common {len(common)}", flush=True)
    print(f"[sig  ] programme up {len(up)} -> {len(up_c)} · down {len(dn)} -> {len(dn_c)}", flush=True)
    pd.DataFrame(dict(
        item=["genes_kpmp", "genes_gse250138", "genes_gse304669", "genes_common",
              "prog_up_total", "prog_up_common", "prog_dn_total", "prog_dn_common"],
        value=[len(kpmp_genes), len(g25), len(g30), len(common), len(up), len(up_c), len(dn), len(dn_c)])
    ).to_csv(f"{OUT_T}/64c_common_gene_panel.csv", index=False)

    # ---- score the three cohorts in parallel
    res = Parallel(n_jobs=3)(delayed(score_cohort)(c, up_c, dn_c)
                             for c in ["KPMP", "GSE250138", "GSE304669"])
    sc = pd.concat(res, ignore_index=True)
    sc.to_csv(f"{OUT_T}/64c_common_signature_scores.csv", index=False)
    print(f"[score] {len(sc)} spots scored in {time.time() - t0:.0f}s", flush=True)

    # ---- attach to the tile indexes and run the transfer matrix
    k = pd.read_csv(f"{OUT_T}/56b_kpmp_tile_index.csv")[["gsm", "barcode"]].merge(
        sc[["gsm", "barcode", "y_common_resid"]], on=["gsm", "barcode"], how="left")
    g = pd.read_csv(f"{OUT_T}/57b_gse250138_tile_index.csv")
    g["gsm"] = g["accession"].str.split("_").str[0]
    g = g[["gsm", "barcode", "accession", "sample"]].merge(
        sc[["gsm", "barcode", "y_common_resid"]], on=["gsm", "barcode"], how="left")
    t = pd.read_csv(f"{OUT_T}/61b_gse304669_tile_index.csv")[["gsm", "barcode", "accession"]].merge(
        sc[["gsm", "barcode", "y_common_resid"]], on=["gsm", "barcode"], how="left")

    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    co = {}
    co["KPMP"] = dict(E=np.load(f"{OBJ}/GSE183456/feats/phikon_raw.npy").astype(np.float32),
                      y=k.y_common_resid.to_numpy(float),
                      sample=k.gsm.astype(str).to_numpy())
    co["GSE250138"] = dict(E=np.load(f"{OBJ}/GSE250138/feats/phikon_raw.npy").astype(np.float32),
                           y=g.y_common_resid.to_numpy(float),
                           sample=g.accession.astype(str).to_numpy())
    co["GSE304669"] = dict(E=np.load(f"{OBJ}/GSE304669/feats/phikon_raw.npy").astype(np.float32),
                           y=t.y_common_resid.to_numpy(float),
                           sample=t.accession.astype(str).to_numpy())
    for c in co:
        print(f"[y] {c:10s} n={len(co[c]['y'])} n_missing={int(np.isnan(co[c]['y']).sum())}", flush=True)

    rows = []
    for a in ["KPMP", "GSE250138", "GSE304669"]:
        sc_ = StandardScaler().fit(co[a]["E"])
        m = RidgeCV(alphas=ALPHAS).fit(sc_.transform(co[a]["E"]), co[a]["y"])
        for b in ["KPMP", "GSE250138", "GSE304669"]:
            if a == b:
                continue
            pred = m.predict(sc_.transform(co[b]["E"]))
            rows.append(dict(train=a, test=b, **metrics(co[b]["y"], pred, co[b]["sample"])))
            print(f"[xfer] {a:10s} -> {b:10s} per-sample "
                  f"{rows[-1]['spearman_per_sample_median']:+.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT_T}/64c_common_signature_transfer.csv", index=False)
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
