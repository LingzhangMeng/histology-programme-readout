#!/usr/bin/env python3
"""
88c_gse206306_spot_scores.py — human Visium cohort GSE206306 ("A spatial transcriptomic atlas of
the human kidney papilla", stone disease; 7 slides, 12 kidneys): spot-level programme scores with
the frozen estimator.

Why this cohort: a new HUMAN kidney deposit that never entered the AI arm. Sample 1 is a
Reference kidney; the rest carry calcium-oxalate / brushite stone disease — and several slides
pool two or three donor kidneys on one capture area, so the donor labels come from the
deposit's own barcode manifest (orig.ident), never hand-typed.

Pipeline
  1. extract each `<GSM>_*.tar.gz` once into `0_Dataset/GSE206306/extracted/`
     (<sample>/outs/filtered_feature_bc_matrix.h5 + outs/spatial/tissue_positions_list.csv);
  2. read the 10x h5 (h5py), keep spots that are in_tissue and have >= MIN_COUNTS_SPOT 200 UMIs;
  3. 760-gene 31c programme (human symbols, no ortholog step), UCell signed score, MAXRANK=1500,
     SEED tie-break, slope-only depth correction (mean preserved) — same estimator as 77a/88a;
  4. donor per spot = `orig.ident` of the sample's manifest CSV (assert: every in-tissue spot has
     a donor label, and the manifest barcode count equals the h5 barcode count).

Annotations (deposit series matrix, parsed — never hand-typed):
  * disease : Reference | Calcium Oxalate | … (per slide)
  * donor   : per spot from the manifest (e.g. KRP449 / KRP440 on the same slide)

Outputs (prefix 88c_):
  npj_tables/88c_gse206306_spot_scores.csv
  npj_tables/88c_gse206306_sample_summary.csv
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
Parallelism: joblib over the 7 slides (4 workers).
"""
from __future__ import annotations

import gzip
import h5py
import os
import tarfile
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, UCELL_CHUNK, SEED  # noqa: E402
from geo_meta import read_series_matrix  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
GSE = f"{DATA}/GSE206306"
EXT = f"{GSE}/extracted"
PROG = f"{BASE}/Tables/31c_conserved_program.csv"

MIN_COUNTS_SPOT = 200
IMMUNE = ["PTPRC", "C1QA", "C1QB", "C1QC", "CD14", "LYZ", "TYROBP", "FCER1G", "CD74", "AIF1", "CTSS"]


def ucell_pair(csr, masks, maxrank=MAXRANK, chunk=UCELL_CHUNK, seed=SEED):
    """UCell normalised U statistic for several signature masks; ranks each spot ONCE."""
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


def read_10x_h5(path):
    """Return (CSR spots x genes, barcodes, symbols) from a filtered_feature_bc_matrix.h5."""
    with h5py.File(path, "r") as f:
        g = f["matrix"]
        shape = tuple(g["shape"][:])
        data = g["data"][:].astype(np.float32)
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        barcodes = np.array([b.decode() for b in g["barcodes"][:]])
        sym = np.array([s.decode() for s in g["features"]["name"][:]])
    M = sp.csc_matrix((data, indices, indptr), shape=shape)     # genes x spots
    return sp.csr_matrix(M.T), barcodes, sym


def ensure_extracted():
    """Extract every GSM tar.gz once; return [(gsm, unit_name, base_dir), ...] where base_dir
    holds `filtered_feature_bc_matrix.h5` and `spatial/`.

    Two deposit shapes exist:
      * GSM6250307-6250310: <sample>/outs/{h5, spatial/...}          (one kidney per slide)
      * GSM7166168-7166170: nested <kidney>.tar.gz  ->  {h5, spatial/...}  (2-3 kidneys per slide)
    """
    os.makedirs(EXT, exist_ok=True)
    units = []
    for fn in sorted(os.listdir(GSE)):
        if not fn.endswith(".tar.gz"):
            continue
        gsm = fn.split("_", 1)[0]
        with tarfile.open(os.path.join(GSE, fn), "r:gz") as tf:
            names = [m.name for m in tf.getmembers() if m.name.strip()]
            nested = sorted({n.split("/")[0] for n in names if n.endswith(".tar.gz")})
            if nested:
                for n in nested:                                     # nested per-kidney archives
                    unit = n[:-len(".tar.gz")]
                    target = os.path.join(EXT, unit)
                    if not os.path.isdir(target):
                        member = tf.extractfile(n)
                        with tarfile.open(fileobj=member, mode="r:gz") as sub:
                            sub.extractall(target, filter="data")
                    units.append((gsm, unit, target))
            else:
                top = sorted({n.split("/")[0] for n in names})
                if "filtered_feature_bc_matrix.h5" in top:           # flat: h5 + spatial/ at top
                    unit = fn[:-len(".tar.gz")]
                    unit = unit.split("_geo_", 1)[1] if "_geo_" in unit else unit
                    target = os.path.join(EXT, unit)
                    if not os.path.isdir(target):
                        tf.extractall(target, filter="data")
                    units.append((gsm, unit, target))
                else:                                                # <sample>/outs/...
                    assert len(top) == 1, f"{fn}: expected 1 top-level dir, got {top}"
                    target = os.path.join(EXT, top[0])
                    if not os.path.isdir(target):
                        tf.extractall(EXT, filter="data")
                    units.append((gsm, top[0], os.path.join(target, "outs")))
    return units


def read_manifest(gsm):
    """orig.ident per barcode from the sample's manifest CSV (handles the pooled slides)."""
    fn = [f for f in os.listdir(GSE) if f.startswith(gsm) and "_manifest_" in f]
    assert len(fn) == 1, f"{gsm}: {len(fn)} manifest files"
    with gzip.open(os.path.join(GSE, fn[0]), "rt") as fh:
        man = pd.read_csv(fh)
    return dict(zip(man["Barcodes"].astype(str), man["orig.ident"].astype(str)))


def process(gsm, sample_dir, base, meta, up, down, imm):
    C, bc, sym = read_10x_h5(os.path.join(base, "filtered_feature_bc_matrix.h5"))
    pos = pd.read_csv(os.path.join(base, "spatial", "tissue_positions_list.csv"), header=None)
    pos.columns = ["barcode", "in_tissue", "array_row", "array_col",
                   "pxl_row_in_fullres", "pxl_col_in_fullres"]
    pos = pos.set_index("barcode")
    common = pd.Index(bc).intersection(pos.index)
    C = C[pd.Index(bc).get_indexer(common)]
    pos = pos.loc[common]

    man = read_manifest(gsm)

    tot = np.asarray(C.sum(1)).ravel().astype(np.float64)
    keep = (tot >= MIN_COUNTS_SPOT) & (pos["in_tissue"].to_numpy() == 1)
    C, pos, tot = C[keep], pos.iloc[np.where(keep)[0]], tot[keep]
    donors = np.array([man.get(b, "NA") for b in pos.index])
    n_unlab = int((donors == "NA").sum())
    assert (donors != "NA").sum() >= 100, \
        f"{gsm}/{sample_dir}: only {(donors != 'NA').sum()} spots carry a manifest donor"
    if C.shape[0] < 100:
        print(f"[{gsm}] SKIP: {C.shape[0]} spots after QC", flush=True)
        return None, None

    s2i = {s: i for i, s in enumerate(sym)}
    u_f = [g for g in up if g in s2i]
    d_f = [g for g in down if g in s2i]
    im = [g for g in imm if g in s2i]

    def mask(gl):
        m = np.zeros(C.shape[1], bool)
        m[[s2i[g] for g in gl]] = True
        return m

    su, sd, si = ucell_pair(C, [mask(u_f), mask(d_f), mask(im)])
    full = (su - sd).astype(np.float64)
    lc = np.log1p(tot)
    lc0 = lc - lc.mean()
    b = np.polyfit(lc, full, 1)[0]
    full_r = full - b * lc0

    ng = np.asarray((C > 0).sum(1)).ravel().astype(np.int32)
    spots = pd.DataFrame({
        "accession": sample_dir, "gsm": gsm, "sample": sample_dir, "donor": donors,
        "disease": meta["disease"],
        "barcode": pos.index.to_numpy(),
        "array_row": pos["array_row"].to_numpy(int), "array_col": pos["array_col"].to_numpy(int),
        "pxl_row": pos["pxl_row_in_fullres"].to_numpy(float),
        "pxl_col": pos["pxl_col_in_fullres"].to_numpy(float),
        "total_counts": tot, "n_genes": ng,
        "score_full": full, "score_full_resid": full_r, "score_immune": si.astype(np.float64),
        "n_up": len(u_f), "n_down": len(d_f),
    })
    summ = dict(accession=sample_dir, gsm=gsm, sample=sample_dir,
                donors=";".join(sorted(set(donors))), n_donors=len(set(donors) - {"NA"}),
                n_unlabelled=n_unlab,
                disease=meta["disease"], n_spots=int(len(full)),
                n_up=len(u_f), n_down=len(d_f), n_immune=len(im),
                mean_score=round(float(full.mean()), 4),
                mean_score_resid=round(float(full_r.mean()), 4),
                sd_score_resid=round(float(full_r.std()), 4),
                depth_rho=round(float(stats.spearmanr(full, lc).statistic), 3))
    print(f"[{gsm}] {sample_dir:38s} spots={len(full):5d} donors={summ['donors']:16s} "
          f"up={len(u_f)} dn={len(d_f)} mean={full.mean():+.4f} "
          f"depth_rho={summ['depth_rho']:+.2f}", flush=True)
    return spots, summ


def main():
    t0 = time.time()
    prog = pd.read_csv(PROG)
    UP = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    DN = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))
    print(f"[prog] human up={len(UP)} down={len(DN)}", flush=True)

    series, ann = read_series_matrix(f"{GSE}/GSE206306_series_matrix.txt.gz")
    print(f"[in] series: {series.get('title', '')[:70]}", flush=True)
    dirs = ensure_extracted()
    print(f"[in] {len(dirs)} slides/units from {len({d[0] for d in dirs})} GSMs; "
          f"e.g. {dirs[0][1]}", flush=True)

    from joblib import Parallel, delayed
    out = Parallel(n_jobs=4)(
        delayed(process)(gsm, unit, base,
                         dict(disease=ann.loc[gsm, "disease"]), UP, DN, IMMUNE)
        for gsm, unit, base in dirs)
    spots = pd.concat([o[0] for o in out if o[0] is not None], ignore_index=True)
    summ = pd.DataFrame([o[1] for o in out if o[1] is not None])

    spots.to_csv(f"{OUT_T}/88c_gse206306_spot_scores.csv", index=False)
    summ.to_csv(f"{OUT_T}/88c_gse206306_sample_summary.csv", index=False)
    print("\n" + summ[["sample", "donors", "disease", "n_spots", "n_up", "n_down",
                       "mean_score_resid", "depth_rho"]].to_string(index=False))
    print(f"\n[out] {len(spots)} spots, {spots['sample'].nunique()} slides, "
          f"{spots.loc[spots['donor'] != 'NA', 'donor'].nunique()} labelled kidneys, "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
