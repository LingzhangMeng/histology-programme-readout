#!/usr/bin/env python3
"""
77a_gse307817_spot_scores.py — NEW, never-used human cohort: GSE307817 spot-level programme
scores (Visium FFPE kidney, 12 sections from 5 tissue blocks, DKD/MEF2C study).

This is the external validation cohort for the fixed DAN recipe (76b): a human kidney Visium
cohort that has NOT been used anywhere in the development.

Same estimator and QC as 56a/57a/60a/61a (frozen recipe):
  * UCell signed programme score (760-gene 31c programme, up − down), MAXRANK=1500,
    random tie-break from SEED, maxU = n*MAXRANK bound;
  * slope-only depth correction with a centred log-count covariate (mean preserved);
  * MIN_COUNTS_SPOT = 200.

Annotations (GEO series matrix, 2026-12-18):
  * 12 GSMs, 5 blocks: V10S15-103 (4 sections), V42N07-395 (2), V42D20-364 (2), V42N07-339 (2),
    V42N07-399 (2) → donor = block id;
  2026-12-28: publication Table S1 subsequently verified 12 distinct subjects on these five physical slides;
  `117a_gse307817_publication_donors.py` supplies the corrected subject map. The original block map below is
  retained to reproduce frozen outputs, not as the current biological donor annotation.
  * the deposit has NO disease / clinical annotation (only `tissue: Kidney`,
    `source: Nephrectomy|Biopsy`) → disease contrast is not available at sample level.

Outputs (prefix 77a_):
  Tables/77a_gse307817_spot_scores.csv
  Tables/77a_gse307817_sample_summary.csv
Env : /home/meng/envs/sidish_env/bin/python. Seeds = 0.
"""
from __future__ import annotations

import gzip
import os
import shutil
import time

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, UCELL_CHUNK, SEED  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
GSE = f"{DATA}/GSE307817/extracted"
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


def ensure_plain(prefix, suffix):
    """Return the decompressed path for <prefix><suffix>; decompress the .gz if needed."""
    plain = os.path.join(GSE, prefix + suffix)
    if not os.path.exists(plain):
        src = plain + ".gz"
        with gzip.open(src, "rb") as f_in, open(plain, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    return plain


def process(prefix):
    mtx = scipy.io.mmread(ensure_plain(prefix, "_matrix.mtx")).tocsc()            # genes x spots
    bc = pd.read_csv(ensure_plain(prefix, "_barcodes.tsv"), header=None)[0].astype(str).to_numpy()
    feat = pd.read_csv(ensure_plain(prefix, "_features.tsv"), sep="\t", header=None)
    sym = feat[1].astype(str).to_numpy()

    C = sp.csr_matrix(mtx.T.astype(np.float32))                                   # spots x genes
    pos = pd.read_csv(ensure_plain(prefix, "_tissue_positions.csv"))
    pos = pos.set_index("barcode")
    common = pd.Index(bc).intersection(pos.index)
    bi = pd.Index(bc).get_indexer(common)
    C = C[bi]
    pos = pos.loc[common]

    tot = np.asarray(C.sum(1)).ravel().astype(np.float64)
    keep = tot >= MIN_COUNTS_SPOT
    C, pos, tot = C[keep], pos.iloc[np.where(keep)[0]], tot[keep]
    if C.shape[0] < 100:
        print(f"[{prefix}] SKIP: {C.shape[0]} spots after QC", flush=True)
        return None, None

    s2i = {s: i for i, s in enumerate(sym)}
    u_f = [g for g in UP if g in s2i]
    d_f = [g for g in DN if g in s2i]
    im = [g for g in IMMUNE if g in s2i]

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
    gsm = prefix.split("_")[0]
    sample = prefix.split("_", 1)[1]
    donor = sample.split("_")[0]                     # tissue block id, e.g. V10S15-103
    spots = pd.DataFrame({
        "accession": prefix, "gsm": gsm, "sample": sample, "donor": donor,
        "condition": donor,
        "barcode": pos.index.to_numpy(),
        "array_row": pos["array_row"].to_numpy(int), "array_col": pos["array_col"].to_numpy(int),
        "pxl_row": pos["pxl_row_in_fullres"].to_numpy(float),
        "pxl_col": pos["pxl_col_in_fullres"].to_numpy(float),
        "total_counts": tot, "n_genes": ng,
        "score_full": full, "score_full_resid": full_r, "score_immune": si.astype(np.float64),
    })
    summ = dict(accession=prefix, gsm=gsm, sample=sample, donor=donor,
                n_spots=int(len(full)), n_up=len(u_f), n_down=len(d_f),
                mean_score=round(float(full.mean()), 4),
                mean_score_resid=round(float(full_r.mean()), 4),
                sd_score_resid=round(float(full_r.std()), 4),
                depth_rho=round(float(stats.spearmanr(full, lc).statistic), 3))
    print(f"[{prefix}] spots={len(full):5d} up={len(u_f)} dn={len(d_f)} "
          f"mean={full.mean():+.4f} sd={full_r.std():.4f} depth_rho={summ['depth_rho']:+.2f}",
          flush=True)
    return spots, summ


def main():
    t0 = time.time()
    prog = pd.read_csv(PROG)
    global UP, DN
    UP = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    DN = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))
    print(f"[in] programme up={len(UP)} down={len(DN)}", flush=True)

    prefixes = sorted({f.split("_scalefactors_json")[0] for f in os.listdir(GSE)
                       if f.endswith("_scalefactors_json.json.gz")})
    print(f"[in] {len(prefixes)} samples", flush=True)

    from joblib import Parallel, delayed
    out = Parallel(n_jobs=4)(delayed(process)(p) for p in prefixes)
    spots = pd.concat([o[0] for o in out if o[0] is not None], ignore_index=True)
    summ = pd.DataFrame([o[1] for o in out if o[1] is not None])

    spots.to_csv(f"{OUT_T}/77a_gse307817_spot_scores.csv", index=False)
    summ.to_csv(f"{OUT_T}/77a_gse307817_sample_summary.csv", index=False)
    print("\n" + summ.to_string(index=False))
    print(f"\n[out] {len(spots)} spots, {spots.accession.nunique()} samples, "
          f"{spots.donor.nunique()} blocks, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
