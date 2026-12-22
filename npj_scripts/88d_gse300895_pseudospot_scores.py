#!/usr/bin/env python3
"""
88d_gse300895_pseudospot_scores.py — human Visium HD cohort GSE300895 (3 patients with
idiopathic nephrotic syndrome: SSNS, FSGS, FR/SDNS; FFPE biopsies, Space Ranger 3.1.2,
2-um bins).

Why this cohort: a new HUMAN kidney deposit that never entered the AI arm, and the second
Visium HD deposit in the study (after GSE317226, 8-um bins).

A 2-um bin is sub-cellular, so bins are aggregated onto a 55-um-scale pseudo-spot exactly as
83b did for the 8-um GSE317226 grid, with the grid chosen so that GRID * bin_size = the Visium
55-um spot:
  * GSE317226: 8 um bins  -> GRID 7  (7 x 8  = 56 um);
  * GSE300895: 2 um bins  -> GRID 28 (28 x 2 = 56 um) — recorded, not implicit;
  * counts summed over member bins, pseudo-spot centre = mean of member-bin centres;
  * MIN_COUNTS 200 per pseudo-spot, in_tissue bins only (the parquet grid is 11.2 M rows of
    which 865,888 are in tissue — filtered in pyarrow, never loaded whole);
  * the frozen estimator: 760-gene 31c programme, UCell signed score, MAXRANK=1500, SEED
    tie-break, slope-only depth correction (mean preserved).

Annotations (deposit series matrix, parsed): patient (Patient1-3) and type
(SSNS / FSGS / FR/SDNS).

Outputs (prefix 88d_):
  npj_tables/88d_gse300895_pseudospot_scores.csv
  npj_tables/88d_gse300895_sample_summary.csv
Env : /home/meng/envs/spatial/bin/python (pyarrow + scipy). Seeds = 0.
Parallelism: joblib over the 3 patients (3 workers).
"""
from __future__ import annotations

import gzip
import os
import shutil
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.io
import scipy.sparse as sp
from scipy import stats

import os as _os, sys as _sys  # portable bootstrap: config.py lives next to this script
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from config import BASE, DATA, MAXRANK, UCELL_CHUNK, SEED  # noqa: E402
from geo_meta import read_series_matrix  # noqa: E402

OUT_T = f"{BASE}/npj_digital_medicine_manuscript/npj_tables"
GSE = f"{DATA}/GSE300895"
PROG = f"{BASE}/Tables/31c_conserved_program.csv"

GRID = 28                # 28 x 2 um bins = 56 um pseudo-spot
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


def plain(path):
    if not os.path.exists(path):
        with gzip.open(path + ".gz", "rb") as f_in, open(path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    return path


def process(prefix, meta, up, down, imm):
    mtx = scipy.io.mmread(plain(f"{GSE}/{prefix}_matrix.mtx")).tocsc()      # genes x bins
    bc = pd.read_csv(plain(f"{GSE}/{prefix}_barcodes.tsv"), header=None)[0].astype(str)
    feat = pd.read_csv(plain(f"{GSE}/{prefix}_features.tsv"), sep="\t", header=None)
    sym = feat[1].astype(str).to_numpy()

    pos = pq.read_table(plain(f"{GSE}/{prefix}_tissue_positions.parquet"),
                        filters=[("in_tissue", "==", 1)]).to_pandas()
    pos = pos.set_index("barcode").loc[bc.to_numpy()]
    assert len(pos) == len(bc), f"{prefix}: positions {len(pos)} vs barcodes {len(bc)}"

    C = sp.csr_matrix(mtx.T.astype(np.float32))                            # bins x genes
    key = pd.Series([f"{a}_{b}" for a, b in zip(pos["array_row"].to_numpy() // GRID,
                                                pos["array_col"].to_numpy() // GRID)])
    codes, uniq = pd.factorize(key)
    G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))),
                      shape=(len(uniq), len(codes)))
    Cp = (G @ C).tocsr()                                                   # pseudo x genes
    tot = np.asarray(Cp.sum(1)).ravel().astype(np.float64)
    keep = tot >= MIN_COUNTS_SPOT
    Cp, tot = Cp[keep], tot[keep]
    centre = (pd.DataFrame({"g": key.to_numpy(), "r": pos["pxl_row_in_fullres"].to_numpy(),
                            "c": pos["pxl_col_in_fullres"].to_numpy(),
                            "ar": pos["array_row"].to_numpy(), "ac": pos["array_col"].to_numpy()})
              .groupby("g").mean())
    centre = centre.loc[[u for u, k in zip(uniq, keep) if k]]

    s2i = {s: i for i, s in enumerate(sym)}
    u_f = [g for g in up if g in s2i]
    d_f = [g for g in down if g in s2i]
    im = [g for g in imm if g in s2i]

    def mask(gl):
        m = np.zeros(Cp.shape[1], bool)
        m[[s2i[g] for g in gl]] = True
        return m

    su, sd, si = ucell_pair(Cp, [mask(u_f), mask(d_f), mask(im)])
    full = (su - sd).astype(np.float64)
    lc = np.log1p(tot)
    b = np.polyfit(lc, full, 1)[0]
    full_r = full - b * (lc - lc.mean())
    ng = np.asarray((Cp > 0).sum(1)).ravel().astype(np.int32)

    gsm, sample = prefix.split("_", 1)
    out = pd.DataFrame({
        "accession": prefix, "gsm": gsm, "sample": sample,
        "donor": meta["patient"], "condition": meta["type"],
        "barcode": centre.index.to_numpy(),
        "array_row": centre["ar"].to_numpy(), "array_col": centre["ac"].to_numpy(),
        "pxl_row": centre["r"].to_numpy(), "pxl_col": centre["c"].to_numpy(),
        "total_counts": tot, "n_genes": ng,
        "score_full": full, "score_full_resid": full_r, "score_immune": si.astype(np.float64),
        "n_up": len(u_f), "n_down": len(d_f),
    })
    summ = dict(accession=prefix, gsm=gsm, sample=sample, donor=meta["patient"],
                condition=meta["type"], grid=GRID, bin_size_um=2.0,
                n_bins_in_tissue=int(len(bc)), n_pseudospots=int(len(full)),
                n_up=len(u_f), n_down=len(d_f), n_immune=len(im),
                mean_score=round(float(full.mean()), 4),
                mean_score_resid=round(float(full_r.mean()), 4),
                sd_score_resid=round(float(full_r.std()), 4),
                depth_rho=round(float(stats.spearmanr(full, lc).statistic), 3))
    print(f"[{prefix}] bins={len(bc):7d} pseudospots={len(full):5d} up={len(u_f)} dn={len(d_f)} "
          f"mean={full.mean():+.4f} depth_rho={summ['depth_rho']:+.2f}", flush=True)
    return out, summ


def main():
    t0 = time.time()
    prog = pd.read_csv(PROG)
    UP = sorted(set(prog.loc[prog.human_meta_t > 0, "gene"].astype(str)))
    DN = sorted(set(prog.loc[prog.human_meta_t < 0, "gene"].astype(str)))
    print(f"[prog] human up={len(UP)} down={len(DN)}; GRID={GRID} x 2 um", flush=True)

    series, ann = read_series_matrix(f"{GSE}/GSE300895_series_matrix.txt.gz")
    print(f"[in] series: {series.get('title', '')[:70]}", flush=True)

    prefixes = sorted({f.split("_matrix.mtx")[0] for f in os.listdir(GSE)
                       if f.endswith("_matrix.mtx.gz")})
    metad = {}
    for pfx in prefixes:
        gsm, sample = pfx.split("_", 1)
        row = ann.loc[gsm]
        patient = row["title"].split(",")[0].strip()          # "Patient1"
        metad[pfx] = dict(patient=patient, type=row["type"])
    print(f"[meta] patients={[m['patient'] for m in metad.values()]} "
          f"types={[m['type'] for m in metad.values()]}", flush=True)

    from joblib import Parallel, delayed
    out = Parallel(n_jobs=3)(delayed(process)(p, metad[p], UP, DN, IMMUNE) for p in prefixes)
    spots = pd.concat([o[0] for o in out], ignore_index=True)
    summ = pd.DataFrame([o[1] for o in out])

    spots.to_csv(f"{OUT_T}/88d_gse300895_pseudospot_scores.csv", index=False)
    summ.to_csv(f"{OUT_T}/88d_gse300895_sample_summary.csv", index=False)
    print("\n" + summ[["sample", "donor", "condition", "n_bins_in_tissue", "n_pseudospots",
                       "n_up", "n_down", "mean_score_resid", "depth_rho"]].to_string(index=False))
    print(f"\n[out] {len(spots)} pseudo-spots, {spots['sample'].nunique()} biopsies, "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
