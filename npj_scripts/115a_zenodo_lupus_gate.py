#!/usr/bin/env python3
"""
115a_zenodo_lupus_gate.py — metadata/technical gate for Zenodo 15868389 spatial H5AD.

Audits observation annotations, sampled matrix representation, spatial coordinates, embedded images and
scale factors. Does not score the kidney programme, fit a model or inspect a model outcome. Env: spatial
Python; backed AnnData and bounded 500-row matrix samples; no parallel workers needed.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from config import NPJ_OBJ, OUT_T

SOURCE = Path(NPJ_OBJ) / "Zenodo15868389" / "lupus_spatial_output.h5ad"
EXPECTED_BYTES = 259194238
EXPECTED_MD5 = "a928cc03aeff9fecec07cd98a5690623"
SAMPLE_ROWS = 500
OUT_T = Path(OUT_T)
KEY_METADATA = re.compile(r"sample|donor|patient|individual|condition|disease|group|library|batch|tissue|diagnos", re.I)


def matrix_sample_summary(matrix) -> dict:
    value = matrix[:min(SAMPLE_ROWS, matrix.shape[0])]
    if hasattr(value, "toarray"):
        value = value.toarray()
    value = np.asarray(value)
    finite = np.isfinite(value)
    return {
        "sample_rows": int(value.shape[0]),
        "sample_columns": int(value.shape[1]),
        "dtype": str(value.dtype),
        "all_finite": bool(finite.all()),
        "minimum": float(np.nanmin(value)),
        "maximum": float(np.nanmax(value)),
        "nonnegative": bool((value >= 0).all()),
        "integer_valued": bool(np.equal(value, np.floor(value)).all()),
    }


def main():
    assert SOURCE.exists() and SOURCE.stat().st_size == EXPECTED_BYTES
    md5 = hashlib.md5(SOURCE.read_bytes()).hexdigest()
    assert md5 == EXPECTED_MD5
    sha256 = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    data = ad.read_h5ad(SOURCE, backed="r")
    assert data.n_obs > 0 and data.n_vars > 0

    metadata_rows = []
    for column in data.obs.columns:
        values = data.obs[column].astype(str)
        counts = values.value_counts(dropna=False)
        for value, count in counts.head(100).items():
            metadata_rows.append({"field": column, "n_unique": int(counts.size),
                                  "value": value, "count": int(count),
                                  "key_identity_field": bool(KEY_METADATA.search(column))})
    pd.DataFrame(metadata_rows).to_csv(OUT_T / "115a_zenodo15868389_obs_metadata_summary.csv", index=False)
    obs_columns = list(data.obs.columns)
    identity_columns = [x for x in obs_columns if KEY_METADATA.search(x)]

    matrices = {"X": matrix_sample_summary(data.X)}
    for layer in data.layers.keys():
        matrices[f"layer:{layer}"] = matrix_sample_summary(data.layers[layer])
    if data.raw is not None:
        matrices["raw.X"] = matrix_sample_summary(data.raw.X)
    pd.DataFrame([{"matrix": name, **values} for name, values in matrices.items()]).to_csv(
        OUT_T / "115a_zenodo15868389_matrix_qc.csv", index=False)

    spatial_rows = []
    spatial_uns = data.uns.get("spatial", {})
    for library in spatial_uns.keys():
        entry = spatial_uns[library]
        images = entry.get("images", {})
        scalefactors = entry.get("scalefactors", {})
        spatial_rows.append({
            "library": library,
            "image_keys": ";".join(images.keys()),
            "image_shapes": ";".join(f"{key}:{getattr(value, 'shape', None)}" for key, value in images.items()),
            "scalefactor_keys": ";".join(scalefactors.keys()),
            "scalefactors": json.dumps({key: value for key, value in scalefactors.items()}, default=str),
        })
    pd.DataFrame(spatial_rows).to_csv(OUT_T / "115a_zenodo15868389_spatial_libraries.csv", index=False)

    coordinate_summary = {}
    for key in data.obsm.keys():
        value = data.obsm[key]
        array = np.asarray(value)
        coordinate_summary[key] = {"shape": list(array.shape), "dtype": str(array.dtype)}
        if array.ndim == 2 and array.shape[1] == 2 and np.issubdtype(array.dtype, np.number):
            coordinate_summary[key].update(minimum=np.min(array, axis=0).tolist(),
                                           maximum=np.max(array, axis=0).tolist())

    summary = {
        "audited_at": datetime.now().astimezone().isoformat(),
        "source": str(SOURCE),
        "source_bytes": SOURCE.stat().st_size,
        "source_md5": md5,
        "source_sha256": sha256,
        "n_obs": int(data.n_obs),
        "n_vars": int(data.n_vars),
        "obs_columns": obs_columns,
        "identity_columns": identity_columns,
        "var_columns": list(data.var.columns),
        "var_index_examples": list(map(str, data.var_names[:30])),
        "layers": list(data.layers.keys()),
        "obsm": coordinate_summary,
        "uns_keys": list(data.uns.keys()),
        "raw_present": data.raw is not None,
        "n_spatial_libraries": len(spatial_rows),
        "matrix_samples": matrices,
        "programme_scores_computed": False,
        "model_outcomes_inspected": False,
        "status": "TECHNICAL_AUDIT_COMPLETE_MANUAL_G1_G2_REQUIRED",
    }
    (OUT_T / "115a_zenodo15868389_gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\nIdentity metadata:")
    print(data.obs[identity_columns].astype(str).value_counts().head(100).to_string())
    print("\nSpatial libraries:")
    print(pd.DataFrame(spatial_rows).to_string(index=False))


if __name__ == "__main__":
    main()
