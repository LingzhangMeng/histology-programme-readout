#!/usr/bin/env python3
"""
124a_ln_upcr_power_planning.py — simulation-based donor-level power sensitivity for LN/UPCR.

Planning only: no clinical data or observed outcome is used. Independent donor pairs are generated under
bivariate-normal scenarios, and a right-sided Spearman test is simulated at alpha=0.05. The effect range is
sensitivity input, not a selected clinical threshold. No post-hoc power is calculated for the completed cohort.
Env: /home/meng/envs/sidish_env/bin/python. Parallelism: not needed; sequential small-matrix simulations.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import fig_common as FC

OUT_T = Path(FC.OUT_T)
STEM = "124a_ln_upcr_power_curve"
N_GRID = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100]
RHO_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
N_NULL = 50000
N_ALT = 10000
N_CHECK = 10000
ALPHA = 0.05
SEED = 0


def spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    rx = np.argsort(np.argsort(x, axis=1), axis=1).astype(float)
    ry = np.argsort(np.argsort(y, axis=1), axis=1).astype(float)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    return ((rx * ry).sum(axis=1) /
            np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1)))


def independent_pairs(n: int, count: int, rng: np.random.Generator):
    x = rng.normal(size=(count, n))
    y = rng.normal(size=(count, n))
    return spearman(x, y)


def alternative_pairs(n: int, count: int, rho: float, rng: np.random.Generator):
    x = rng.normal(size=(count, n))
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=(count, n))
    return spearman(x, y)


def wilson(successes: int, total: int) -> tuple[float, float, float]:
    z = 1.959963984540054
    estimate = successes / total
    denominator = 1 + z ** 2 / total
    centre = (estimate + z ** 2 / (2 * total)) / denominator
    half = z * np.sqrt(estimate * (1 - estimate) / total + z ** 2 / (4 * total ** 2)) / denominator
    return estimate, centre - half, centre + half


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    null_checks = []
    for n in N_GRID:
        calibration = independent_pairs(n, N_NULL, rng)
        critical = np.quantile(calibration, 1 - ALPHA, method="higher")
        null_check = independent_pairs(n, N_CHECK, rng)
        null_rejection = float(np.mean(null_check >= critical))
        null_checks.append(null_rejection)
        for rho in RHO_GRID:
            alternative = alternative_pairs(n, N_ALT, rho, rng)
            successes = int(np.sum(alternative >= critical))
            power, lo, hi = wilson(successes, N_ALT)
            rows.append({
                "n_donors": n,
                "assumed_spearman_rho": rho,
                "critical_rho_right_sided": critical,
                "null_rejection_check": null_rejection,
                "power": power,
                "power_mc_ci_lo": lo,
                "power_mc_ci_hi": hi,
                "n_alt_simulations": N_ALT,
                "n_null_calibration": N_NULL,
                "seed": SEED,
            })
        print(f"n={n}: null rejection={null_rejection:.4f}", flush=True)
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT_T / "124a_ln_upcr_power_curve.csv", index=False)

    summaries = []
    for rho in RHO_GRID:
        subset = curve[curve.assumed_spearman_rho == rho]
        result = {"assumed_spearman_rho": rho}
        for target in [0.80, 0.90]:
            passing = subset[subset.power >= target]
            n = int(passing.n_donors.min()) if len(passing) else None
            key = f"n_{int(target * 100)}"
            result[key] = n
            result[f"{key}_with_20pct_unusable"] = int(np.ceil(n / 0.8)) if n is not None else None
        result["effect_selected_for_protocol"] = False
        summaries.append(result)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT_T / "124a_ln_upcr_power_summary.csv", index=False)

    FC.journal_style(7.0)
    fig, ax = FC.plt.subplots(figsize=(7.2, 4.2))
    colours = FC.CP["science"] + FC.CP["jama"]
    for rho, colour in zip(RHO_GRID, colours):
        subset = curve[curve.assumed_spearman_rho == rho]
        ax.plot(subset.n_donors, subset.power, "-o", ms=3, lw=1.0, color=colour,
                label=f"{rho:.1f}")
    ax.axhline(0.80, color="0.4", lw=0.7, ls="--", label="80% power")
    ax.axhline(0.90, color="0.2", lw=0.7, ls=":", label="90% power")
    ax.set(xlabel="independent LN donors", ylabel="power (one-sided Spearman, α=0.05)",
           ylim=(0, 1.03), xlim=(8, 102))
    ax.set_xticks(N_GRID)
    ax.tick_params(axis="x", labelsize=5.8)
    FC.nice_axes(ax)
    FC.despine_legend(ax, fontsize=5.8, loc="lower right", ncol=2)
    FC.save(fig, STEM, tight=False, title="Planning-only power sensitivity for an independent LN/UPCR cohort")

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "planning_only": True,
        "clinical_outcomes_used": False,
        "post_hoc_observed_power": False,
        "design": "independent donors; one-sided positive Spearman association",
        "alpha": ALPHA,
        "seed": SEED,
        "n_grid": N_GRID,
        "rho_grid": RHO_GRID,
        "n_null_calibration_per_n": N_NULL,
        "n_alternative_simulations_per_n_rho": N_ALT,
        "n_null_check_per_n": N_CHECK,
        "null_rejection_min": min(null_checks),
        "null_rejection_max": max(null_checks),
        "data_generating_model": "bivariate normal via y=rho*x+sqrt(1-rho^2)*independent normal; no ties",
        "effect_selected_for_protocol": False,
        "multiple_testing_adjustment": "none for the single primary test; secondary endpoints are not powered here",
        "missingness_adjustment": "optional scenario adds 20% unusable/missing donors; not an observed attrition estimate",
    }
    (OUT_T / "124a_ln_upcr_power_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
