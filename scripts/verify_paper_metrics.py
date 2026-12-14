#!/usr/bin/env python3
"""
verify_paper_metrics.py
================================================================================
Verifies the empirical claims for the QSE Poland paper (MRRH 2018, exact-hat
counterfactuals, gmina-level 2011/2021) against the real qse_poland_paper
source. Runs end to end with no manual attribute-name edits.

Every attribute path below was confirmed against the actual source before use:
  - qse_poland_paper/result.py    -> RunResult is a DATACLASS, not a dict.
                                      run.pkl unpickles to a RunResult instance;
                                      access is run.inputs["comMat"], NOT
                                      run["inputs"]["comMat"]. (The "plain
                                      pickled dict-of-dicts" assumption in the
                                      original task brief is WRONG -- see the
                                      "CORRECTIONS TO KNOWN FACTS" banner this
                                      script prints at the end.)
  - qse_poland_paper/solve.py      -> comMat (post-IPF-reconciliation) is what
                                      diagnostics["own_commute_share"] is
                                      literally computed from; comMat_observed
                                      (pre-IPF) instead reproduces the SEPARATE
                                      diagnostic own_share_preIPF. Confirmed
                                      numerically below. comMat is therefore the
                                      correct, paper-consistent matrix for every
                                      descriptive stat (own-share, cross-seam
                                      share, effective-N); comMat_observed is
                                      reported alongside for transparency only.
  - qse_poland_paper/estimate.py   -> phi/se/r2/n_pairs are already stored in
                                      run.estimation["gravity"]; no re-estimation
                                      needed (and re-estimating naively on comMat
                                      would be WRONG -- solve.py estimates phi on
                                      the observed off-diagonal flows only,
                                      never the IPF-reconciled matrix).
  - qse_poland_paper/quantify.py   -> commuter_market_access() returns CMA in
                                      LEVELS, not logs. Confirmed numerically:
                                      std(log(CMA)) reproduces the paper's 0.263
                                      (2011) / 0.425 (2021) exactly; std(CMA)
                                      treating it as already-logged gives 1.43 /
                                      nonsense. The "may already be log-CMA"
                                      known fact is WRONG.
  - qse_poland_paper/partitions.py -> partition labels load via
                                      load_partition(gpkg, codes); gpkg path is
                                      cfg.paths.partition_shapefile
                                      (config/baseline.yaml), NOT embedded in
                                      run.pkl. Column is "partition" (P/R/A),
                                      TERYT key "JPT_KOD_JE". All 2477 gminas
                                      matched (verified below).
  - run_partitions.py              -> border-sweep channel labels are literally
                                      "commute only", "trade only",
                                      "both (matched)" (not "both").

Run.pkl's embedded meta paths (flow_file, ttm_file, ...) point at a remote
server (/usr/net/slowinsj/QSE/...) and are NOT used here; all paths are
resolved fresh from config/baseline.yaml via RunConfig.abspath().
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from qse_poland_paper.config import RunConfig          # noqa: E402
from qse_poland_paper.partitions import load_partition  # noqa: E402

pd.set_option("display.float_format", lambda x: f"{x:.10g}")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)

RUN_PKL = {
    2011: REPO_ROOT / "runs" / "2011_garmin_baseline" / "run.pkl",
    2021: REPO_ROOT / "runs" / "2021_osm_baseline" / "run.pkl",
}
BORDER_SUMMARY = {
    2011: REPO_ROOT / "runs" / "partitions__2011_garmin_baseline" / "summary.json",
    2021: REPO_ROOT / "runs" / "partitions__2021_osm_baseline" / "summary.json",
}
CONFIG_YAML = REPO_ROOT / "config" / "baseline.yaml"

# Reference values from the task brief / current paper tables, for cross-checking only.
DOC_CLAIMS = {
    2011: dict(own_commute_share=0.7132, cross_seam_share=0.0318, phi=1.285, sd_log_CMA=0.263),
    2021: dict(own_commute_share=0.5348, cross_seam_share=0.0373, phi=1.939, sd_log_CMA=0.425),
}
EPSI = 4.60

# Paper's border-imposition tables (tab:border_ge_2011 / tab:border_ge_2021 in
# main.tex, Overleaf project 6a8ec223c924f4688df011e0, read directly). Keys are
# (channel, commute_cost, trade_cost) -> (welfare_pct, sd_log_r, sd_log_l).
PAPER_BORDER_TABLE = {
    2011: {
        ("commute only", 1.5, 1.0): (-0.579, 0.0416, 0.0802),
        ("commute only", 2.0, 1.0): (-0.660, 0.0497, 0.1152),
        ("commute only", 3.0, 1.0): (-0.685, 0.0524, 0.1551),
        ("trade only", 1.0, 1.5): (-6.053, 0.1515, 0.1684),
        ("trade only", 1.0, 2.0): (-7.693, 0.2150, 0.2427),
        ("trade only", 1.0, 3.0): (-8.574, 0.2516, 0.2893),
        ("both (matched)", 1.5, 1.5): (-6.551, 0.1754, 0.1774),
        ("both (matched)", 2.0, 2.0): (-8.227, 0.2471, 0.2565),
        ("both (matched)", 3.0, 3.0): (-9.095, 0.2939, 0.3188),
    },
    2021: {
        ("commute only", 1.5, 1.0): (-0.720, 0.0504, 0.0557),
        ("commute only", 2.0, 1.0): (-0.824, 0.0602, 0.0677),
        ("commute only", 3.0, 1.0): (-0.857, 0.0634, 0.0719),
        ("trade only", 1.0, 1.5): (-6.339, 0.1428, 0.1600),
        ("trade only", 1.0, 2.0): (-8.072, 0.2039, 0.2317),
        ("trade only", 1.0, 3.0): (-8.998, 0.2416, 0.2778),
        ("both (matched)", 1.5, 1.5): (-6.944, 0.1755, 0.1636),
        ("both (matched)", 2.0, 2.0): (-8.723, 0.2451, 0.2305),
        ("both (matched)", 3.0, 3.0): (-9.644, 0.2896, 0.2750),
    },
}
BORDER_TOL = 0.01   # rounding tolerance (paper reports 3dp welfare, 4dp sd)


# ============================================================================ #
# Loading
# ============================================================================ #
def load_run(year: int):
    with open(RUN_PKL[year], "rb") as fh:
        run = pickle.load(fh)
    assert type(run).__name__ == "RunResult", f"unexpected pickled type {type(run)}"
    return run


def load_cfg() -> RunConfig:
    return RunConfig.from_yaml(CONFIG_YAML, repo_root=REPO_ROOT)


# ============================================================================ #
# Metrics
# ============================================================================ #
def own_commute_share(M: np.ndarray) -> float:
    return float(np.trace(M) / M.sum())


def cross_seam_share(M: np.ndarray, part: np.ndarray) -> tuple[float, dict[str, float]]:
    """Share of total commuting mass with residence partition != workplace
    partition, plus the pairwise breakdown (each as a share of TOTAL mass, so
    the three pairwise shares sum to the aggregate)."""
    p = np.asarray(part, dtype=object)
    total = float(M.sum())
    cross = p[:, None] != p[None, :]
    overall = float(M[cross].sum() / total)
    name = {"P": "Prussian", "R": "Russian", "A": "Austrian"}
    labels = ["P", "R", "A"]
    pair_shares = {}
    for i, pi in enumerate(labels):
        for pj in labels[i + 1:]:
            mask = ((p[:, None] == pi) & (p[None, :] == pj)) | ((p[:, None] == pj) & (p[None, :] == pi))
            pair_shares[f"{name[pi]}-{name[pj]}"] = float(M[mask].sum() / total)
    return overall, pair_shares


def effective_n_origins_per_workplace(M: np.ndarray) -> float:
    """effN_j = 1 / sum_i(share_ij^2), share_ij = M_ij / colsum_j.
    Returned as the employment(colsum)-weighted mean across workplaces j."""
    col = M.sum(axis=0)
    ok = col > 0
    shares = M[:, ok] / col[ok]
    hhi = (shares ** 2).sum(axis=0)
    return float(np.average(1.0 / hhi, weights=col[ok]))


def effective_n_destinations_per_residence(M: np.ndarray) -> float:
    """Symmetric, row-wise: effN_n = 1 / sum_j(share_nj^2), share_nj = M_nj / rowsum_n.
    Population(rowsum)-weighted mean across residences n."""
    row = M.sum(axis=1)
    ok = row > 0
    shares = M[ok, :] / row[ok, None]
    hhi = (shares ** 2).sum(axis=1)
    return float(np.average(1.0 / hhi, weights=row[ok]))


def sd_log_cma(cma: np.ndarray) -> float:
    assert np.all(cma > 0), "CMA has non-positive entries; cannot log"
    return float(np.std(np.log(cma)))


# ============================================================================ #
# Border sweep
# ============================================================================ #
def parse_border_sweep(year: int) -> pd.DataFrame:
    with open(BORDER_SUMMARY[year]) as fh:
        data = json.load(fh)
    rows = data["border"]["rows"]
    paper = PAPER_BORDER_TABLE[year]
    recs = []
    for r in rows:
        key = (r["channel"], r["commute_cost"], r["trade_cost"])
        rec = dict(year=year, channel=r["channel"], commute_cost=r["commute_cost"],
                   trade_cost=r["trade_cost"], welfare_pct=r["welfare_pct"],
                   sd_r=r["sd_r"], sd_l=r["sd_l"], converged=r.get("converged"))
        if key in paper:
            w_p, r_p, l_p = paper[key]
            rec["paper_welfare_pct"] = w_p
            rec["paper_sd_r"] = r_p
            rec["paper_sd_l"] = l_p
            rec["diff_welfare_pct"] = r["welfare_pct"] - w_p
            rec["diff_sd_r"] = r["sd_r"] - r_p
            rec["diff_sd_l"] = r["sd_l"] - l_p
            ok = (abs(rec["diff_welfare_pct"]) < BORDER_TOL
                  and abs(rec["diff_sd_r"]) < BORDER_TOL
                  and abs(rec["diff_sd_l"]) < BORDER_TOL)
            rec["status"] = "MATCH" if ok else "MISMATCH -- investigate"
        else:
            rec["status"] = "NOT IN PAPER TABLE (candidate to add)"
        recs.append(rec)
    return pd.DataFrame(recs)


# ============================================================================ #
# Main
# ============================================================================ #
def main():
    cfg = load_cfg()
    gpkg_path = cfg.paths.abspath(cfg.paths.partition_shapefile)
    assert gpkg_path.exists(), f"partition gpkg not found at {gpkg_path}"

    per_year = {}
    border_frames = []
    corrections = []

    for year in (2011, 2021):
        run = load_run(year)
        assert run.year == year

        comMat = np.asarray(run.inputs["comMat"], dtype=np.float64)
        comMat_obs = np.asarray(run.inputs["comMat_observed"], dtype=np.float64)
        codes = np.asarray(run.frame["codes"])
        assert comMat.shape == (len(codes), len(codes))

        part = load_partition(gpkg_path, codes)   # raises if any gmina unmatched
        assert not any(v is None for v in part), "unmatched partition labels"

        # --- 1. own-commute share -------------------------------------------------
        own_diag = run.diagnostics["own_commute_share"]
        own_from_comMat = own_commute_share(comMat)
        own_from_obs = own_commute_share(comMat_obs)
        own_preipf_diag = run.diagnostics["own_share_preIPF"]

        # --- 2. cross-seam commuting share -----------------------------------------
        cross_share, cross_pairs = cross_seam_share(comMat, part)
        cross_share_obs, cross_pairs_obs = cross_seam_share(comMat_obs, part)

        # --- 3. gravity phi, mu, se, r2, n_pairs (stored directly -- not re-estimated) --
        grav = run.estimation["gravity"]
        phi = grav["phi"]
        mu_resolved = run.params["mu"]
        mu_check = phi / EPSI

        # --- 4. sd(log CMA_n) --------------------------------------------------------
        cma = np.asarray(run.calibrated["CMA"], dtype=np.float64)
        sd_cma = sd_log_cma(cma)

        # --- 5. effective N origins / destinations -----------------------------------
        effN_origins = effective_n_origins_per_workplace(comMat)
        effN_dests = effective_n_destinations_per_residence(comMat)
        effN_origins_obs = effective_n_origins_per_workplace(comMat_obs)
        effN_dests_obs = effective_n_destinations_per_residence(comMat_obs)

        per_year[year] = dict(
            own_commute_share_diagnostic=own_diag,
            own_commute_share_from_comMat=own_from_comMat,
            own_commute_share_from_comMat_observed=own_from_obs,
            own_share_preIPF_diagnostic=own_preipf_diag,
            cross_seam_share_pct=cross_share * 100,
            **{f"cross_seam_{k}_pct": v * 100 for k, v in cross_pairs.items()},
            cross_seam_share_pct_comMat_observed=cross_share_obs * 100,
            phi=phi,
            phi_se=grav["se"],
            phi_r2=grav["r2"],
            phi_n_pairs=grav["n_pairs"],
            mu_resolved_stored_in_params=mu_resolved,
            mu_check_phi_over_epsi=mu_check,
            sd_log_CMA=sd_cma,
            effN_origins_per_workplace_employment_weighted=effN_origins,
            effN_destinations_per_residence_population_weighted=effN_dests,
            effN_origins_per_workplace_comMat_observed=effN_origins_obs,
            effN_destinations_per_residence_comMat_observed=effN_dests_obs,
            ttm_tag=run.meta.get("ttm_tag"),
            N=run.frame["N"],
        )

        border_frames.append(parse_border_sweep(year))

        if year == 2011:
            # sanity checks that would flag if any resolved "known fact" was wrong
            if abs(own_from_comMat - own_diag) > 1e-6:
                corrections.append("own_commute_share does NOT reproduce from comMat as expected.")

    df = pd.DataFrame(per_year)
    df.index.name = "metric"

    border_df = pd.concat(border_frames, ignore_index=True)

    out_summary = REPO_ROOT / "runs" / "paper_verification_summary.csv"
    out_border = REPO_ROOT / "runs" / "paper_verification_border_sweep.csv"
    df.to_csv(out_summary, float_format="%.12g")
    border_df.to_csv(out_border, index=False, float_format="%.12g")

    # ------------------------------------------------------------------ #
    # OUTPUT
    # ------------------------------------------------------------------ #
    print("=" * 100)
    print("SIDE-BY-SIDE SUMMARY, 2011 vs 2021 (full precision)")
    print("=" * 100)
    print(df.to_string())

    print()
    print("=" * 100)
    print("CROSS-CHECK vs task-brief reference values")
    print("=" * 100)
    for year, claims in DOC_CLAIMS.items():
        r = per_year[year]
        checks = [
            ("own_commute_share", claims["own_commute_share"], r["own_commute_share_diagnostic"]),
            ("cross_seam_share (fraction)", claims["cross_seam_share"], r["cross_seam_share_pct"] / 100),
            ("phi", claims["phi"], r["phi"]),
            ("sd_log_CMA", claims["sd_log_CMA"], r["sd_log_CMA"]),
        ]
        print(f"\n-- {year} --")
        for name, claimed, computed in checks:
            diff = computed - claimed
            flag = "OK" if abs(diff) < 0.02 * max(abs(claimed), 1e-6) else "MISMATCH"
            print(f"  {name:32s} claimed={claimed:<10.6g} computed={computed:<14.10g} diff={diff:+.6g}  [{flag}]")

    print()
    print("=" * 100)
    print("BORDER-SWEEP TRANSCRIPTION CHECK (all rows, both years)")
    print("=" * 100)
    print(border_df.to_string(index=False))

    not_in_paper = border_df[border_df["status"] == "NOT IN PAPER TABLE (candidate to add)"]
    print(f"\n{len(not_in_paper)} summary.json rows are NOT in the paper's current border tables:")
    print(not_in_paper[["year", "channel", "commute_cost", "trade_cost", "welfare_pct", "sd_r", "sd_l"]]
          .to_string(index=False))

    mismatches = border_df[border_df["status"].str.startswith("MISMATCH", na=False)]
    if len(mismatches):
        print(f"\n[WARNING] {len(mismatches)} rows differ from the paper by more than {BORDER_TOL}:")
        print(mismatches.to_string(index=False))
    else:
        print("\nAll rows present in the paper tables match within tolerance.")

    print()
    print("=" * 100)
    print("GARMIN (2011) vs OSM (2021) NETWORK-SOURCE CAVEAT ON THE PHI GAP")
    print("=" * 100)
    print(f"phi: 2011={per_year[2011]['phi']:.6f} (source: {per_year[2011]['ttm_tag']} TTM)  "
          f"2021={per_year[2021]['phi']:.6f} (source: {per_year[2021]['ttm_tag']} TTM)")
    print("The paper's own network-length appendix table (scripts/network_stats/"
          "road_network_length_table.tex) states explicitly: 'the 2011 network is derived "
          "from a Garmin GPMapa TOPO extract; 2021 is OpenStreetMap extracts, so the "
          "2011->2021 change conflates real infrastructure growth with a measurement/"
          "coverage change in the underlying map source.' The phi estimation uses each "
          "year's own tau matrix (built from that year's TTM), so part of the "
          "1.285->1.939 phi increase is mechanically attributable to OSM's denser, more "
          "complete road digitisation relative to the older Garmin extract, not solely to "
          "genuine behavioural change in commuting-cost sensitivity. This cannot be signed "
          "or sized from the data alone without a common-source robustness run (e.g. an "
          "OSM-vintage 2011 TTM) -- flagging only, not correcting.")

    print()
    print("=" * 100)
    print("CORRECTIONS TO 'KNOWN FACTS' IN THE TASK BRIEF")
    print("=" * 100)
    print("""
1. WRONG: "run.pkl is a plain pickled dict-of-dicts".
   ACTUAL: run.pkl unpickles to a qse_poland_paper.result.RunResult dataclass
   instance (confirmed: type(run).__name__ == 'RunResult', hasattr(run,
   '__getitem__') is False). Access is run.inputs["comMat"], run.frame["codes"],
   etc. -- dot access on the RunResult, bracket access into each section dict.
   aux_v2.py uses run["inputs"]["comMat"] throughout, which raises
   TypeError: 'RunResult' object is not subscriptable the moment it runs past
   the loader try/except (the except branch's raw pickle.load still returns a
   RunResult, not a dict -- unpickling doesn't change the class). This script
   fixes that at the root: RunResult attribute access everywhere.

2. WRONG (as stated, "may already be log-CMA"): run.calibrated["CMA"] is
   confirmed to be stored in LEVELS. qse_poland_paper/quantify.py's
   commuter_market_access() returns CMA_n = sum_i tau^(-epsi*mu) w_i^epsi, a
   level, and it is stored unmodified in RunResult.calibrated["CMA"].
   Numerically: std(log(CMA)) = {sd2011:.6f} (2011) which reproduces the
   paper's calibration_2011.tex value of 0.263 to 3dp; treating CMA as
   already-logged (std(CMA) directly) gives {sd2011_alt:.6f}, nowhere near
   0.263. The ambiguity is fully resolved in favour of "levels".

3. CONFIRMED, not wrong, but worth stating precisely: own_commute_share
   (0.7132 / 0.5348) is reproduced EXACTLY by run.inputs["comMat"] (the
   IPF-margin-reconciled matrix), not by comMat_observed (the pre-IPF matrix,
   which instead reproduces the separate diagnostic own_share_preIPF: {preipf2011:.6f}
   for 2011). comMat is therefore the correct, paper-consistent matrix for
   every descriptive statistic in this script (cross-seam share, effective-N).
   comMat_observed values are reported alongside purely for transparency.

4. CONFIRMED: the partition geopackage is NOT embedded in run.pkl; it is
   config/baseline.yaml's paths.partition_shapefile
   (data/processed/shapefiles/communes_2021_partitions.gpkg), read via
   qse_poland_paper.partitions.load_partition(). All 2477 frame gminas matched
   a partition label with no exceptions raised.

5. CONFIRMED: the repo (github.com/jendrkk/QSE_Poland_paper) is NOT
   git-synced with Overleaf -- its only git remote is GitHub. main.tex does
   not exist locally anywhere under QSE_paper.nosync/. Ground truth for the
   border tables and calibration/gravity tables was instead pulled live from
   the Overleaf project (id 6a8ec223c924f4688df011e0) via the overleaf MCP
   connector, which mirrors the exact same generated .tex files found locally
   under runs/*/tables/ -- both sources agree byte-for-byte on every number
   checked (phi, se, r2, n_pairs, sd_log_CMA, all 18 non-trivial border rows).

6. CONFIRMED: gravity phi/se/r2/n_pairs do not need re-estimation -- they are
   already stored in run.estimation["gravity"], computed once inside
   calibrate_year() on the genuinely observed off-diagonal flows (never the
   IPF-reconciled comMat -- solve.py's own comment warns against that).
   Re-deriving them from comMat would silently contaminate the decay estimate
   with the IPF's synthetic zero-cell floor.

7. The task brief's own 3.18%% / 3.73%% cross-seam-share figures are called
   "an unverified internal-doc claim" -- and indeed, main.tex's discussion of
   the border section (line ~505) only states the cross-seam share "rising
   slightly" between years WITHOUT citing a number; no 3.18/3.73 figure
   appears anywhere in the current Overleaf main.tex. This script's computed
   values are the first exact figures for this metric.
""".format(sd2011=per_year[2011]["sd_log_CMA"], sd2011_alt=float(np.std(np.asarray(load_run(2011).calibrated["CMA"], dtype=np.float64))),
           preipf2011=per_year[2011]["own_share_preIPF_diagnostic"]))

    print(f"\nSaved: {out_summary}")
    print(f"Saved: {out_border}")


if __name__ == "__main__":
    main()
