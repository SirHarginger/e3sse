"""Post hoc paper analyses, computed only from the completed production outputs.

Nothing here feeds back into a frozen stage: every quantity is descriptive and is
labelled post hoc in the manuscript.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SHORT = {
    "CHGNet-0.3.0": "CHGNet",
    "M3GNet-MP-2021.2.8-PES": "M3GNet-MP",
    "M3GNet-MatPES-PBE-v2025.1-PES": "M3GNet-MatPES",
    "MACE-MP-0-small-2023-12-10": "MACE-MP-0",
    "SevenNet-0-11July2024": "SevenNet-0",
    "SevenNet-omat": "SevenNet-OMat",
}


def load_hops(run: Path) -> pd.DataFrame:
    records = json.loads((run / "transfer/transfer_hop_records.json").read_text())
    frame = pd.DataFrame(records)
    frame["rho_F"] = [s.get("rho_F") for s in frame.pop("scores")]
    frame["model"] = frame["model"].map(SHORT)
    frame["raw_abs"] = (frame["raw_barrier_eV"] - frame["dft_barrier_eV"]).abs()
    frame["srt_abs"] = (frame["srt_material_eV"] - frame["dft_barrier_eV"]).abs()
    frame["gated_abs"] = np.where(frame["gate_passes"], frame["srt_abs"], frame["raw_abs"])
    return frame


def summarize_population(hops: pd.DataFrame) -> dict:
    out = {}
    for (population, model), g in hops.groupby(["population", "model"]):
        supported = g[g["srt_abs"].notna()]
        passed = supported[supported["gate_passes"]]
        failed = supported[~supported["gate_passes"]]
        out[f"{population}|{model}"] = {
            "hops": len(g),
            "systems": int(g["chemical_system"].nunique()),
            "materials": int(g["material_id"].nunique()),
            "srt_supported": len(supported),
            "gate_passed": len(passed),
            "raw_mae": float(g["raw_abs"].mean()),
            "raw_mae_on_supported": float(supported["raw_abs"].mean()),
            "srt_mae_ungated_supported": float(supported["srt_abs"].mean()),
            "correct_or_raw_mae": float(g["gated_abs"].mean()),
            "max_srt_abs_error": float(supported["srt_abs"].max()),
            "passed_raw_mae": float(passed["raw_abs"].mean()) if len(passed) else None,
            "passed_srt_mae": float(passed["srt_abs"].mean()) if len(passed) else None,
            "passed_max_srt_abs_error": float(passed["srt_abs"].max()) if len(passed) else None,
            "failed_raw_mae": float(failed["raw_abs"].mean()) if len(failed) else None,
            "failed_srt_mae": float(failed["srt_abs"].mean()) if len(failed) else None,
            "nonpositive_scale": int((supported["s_material"] <= 0).sum()),
            "min_scale": float(supported["s_material"].min()),
            "median_scale": float(supported["s_material"].median()),
        }
    return out


def leave_one_system_out(hops: pd.DataFrame) -> dict:
    out = {}
    primary = hops[hops["population"] == "primary"]
    for model, g in primary.groupby("model"):
        rho = {}
        for system in sorted(g["chemical_system"].unique()):
            k = g[g["chemical_system"] != system]
            rho[system] = float(1 - k["srt_abs"].mean() / k["raw_abs"].mean())
        full = float(1 - g["srt_abs"].mean() / g["raw_abs"].mean())
        low = min(rho, key=rho.get)
        high = max(rho, key=rho.get)
        by_system = g.groupby("chemical_system")[["raw_abs", "srt_abs"]].mean()
        out[model] = {
            "rho_srt": full, "min": rho[low], "min_without": low,
            "max": rho[high], "max_without": high,
            "hops_improved": int((g["srt_abs"] < g["raw_abs"]).sum()),
            "systems_improved": int((by_system["srt_abs"] < by_system["raw_abs"]).sum()),
        }
    return out


def force_criterion_vs_barrier(hops: pd.DataFrame) -> dict:
    """Does F/s lower the fitted force error (rho_F^2 < (1-s)/2), and did E/s help?"""

    soft = hops[(hops["population"] == "primary") & (hops["s_material"] < 1)
                & hops["srt_abs"].notna()]
    condition = soft["rho_F"] ** 2 < (1 - soft["s_material"]) / 2
    return {"softened_pairs": len(soft), "force_condition_met": int(condition.sum()),
            "barrier_error_reduced": int((soft["srt_abs"] < soft["raw_abs"]).sum()),
            "median_rho_F": float(soft["rho_F"].median())}


def reconstruct_weighted_selection(run: Path) -> dict:
    """Rebuild |R_{j->0}| and r* from recorded p-values, weights and predictions.

    p_j = (B_j + w_j) / (W + w_j) gives B_j, the calibration-null weight below unit j.
    No calibration barrier is read.
    """

    record = json.loads((run / "discovery_selection/discovery_selection.json").read_text())
    density = json.loads((run / "density_ratio/density_ratio.json").read_text())
    total = float(sum(density["calibration_weights"].values()))
    frame = pd.DataFrame(record["candidates"]).sort_values("deployed_prediction_eV")
    p = frame["conformal_p"].to_numpy()
    w = frame["weight"].to_numpy()
    prediction = frame["deployed_prediction_eV"].to_numpy()
    q, m = float(record["alpha"]), len(frame)
    below = p * (total + w) - w
    sizes = np.empty(m, dtype=int)
    for j in range(m):
        aux = np.delete((below + w[j] * (prediction[j] < prediction)) / (total + w[j]), j)
        ordered = np.sort(aux)
        sizes[j] = max(k for k in range(1, m + 1)
                       if k == 1 or 1 + np.searchsorted(ordered, q * k / m, side="right") >= k)
    first = p <= q * sizes / m
    r_star = next((r for r in range(m, 0, -1) if (first & (sizes <= r)).sum() >= r), 0)
    ordered = np.sort(p)
    passing = [k for k in range(1, m + 1) if ordered[k - 1] <= q * k / m]
    top = frame.assign(size=sizes, first=first).head(14)
    return {
        "m": m, "alpha": q, "total_calibration_weight": total,
        "min_monotonicity_violation": float(np.diff(below).min()),
        "first_step_passed": int(first.sum()), "r_star": int(r_star),
        "first_step_units": [
            {"unit": r.unit_id, "system": r.unit_key, "p": r.conformal_p,
             "prediction_eV": r.deployed_prediction_eV, "auxiliary_size": int(r.size)}
            for r in frame.assign(size=sizes)[first].itertuples()],
        "predicted_below_threshold": int((prediction < record["threshold_eV"]).sum()),
        "plain_bh_on_weighted_p_count": max(passing, default=0),
        "smallest_unweighted_p": 1 / (record["n_calibration"] + 1),
        "head": top[["unit_id", "deployed_prediction_eV", "conformal_p", "weight", "size",
                     "first"]].to_dict("records"),
    }


def relaxation_gap(run: Path) -> dict:
    d = pd.read_csv(run / "publication/derived/relaxed_vs_fixed_geometry.csv")["raw_difference_eV"]
    return {"hops": len(d), "median_eV": float(d.median()), "mean_eV": float(d.mean()),
            "median_abs_eV": float(d.abs().median()), "q25": float(d.quantile(0.25)),
            "q75": float(d.quantile(0.75)), "min": float(d.min()), "max": float(d.max()),
            "abs_above_0p5": int((d.abs() > 0.5).sum()), "lower_when_relaxed": int((d < 0).sum())}


def gate_error_counts(hops: pd.DataFrame) -> dict:
    """Errors above 1 eV in TM/U pairs with a defined corrected barrier."""
    pairs = hops[(hops.population != "primary") & hops.srt_abs.notna()]
    passed = pairs.gate_passes.astype(bool)
    return {"pairs": len(pairs), "passed": int(passed.sum()),
            "corrected_above_1eV": int((pairs.srt_abs > 1).sum()),
            "raw_above_1eV": int((pairs.raw_abs > 1).sum()),
            "gated_above_1eV": int((pairs.gated_abs > 1).sum()),
            "passed_corrected_above_1eV": int((pairs.srt_abs[passed] > 1).sum()),
            "passed_raw_above_1eV": int((pairs.raw_abs[passed] > 1).sum())}


def equal_weight_rho(hops: pd.DataFrame) -> dict:
    """rho_SRT when errors are first averaged within each system or material."""
    out = {}
    for model, rows in hops[hops.population == "primary"].groupby("model"):
        out[model] = {}
        for key in ("chemical_system", "material_id"):
            means = rows.groupby(key)[["raw_abs", "srt_abs"]].mean().mean()
            out[model][key] = float(1 - means.srt_abs / means.raw_abs)
    return out


def dose_response(hops: pd.DataFrame, study1: Path) -> dict:
    summary = pd.read_csv(study1 / "derived/study1_model_summary.csv")
    s_bar = summary[summary.population == "primary"].set_index("model").s_bar.rename(SHORT)
    totals = hops[hops.population == "primary"].groupby("model")[["raw_abs", "srt_abs"]].mean()
    rho = 1 - totals.srt_abs / totals.raw_abs
    softness = 1 - s_bar[rho.index]
    return {"n": len(rho), "slope": float(np.polyfit(softness, rho, 1)[0]),
            "spearman": float(softness.rank().corr(rho.rank()))}


def selection_design(run: Path, freeze: Path) -> dict:
    """Population, draw sizes and single-partition FDR of the selection study."""
    from e3sse.production.runners.study4 import repeat_split

    links = json.loads((freeze / "nebdft2k_partition_linkage.json").read_text())
    rows = links if isinstance(links, list) else next(
        v for v in links.values() if isinstance(v, list) and len(v) > 1000)
    hops = pd.DataFrame(rows)
    manifest = json.loads((freeze / "partition_manifest.json").read_text())
    population = manifest["primary_population"]["assignment_by_chemical_system"]
    primary = hops[hops.chemical_system_id.map(population) == "primary"]
    systems = set(primary.chemical_system_id)
    by_split = {k: set(v.chemical_system_id) for k, v in primary.groupby("published_split")}
    protocol = json.loads((freeze / "protocol.json").read_text())
    study4 = json.loads((run / "controlled_selection/study4_selection.json").read_text())
    slices = {r["repeat"]: r for r in study4["threshold_slices"]["CHGNet-0.3.0"]}
    partitions = []
    for part in manifest["repeated_partitions"]["partitions"]:
        split = repeat_split(protocol["protocol_id"], part["repeat_index"],
                             part["training_or_calibration_chemical_systems"],
                             part["test_chemical_systems"], 0.2)
        sides = {side: len(systems & set(split[side])) for side in ("calibration", "test", "threshold")}
        held = int(primary.chemical_system_id.isin(split["threshold"]).sum())
        assert held == slices[part["repeat_index"]]["threshold_units"]
        partitions.append({**sides, "threshold_hops": held})
    highest = {}
    for model, cells in study4["results"].items():
        for key, cell in cells.items():
            if not key.endswith("|BH"):
                continue
            setting = key.split("|", 1)[1]
            value = max(cell["realized_fdr"]["fdr_by_partition"].values())
            if value > highest.get(setting, (0,))[0]:
                highest[setting] = (value, SHORT[model], key.split("|")[0])
    return {"hops": len(primary), "chemical_systems": len(systems),
            "hops_by_split": primary.published_split.value_counts().to_dict(),
            "test_systems": len(by_split["test"]),
            "test_systems_also_in_train": len(by_split["test"] & by_split["train"]),
            "systems_per_draw": partitions, "highest_single_partition_fdr": highest}


def prospective_context(run: Path, freeze: Path) -> dict:
    units = pd.DataFrame(json.loads(
        (run / "development_population/population_manifest.json").read_text())["units"])
    tm = units.set_index("unit_id").tm_hubbard_u
    derived = run / "publication/derived"
    candidates = pd.read_csv(derived / "prospective_candidates.csv")
    calibration = pd.read_csv(derived / "relaxed_vs_fixed_geometry.csv")
    exact = units.set_index("unit_id").unit_hop_role == "rate_limiting_exact"
    dev = {e for edges in units[units.role == "development"].unit_edge_ids for e in edges}
    hops = load_hops(run).drop_duplicates("hop_id")
    ratio = json.loads((run / "density_ratio/density_ratio.json").read_text())
    return {"candidates": len(candidates),
            "candidates_tm_u": int(tm[candidates.unit_id].sum()),
            "calibration": len(calibration),
            "calibration_tm_u": int(tm[calibration.unit_id].sum()),
            "calibration_rate_limiting": int(exact[calibration.unit_id].sum()),
            "prediction_source": candidates.prediction_source.value_counts().to_dict(),
            "development_hops_in_test": int(hops.hop_id.isin(dev).sum()),
            "development_hops_in_primary_test": int(
                (hops.hop_id.isin(dev) & (hops.population == "primary")).sum()),
            "classifier_units": [ratio["classifier"]["n_p"], ratio["classifier"]["n_q"]],
            "classifier_auc_in_sample": ratio["diagnostics"]["in_sample_auc_slices"],
            "classifier_auc_out_of_sample":
                ratio["diagnostics"]["out_of_sample_auc_calibration_vs_pool"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--study1-dir", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hops = load_hops(args.run_dir)
    result = {
        "status": "post hoc; descriptive; not part of the frozen protocol",
        "populations": summarize_population(hops),
        "leave_one_system_out": leave_one_system_out(hops),
        "force_criterion": force_criterion_vs_barrier(hops),
        "weighted_selection": reconstruct_weighted_selection(args.run_dir),
        "relaxation_gap": relaxation_gap(args.run_dir),
        "gate_error_counts": gate_error_counts(hops),
        "equal_weight_rho": equal_weight_rho(hops),
        "dose_response": dose_response(hops, args.study1_dir),
        "selection_design": selection_design(args.run_dir, args.freeze_dir),
        "prospective_context": prospective_context(args.run_dir, args.freeze_dir),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
