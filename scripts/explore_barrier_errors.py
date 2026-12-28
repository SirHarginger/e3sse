"""Exploratory estimates behind the follow-up figures; nothing here is a confirmatory test.

Run ``confirm_barrier_findings.py external`` first with the same two arguments.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import confirm_barrier_findings as cb
import numpy as np
import pandas as pd
from check_robustness import composition


def median_ratio(columns: dict) -> float:
    return float(np.median(columns["top"]) / np.median(columns["bottom"]))


def by_charge_state(data: pd.DataFrame) -> dict:
    """SevenNet-OMat error for hosts of one metal in its d0 state and below it.

    Hosts whose formal charge cannot be solved, or lies above the d0 state, are counted but not compared.
    """
    metals = data.system.map(lambda s: sorted(set(s.split("-")) & cb.U_METALS))
    error = (data["SevenNet-OMat"] - data.dft).abs()
    out = {}
    for metal in ("V", "Cr", "Mo", "W"):
        alone = metals.map(lambda found, metal=metal: found == [metal])
        electrons = pd.Series({i: d_electrons(composition(data.edge_id[i]), metal) for i in data.index[alone]},
                              dtype=float).reindex(data.index)
        reduced = alone & (data.host == "mismatched") & (electrons > 0)
        out[metal] = {"matched": error[alone & (data.host == "matched")].round(6).tolist(),
                      "mismatched": error[reduced].round(6).tolist(),
                      "charge_not_solved": int((alone & (data.host == "mismatched") & ~reduced).sum())}
    return out


def d_electrons(atoms: Counter, metal: str) -> float:
    """Formal d count of the only U metal of a one-vacancy cell, by the balance of ``host_class``."""
    others = [e for e in atoms if e != metal]
    if any(e not in cb.CHARGE or e in cb.OPEN_SHELL for e in others):
        return np.nan
    return cb.VALENCE[metal] + (sum(cb.CHARGE[e] * atoms[e] for e in others) + 1) / atoms[metal]


def consensus(data: pd.DataFrame) -> dict:
    """Do MACE-MP-0 and SevenNet-0 agree with each other more than with DFT?"""
    out = {}
    for host in ("matched", "mismatched"):
        rows = data[data.host == host]
        between = (rows["MACE-MP-0"] - rows["SevenNet-0"]).abs()
        to_dft = ((rows["MACE-MP-0"] - rows.dft).abs() + (rows["SevenNet-0"] - rows.dft).abs()) / 2
        frame = pd.DataFrame({"system": rows.system, "top": between, "bottom": to_dft})
        out[host] = {"between_models_eV": float(between.median()),
                     "to_dft_eV": float(to_dft.median()),
                     "ratio": cb.report(frame, median_ratio, 0.0)}
    return out


def relaxation(data: pd.DataFrame) -> dict:
    """Error on the same hops at fixed DFT geometry and after ML-NEB relaxation."""
    known = data.set_index("edge_id")
    out = {}
    for name, key in cb.MODELS.items():
        records = json.loads((cb.RUN / "development_ml_neb/models" / key / "ml_neb_records.json")
                             .read_text())["records"]
        rows = [{"system": known.system[r["unit_id"]], "host": known.host[r["unit_id"]],
                 "fixed": abs(known[name][r["unit_id"]] - known.dft[r["unit_id"]]),
                 "relaxed": abs(r["barrier_eV"] - known.dft[r["unit_id"]])}
                for r in records if r["status"] == "converged" and r["unit_id"] in known.index]
        frame = pd.DataFrame(rows)
        frame["gap"] = frame.fixed - frame.relaxed
        out[name] = {}
        for host in ("matched", "mismatched"):
            part = frame[frame.host == host]
            out[name][host] = {
                "mae_fixed_eV": float(part.fixed.mean()), "mae_relaxed_eV": float(part.relaxed.mean()),
                "median_fixed_eV": float(part.fixed.median()),
                "median_relaxed_eV": float(part.relaxed.median()),
                "improvement": cb.report(part[["system", "gap"]], cb.mean_gap, 0.0),
                "fixed": part.fixed.round(6).tolist(), "relaxed": part.relaxed.round(6).tolist()}
    return out


def shift_or_constant(development: pd.DataFrame, paths: pd.DataFrame) -> dict:
    """Is the transferable correction a factor or a shift?"""
    matched = development[development.host == "matched"]
    constants = cb.frozen_constants(development)
    out = {}
    for name in cb.EXTERNAL:
        shift = float(np.median(matched.dft - matched[name]))
        rows = paths[["system", "dft"]].assign(constant=paths[name] * constants[name],
                                               shift=paths[name] + shift)
        out[name] = {"shift_eV": shift,
                     "mae_constant_eV": float((rows.constant - rows.dft).abs().mean()),
                     "mae_shift_eV": float((rows["shift"] - rows.dft).abs().mean()),
                     "shift_better_by": cb.report(cb.error_gap(rows, "shift", "constant"),
                                                  cb.mean_gap, 0.0)}
    return out


def mixed_cells(development: pd.DataFrame, paths: pd.DataFrame) -> dict:
    """Primary external test with the cells that hold both Li and Na, which the frozen code leaves out."""
    rows = paths[(paths.ion != "Na") & (paths.host == "matched") & paths.new_system]
    constants, out = cb.frozen_constants(development), {"paths": len(rows),
                                                        "systems": int(rows.system.nunique())}
    for name in cb.SOFT:
        scaled = rows.assign(corrected=rows[name] * constants[name])
        out[name] = cb.report(cb.error_gap(scaled, "corrected", name), cb.mean_gap, 0.0)
    return out


def force_scale_by_hop_set(development: pd.DataFrame) -> dict:
    """Raw, force-scaled and constant-scaled error on the frozen 25 test hops and the other matched ones."""
    test = cb.load_nebdft2k(("test",))
    records = pd.DataFrame(json.loads((cb.RUN / "transfer/transfer_hop_records.json").read_text()))
    constants = cb.frozen_constants(development)
    matched = test[test.host == "matched"]
    out = {"matched_test_hops_in_seen_systems": int(matched.system.isin(development.system).sum())}
    for name, key in cb.MODELS.items():
        model = records[records.model == key].set_index("hop_id")
        rows = test[test.host == "matched"].copy()
        for column in ("population", "s_material", "srt_material_eV", "gate_passes"):
            rows[column] = rows.edge_id.map(model[column])
        rows["scaled"] = rows.srt_material_eV.astype(float)
        rows["constant"] = rows[name] * constants[name]
        rows["gated"] = rows.scaled.where(rows.gate_passes.astype(bool), rows[name])
        frozen = rows.population == "primary"
        out[name] = {"smallest_scale": float(rows.s_material.min())}
        for label, part in (("frozen_primary", rows[frozen]), ("other_matched", rows[~frozen]),
                            ("all_matched", rows)):
            errors = {k: (part[c] - part.dft).abs() for k, c in
                      (("raw", name), ("force_scale", "scaled"), ("constant", "constant"),
                       ("gated", "gated"))}
            harm = cb.error_gap(part, name, "scaled")
            out[name][label] = {"force_scale_harm": cb.report(harm, cb.mean_gap, 0.0), "hops": len(part), "systems": int(part.system.nunique()),
                                **{f"mae_{k}_eV": float(v.mean()) for k, v in errors.items()},
                                **{f"median_{k}_eV": float(v.median()) for k, v in errors.items()}}
    return out


def candidate_classes(run: Path) -> dict:
    """Random pruning applied to the stored p-values of the real screen."""
    posthoc = json.loads((cb.OUT / "posthoc_results.json").read_text())["weighted_selection"]
    units = pd.DataFrame(posthoc["first_step_units"])
    draws = (np.arange(20_000) + 0.5) / 20_000
    sizes = units.auxiliary_size.to_numpy()
    kept = []
    for xi in draws:
        ordered = np.sort(xi * sizes)
        passing = np.nonzero(ordered <= np.arange(1, len(ordered) + 1))[0]
        kept.append(passing[-1] + 1 if passing.size else 0)
    has_metal = units.system.map(lambda s: bool(set(s[2:].split("-")) & cb.U_METALS))
    everyone = pd.read_csv(run / "publication/derived/prospective_candidates.csv").unit_key
    return {"nonempty_probability": float(np.mean(np.array(kept) > 0)),
            "list_sizes": {str(k): v for k, v in Counter(kept).items()},
            "eligible": len(units), "eligible_with_affected_metal": int(has_metal.sum()),
            "eligible_predicted_below_threshold": int((units.prediction_eV < cb.FAST_EV).sum()),
            "eligible_highest_prediction_eV": float(units.prediction_eV.max()),
            "candidates_with_affected_metal": int(everyone.map(
                lambda s: bool(set(s[2:].split("-")) & cb.U_METALS)).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    paths = cb.load_external(args.reference, args.results, "fp_static_on_dft_neb")
    paths.to_csv(cb.OUT / "followup_external_paths.csv", index=False)
    development = cb.load_nebdft2k(("train", "val"))
    primary = paths[(paths.ion == "Li") & (paths.host == "matched") & paths.new_system]
    result = {"charge_state": by_charge_state(development), "consensus": consensus(development),
              "relaxation": relaxation(development),
              "force_scale_by_hop_set": force_scale_by_hop_set(development),
              "external_shift_or_constant": shift_or_constant(development, primary),
              "external_with_mixed_cells": mixed_cells(development, paths),
              "random_pruning_on_screen": candidate_classes(cb.RUN)}
    (cb.OUT / "followup_explore.json").write_text(json.dumps(result, indent=2, default=int) + "\n")


if __name__ == "__main__":
    main()
