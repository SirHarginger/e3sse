"""Robustness checks of the barrier findings, added after review; all post hoc.

    python scripts/check_robustness.py --results MAIN.json ADDITIONAL.json

The two files are the FP-DeErr ion-migration results (Zenodo, 10.5281/zenodo.25470466). The external
DFT barriers are read from outputs/paper/followup_external_paths.csv, written by explore_barrier_errors.py.
Nothing is refitted on test data unless the output says so.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import confirm_barrier_findings as cb
import numpy as np
import pandas as pd

np.seterr(divide="ignore")  # a flat ML profile has zero weight in the weighted median

ANIONS = ("O", "F", "S", "Cl", "Br", "I", "N")
RESAMPLES = 2_000
SHARES = (0.05, 0.095, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0)
STATIC, RELAXED = "fp_static_on_dft_neb", "full_fp_neb"


def composition(hop: str) -> Counter:
    with open(cb.NEB / f"{hop}_relaxed.xyz") as handle:
        n = int(handle.readline())
        handle.readline()
        return Counter(handle.readline().split()[0] for _ in range(n))


def load(splits: tuple[str, ...]) -> pd.DataFrame:
    data = cb.load_nebdft2k(splits)
    atoms = [composition(h) for h in data.edge_id]
    metals = [len(set(a) & cb.U_METALS) for a in atoms]
    charged = [all(e in cb.CHARGE and e not in cb.OPEN_SHELL for e in a if e not in cb.U_METALS)
               for a in atoms]
    data["element_host"] = np.where(np.array(metals) > 0, "mismatched", "matched")
    data["by_default"] = [h == "mismatched" and (n > 1 or not c)
                          for h, n, c in zip(data.host, metals, charged, strict=True)]
    data["unchecked_metal"] = [h == "matched" and bool(set(a) & (cb.OPEN_SHELL - cb.U_METALS))
                               for h, a in zip(data.host, atoms, strict=True)]
    data["d0"] = (data.host == "matched") & (np.array(metals) > 0)
    data["anion"] = [next((e for e in ANIONS if e in a), "other") for a in atoms]
    data["material"] = data.edge_id.str.rsplit("_", n=5).str[0]
    return data


def interval(data: pd.DataFrame, statistic) -> list[float]:
    """95% percentile interval under resampling of whole chemical systems."""
    rng = np.random.default_rng(0)
    groups = list(data.reset_index(drop=True).groupby("system").indices.values())
    values = [statistic(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]))
              for _ in range(RESAMPLES)]
    return np.nanquantile(values, [0.025, 0.975]).tolist()


def slope(data: pd.DataFrame, model: str) -> dict:
    x, y = data[model].to_numpy(), data.dft.to_numpy()
    return {"constant": cb.absolute_slope(x, y),
            "ci95": interval(data, lambda r: cb.absolute_slope(x[r], y[r])),
            "hops": len(data), "systems": int(data.system.nunique())}


def class_ratio(data: pd.DataFrame, column: str, model: str) -> dict:
    aside = {"f-block"} if column == "element_host" else {"f-block", "d6"}
    data = data[~data.host.isin(aside)]
    error, bad = (data[model] - data.dft).abs().to_numpy(), (data[column] == "mismatched").to_numpy()

    def ratio(r):
        high, low = error[r][bad[r]], error[r][~bad[r]]
        return np.median(high) / np.median(low) if high.size and low.size else np.nan

    return {"ratio": float(ratio(np.arange(len(data)))), "ci95": interval(data, ratio),
            "median_mismatched_eV": float(np.median(error[bad])),
            "median_matched_eV": float(np.median(error[~bad])),
            "hops": [int(bad.sum()), int((~bad).sum())]}


def least_absolute_line(x: np.ndarray, y: np.ndarray, start: float) -> np.ndarray:
    from scipy.optimize import minimize
    fits = [minimize(lambda p: np.abs(p[0] * x + p[1] - y).mean(), s, method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-9})
            for s in ([start, 0.0], [1.0, 0.1])]
    return min(fits, key=lambda f: f.fun).x


def constant_against_raw(data: pd.DataFrame, model: str, constant: float) -> dict:
    scaled = data.assign(corrected=data[model] * constant)
    raw, corrected = (data[model] - data.dft).abs(), (scaled.corrected - data.dft).abs()
    return {"hops": len(data), "mae_raw_eV": float(raw.mean()), "mae_corrected_eV": float(corrected.mean()),
            "improved": int((corrected < raw).sum()),
            "reduction": cb.report(cb.error_gap(scaled, "corrected", model), cb.mean_gap, 0.0)}


def nebdft2k() -> dict:
    development, test = load(("train", "val")), load(("test",))
    matched = development[development.host == "matched"].reset_index(drop=True)
    good, bad = (test[test.host == h].reset_index(drop=True) for h in ("matched", "mismatched"))
    constants = cb.frozen_constants(development)
    out = {
        "counts": {"test_mismatched_by_default": int(test.by_default.sum()),
                   "test_matched_with_unchecked_metal": int(test.unchecked_metal.sum()),
                   "test_matched_d0_hops": int(test.d0.sum()),
                   "test_matched_d0_materials": int(test[test.d0].material.nunique()),
                   "development_d0_hops": int(development.d0.sum()),
                   "development_d0_materials": int(development[development.d0].material.nunique())},
        "class_ratio": {m: {"charge_rule": class_ratio(test, "host", m),
                            "element_rule": class_ratio(test, "element_host", m),
                            "without_default_hosts": class_ratio(test[~test.by_default], "host", m),
                            "without_unchecked_metals": class_ratio(test[~test.unchecked_metal], "host", m)}
                        for m in cb.MODELS},
        "sign_in_mismatched_test_hosts": {
            m: {"share_overpredicted": float((bad[m] > bad.dft).mean()),
                "median_error_eV": float((bad[m] - bad.dft).median())} for m in cb.MODELS},
        "constants": {m: {"all": slope(matched, m),
                          **{a: slope(matched[matched.anion == a], m) for a in ("O", "S", "N")}}
                      for m in cb.MODELS}}
    everything = pd.concat([development, test])
    without = everything[(everything.host == "mismatched") & ~everything.system.str.split("-").map(
        lambda elements: bool({"O", "F"} & set(elements)))]
    out["counts"]["mismatched_hops_without_O_or_F"] = [len(without), int((everything.host == "mismatched").sum())]
    out["class_ratio_after_constant"] = {
        m: class_ratio(test.assign(**{m: test[m] * constants[m]}), "host", m) for m in cb.MODELS}
    sizes = {"DFT barrier": good.dft < cb.FAST_EV, "SevenNet-OMat prediction": good["SevenNet-OMat"] < cb.FAST_EV}
    out["constant_by_barrier_size"] = {
        f"{name} {side} 0.5 eV": {m: constant_against_raw(good[mask], m, constants[m]) for m in cb.SOFT}
        for name, low in sizes.items() for side, mask in (("below", low), ("from", ~low))}
    out["constant_in_mismatched_test_hosts"], out["baselines"] = {}, {}
    rng = np.random.default_rng(0)
    systems = list(matched.groupby("system").indices.values())
    for m in cb.SOFT:
        scaled = bad.assign(corrected=bad[m] * constants[m])
        out["constant_in_mismatched_test_hosts"][m] = {
            "mae_raw_eV": float((bad[m] - bad.dft).abs().mean()),
            "mae_corrected_eV": float((scaled.corrected - bad.dft).abs().mean()),
            "reduction": cb.report(cb.error_gap(scaled, "corrected", m), cb.mean_gap, 0.0)}
        x, y, new, truth = matched[m].to_numpy(), matched.dft.to_numpy(), good[m], good.dft
        line = least_absolute_line(x, y, constants[m])
        family = {a: cb.absolute_slope(p[m].to_numpy(), p.dft.to_numpy())
                  for a, p in matched.groupby("anion") if len(p) >= 15}
        predictions = {"raw": new, "constant": new * constants[m],
                       "shift": new + float(np.median(y - x)), "line": line[0] * new + line[1],
                       "constant_per_anion": new * good.anion.map(family).fillna(constants[m])}
        curve = {}
        for n in (5, 10, 20, 50):
            errors = []
            for _ in range(500):
                rows = [rng.choice(systems[i]) for i in rng.choice(len(systems), n, replace=False)]
                errors.append((new * cb.absolute_slope(x[rows], y[rows]) - truth).abs().mean())
            curve[n] = {"median_mae_eV": float(np.median(errors)), "p90_mae_eV": float(np.quantile(errors, 0.9))}
        out["baselines"][m] = {"mae_eV": {k: float((v - truth).abs().mean()) for k, v in predictions.items()},
                               "line": line.tolist(), "one_hop_from_n_systems": curve}
    return out


def read_results(path: Path) -> tuple[list[dict], dict[str, Counter]]:
    """Barrier of every published potential on every path, and the cell compositions."""
    rows, cells = [], {}
    for model, entry in json.loads(path.read_text())["models"].items():
        for protocol in (STATIC, RELAXED):
            for key, item in entry[protocol]["pathways"].items():
                images = item.get("images") or item.get("final_fp_neb_images") or {}
                energies = [i["fp_energy_total_eV"] for i in images.values()]
                usable = (item.get("neb_status", {}).get("neb_converged", True) and energies
                          and all(e is not None for e in energies))
                rows.append({"model": model, "protocol": protocol, "path": key,
                             "barrier": float(np.ptp(energies)) if usable else np.nan})
                structure = next(iter(images.values()), {}).get("structure") if key not in cells else None
                if structure:
                    cells[key] = Counter(re.sub(r"[^A-Za-z]", "", s["element"])
                                         for site in structure["sites"] for s in site["species"])
    return rows, cells


def held_out_constant(data: pd.DataFrame) -> pd.Series:
    """Constant fitted on the other chemical systems, ten folds."""
    systems = np.random.default_rng(0).permutation(data.system.unique())
    fold = data.system.map({s: i % 10 for i, s in enumerate(systems)})
    fits = {f: cb.absolute_slope(data.ml[fold != f].to_numpy(), data.dft[fold != f].to_numpy())
            for f in fold.unique()}
    return data.ml * fold.map(fits)


def one_potential(job: tuple[str, pd.DataFrame]) -> tuple[str, dict]:
    name, data = job
    data = data[data.ml.notna()].reset_index(drop=True).assign(corrected=held_out_constant)
    return name, {"paths": len(data), "mae_raw_eV": float((data.ml - data.dft).abs().mean()),
                  "median_raw_eV": float((data.ml - data.dft).abs().median()),
                  "bias_eV": float((data.ml - data.dft).mean()),
                  "fitted_constant": slope(data, "ml"),
                  "mae_held_out_constant_eV": float((data.corrected - data.dft).abs().mean()),
                  "reduction": cb.report(cb.error_gap(data, "corrected", "ml"), cb.mean_gap, 0.0)}


def external(rows: list[dict], cells: dict[str, Counter], pool: ProcessPoolExecutor) -> dict:
    paths = pd.read_csv(cb.OUT / "followup_external_paths.csv")
    paths["charge_host"] = [cb.host_class(cells[p]) for p in paths.path]
    barriers = pd.DataFrame(rows).pivot(index=["protocol", "path"], columns="model", values="barrier")
    for ours, theirs in cb.EXTERNAL.items():
        difference = (paths[ours] - paths.path.map(barriers.loc[STATIC][theirs])).abs().max()
        if difference > 1e-9:
            raise ValueError(f"{ours}: external barriers differ from the stored ones by {difference} eV")
    lithium = paths[paths.ion == "Li"]
    primary = lithium[(lithium.host == "matched") & lithium.new_system]
    same_rule = lithium[(lithium.charge_host == "matched") & lithium.new_system]
    constants = cb.frozen_constants(cb.load_nebdft2k(("train", "val")))
    out = {"classes": {f"{a} by element, {b} by charge": int(n) for (a, b), n in
                       lithium.groupby(["host", "charge_host"]).size().items()}}
    out["transfer"] = {}
    for label, part in (("element rule", primary), ("charge rule", same_rule),
                        ("charge rule, all systems", lithium[lithium.charge_host == "matched"])):
        out["transfer"][label] = {"paths": len(part), "systems": int(part.system.nunique())}
        for m in cb.SOFT:
            scaled = part.assign(corrected=part[m] * constants[m])
            out["transfer"][label][m] = {
                "reduction": cb.report(cb.error_gap(scaled, "corrected", m), cb.mean_gap, 0.0),
                "mae_by_constant_eV": {str(k): float((part[m] * k - part.dft).abs().mean())
                                       for k in (1.0, 1.2, 1.3, 1.35, 1.4, 1.5, constants[m])}}
    mismatched = lithium[lithium.charge_host == "mismatched"]
    out["mismatched_lithium_paths"] = {"paths": len(mismatched), "systems": int(mismatched.system.nunique())}
    out["mismatched_lithium_paths"]["constant"] = {
        m: constant_against_raw(mismatched, m, constants[m]) for m in cb.SOFT}
    out["potentials"] = {}
    for protocol in (STATIC, RELAXED):
        table = barriers.loc[protocol]
        jobs = [(m, same_rule[["system", "dft"]].assign(ml=same_rule.path.map(table[m]).to_numpy()))
                for m in table.columns]
        out["potentials"][protocol] = dict(pool.map(one_potential, jobs))
    for m in barriers.columns:
        errors = (mismatched.path.map(barriers.loc[STATIC][m]) - mismatched.dft).abs()
        out["mismatched_lithium_paths"][m] = {"median_eV": float(errors.median()), "mae_eV": float(errors.mean())}
    return out


def screen_inputs() -> dict:
    """Stored calibration labels, predictions and weights of the first screen."""
    units = json.loads((cb.RUN / "deployment_calibration/deployed_units.json").read_text())["units"]
    ratio = json.loads((cb.RUN / "density_ratio/density_ratio.json").read_text())
    known = pd.read_csv(cb.NEB / "nebDFT2k_index.csv").set_index("edge_id").em_dft
    label = {u["unit_key"]: float(known[u["unit_id"]]) for u in units}
    predicted = {u["unit_key"]: u["prediction"]["prediction_eV"] for u in units if u["prediction"]}
    new = pd.read_csv(cb.RUN / "publication/derived/prospective_candidates.csv").set_index("unit_key")
    keys, new_keys = list(ratio["calibration_weights"]), list(ratio["test_weights"])
    return {"dft": np.array([label[k] for k in keys]), "predicted": np.array([predicted[k] for k in keys]),
            "weight": np.array([ratio["calibration_weights"][k] for k in keys]),
            "new_predicted": new.deployed_prediction_eV[new_keys].to_numpy(),
            "new_weight": np.array([ratio["test_weights"][k] for k in new_keys])}


def weighted_lists(dft, predicted, weight, new_predicted, new_weight, rng, level=0.2) -> tuple[int, int]:
    """List length with deterministic pruning and with one shared random number."""
    sys.path.insert(0, str(cb.ROOT / "src"))
    from e3sse.selection.conformal import (
        _bh_count_with_forced,
        orient_low_barrier_scores,
        weighted_conformal_pvalues,
        weighted_conformalized_selection,
    )
    n, m = len(dft), len(new_predicted)
    v, v_new = orient_low_barrier_scores(predicted, dft, new_predicted, cb.FAST_EV)
    keys = rng.permutation(n + m)
    strict = weighted_conformalized_selection(v, weight, v_new, new_weight, level,
                                              calibration_tie_keys=keys[:n], test_tie_keys=keys[n:])["selected"]
    p = weighted_conformal_pvalues(v, weight, v_new, new_weight)
    below = (weight[None] * (v[None] < v_new[:, None])).sum(1)
    reach = np.array([_bh_count_with_forced(np.delete(
        (below + new_weight[j] * (v_new[j] < v_new)) / (weight.sum() + new_weight[j]), j), level, m)
        for j in range(m)])
    passed, xi = p <= level * reach / m, rng.random()
    size = next((r for r in range(m, 0, -1) if (passed & (xi * reach <= r)).sum() >= r), 0)
    return int(np.sum(strict)), int((passed & (xi * reach <= size)).sum())


def low_candidates() -> dict:
    """Why the candidates predicted below the threshold were not selected in the first screen."""
    sys.path.insert(0, str(cb.ROOT / "src"))
    from e3sse.selection.conformal import (
        _bh_count_with_forced,
        orient_low_barrier_scores,
        weighted_conformal_pvalues,
    )
    s, level = screen_inputs(), 0.2
    stored = pd.read_csv(cb.RUN / "publication/derived/prospective_candidates.csv").set_index("unit_key")
    keys = list(json.loads((cb.RUN / "density_ratio/density_ratio.json").read_text())["test_weights"])
    m, w, w_new = len(keys), s["weight"], s["new_weight"]
    v, v_new = orient_low_barrier_scores(s["predicted"], s["dft"], s["new_predicted"], cb.FAST_EV)
    p = weighted_conformal_pvalues(v, w, v_new, w_new)
    if np.abs(p - stored.conformal_p[keys].to_numpy()).max() > 1e-9:
        raise ValueError("the stored p-values of the first screen are not reproduced")
    below = (w[None] * (v[None] < v_new[:, None])).sum(1)
    length = np.array([_bh_count_with_forced(np.delete(
        (below + w_new[j] * (v_new[j] < v_new)) / (w.sum() + w_new[j]), j), level, m) for j in range(m)])
    passed = p <= level * length / m
    slow = s["dft"] >= cb.FAST_EV
    flat = np.array([(1 + (slow & (s["predicted"] <= e)).sum()) / (len(w) + 1) for e in s["new_predicted"]])
    rows = [{"unit_key": keys[j], "unit_id": stored.unit_id[keys[j]], "predicted_eV": float(s["new_predicted"][j]),
             "weight": float(w_new[j]), "p": float(p[j]), "p_without_weights": float(flat[j]),
             "calculated_list_length": int(length[j]), "largest_allowed_p": float(level * length[j] / m),
             "passes_first_step": bool(passed[j])}
            for j in np.argsort(s["new_predicted"]) if s["new_predicted"][j] < cb.FAST_EV]
    return {"passing_first_step": int(passed.sum()),
            "calculated_list_lengths_of_passing": [int(length[passed].min()), int(length[passed].max())],
            "highest_prediction_passing_eV": float(s["new_predicted"][passed].max()),
            "candidates": rows}


def screen_ablation() -> dict:
    """The first screen again, with one element changed at a time."""
    s, rng = screen_inputs(), np.random.default_rng(0)
    flat, flat_new = np.ones(len(s["dft"])), np.ones(len(s["new_weight"]))
    cases = {"as run": (s["dft"], s["weight"], s["new_weight"]), "no weights": (s["dft"], flat, flat_new),
             "labels equal to predictions": (s["predicted"], s["weight"], s["new_weight"]),
             "labels equal to predictions, no weights": (s["predicted"], flat, flat_new)}
    misleading = (s["dft"] >= cb.FAST_EV) & (s["predicted"] < cb.FAST_EV)
    missed = (s["dft"] < cb.FAST_EV) & (s["predicted"] >= cb.FAST_EV)
    for name, mask in (("slow but predicted fast", misleading), ("fast but predicted slow", missed)):
        labels = np.where(mask, s["predicted"], s["dft"])
        cases[f"relabelled: {name}"] = (labels, s["weight"], s["new_weight"])
        cases[f"relabelled: {name}, no weights"] = (labels, flat, flat_new)
    out = {name: weighted_lists(dft, s["predicted"], w, s["new_predicted"], w_new, rng)[0]
           for name, (dft, w, w_new) in cases.items()}
    return {"list_length": out, "candidates_predicted_fast": int((s["new_predicted"] < cb.FAST_EV).sum()),
            "calibration_predicted_fast": int((s["predicted"] < cb.FAST_EV).sum()),
            "calibration_fast": int((s["dft"] < cb.FAST_EV).sum()), "slow_but_predicted_fast": int(misleading.sum()),
            "fast_but_predicted_slow": int(missed.sum()),
            "fast_but_predicted_slow_eV": [float(s["predicted"][missed].min()), float(s["predicted"][missed].max())],
            "median_predicted_eV": [float(np.median(s["predicted"])), float(np.median(s["new_predicted"]))]}


def screen_with_perfect_predictor(fast_share: float, repeats: int = 400) -> dict:
    """The first screen (its labels, weights and sizes) if every barrier were predicted exactly."""
    s, rng = screen_inputs(), np.random.default_rng(int(1000 * fast_share))
    w, w_new, m, kept = s["weight"], s["new_weight"], len(s["new_weight"]), []
    for _ in range(repeats):
        new = np.where(rng.random(m) < fast_share, rng.uniform(0.1, 0.49, m), rng.uniform(0.51, 2.0, m))
        kept.append(weighted_lists(s["dft"], s["dft"], w, new, w_new, rng))
    strict, random = (np.array(kept) > 0).mean(0)
    return {"fast_share": fast_share, "repeats": repeats, "calibration": len(w), "candidates": m,
            "effective_size": float(w.sum() ** 2 / (w**2).sum()),
            "largest_calibration_weight": float(w.max()), "largest_candidate_weight": float(w_new.max()),
            "deterministic_nonempty": float(strict), "random_nonempty": float(random)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(8) as pool:
        first = pool.submit(nebdft2k)
        screens = [pool.submit(screen_with_perfect_predictor, s) for s in SHARES]
        rows, cells = [], {}
        for part, found in pool.map(read_results, args.results):
            rows += part
            cells.update(found)
        result = {"nebdft2k": first.result(), "external": external(rows, cells, pool),
                  "first_screen": {**screen_ablation(), "low_candidates": low_candidates()},
                  "screen_with_perfect_predictor": [s.result() for s in screens]}
    pd.DataFrame(rows).to_csv(cb.OUT / "robustness_external_barriers.csv", index=False)
    (cb.OUT / "robustness.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
