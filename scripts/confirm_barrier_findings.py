"""Follow-up tests of the barrier findings; hypotheses and rules are in docs/followup_plan.md.

    develop    train+val hops only: classes, constants, exploratory estimates
    nebdft2k   published-test hops
    external   FP-DeErr paths (needs --reference and --results)
    pruning    simulated power of weighted conformal selection, no barrier data
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/production/13cf34602c852a9070a7"
NEB = ROOT / "data/raw/nebDFT2k"
OUT = ROOT / "outputs/paper"
MODELS = {"CHGNet": "CHGNet-0.3.0", "M3GNet-MP": "M3GNet-MP-2021.2.8-PES",
          "M3GNet-MatPES": "M3GNet-MatPES-PBE-v2025.1-PES",
          "MACE-MP-0": "MACE-MP-0-small-2023-12-10",
          "SevenNet-0": "SevenNet-0-11July2024", "SevenNet-OMat": "SevenNet-omat"}
SOFT = ["CHGNet", "M3GNet-MP", "M3GNet-MatPES"]
EXTERNAL = {"CHGNet": "CHGNET", "M3GNet-MP": "M3GNET_pes",
            "M3GNet-MatPES": "M3GNET_matpes_PBE", "SevenNet-0": "SevenNet_0"}
U_METALS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}
F_BLOCK = {"Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
           "Th", "U"}
OPEN_SHELL = U_METALS | F_BLOCK | {"Ti", "Cu", "Ru", "Rh", "Ir", "Re", "Os", "Pd", "Pt"}
CHARGE = {e: q for q, names in {
    1: "Li Na K Rb Cs Ag H", 2: "Mg Ca Sr Ba Be Zn Cd", 3: "Al Ga In Sc Y La B Bi",
    4: "Si Ge Sn C Zr Hf", 5: "P As Nb Ta", -1: "F Cl Br I", -2: "O S Se Te",
    -3: "N"}.items() for e in names.split()}
VALENCE = {"V": 5, "Cr": 6, "Mn": 7, "Fe": 8, "Co": 9, "Ni": 10, "Mo": 6, "W": 6}
FAST_EV, BETA, DRAWS, RESAMPLES = 0.5, 0.10, 200, 10_000


def host_class(atoms: Counter) -> str:
    """Reference class of a one-vacancy Li cell, from composition and charge balance."""
    if set(atoms) & F_BLOCK:
        return "f-block"
    metals = [e for e in atoms if e in U_METALS]
    if not metals:
        return "matched"
    others = [e for e in atoms if e not in metals]
    if len(metals) == 1 and all(e in CHARGE and e not in OPEN_SHELL for e in others):
        metal = metals[0]
        state = -(sum(CHARGE[e] * atoms[e] for e in others) + 1) / atoms[metal]
        d_count = VALENCE[metal] - state
        if metal in {"V", "Cr", "Mo", "W"} and abs(d_count) < 0.25:
            return "matched"
        if metal in {"Co", "Ni"} and abs(d_count - 6) < 0.25:
            return "d6"
    return "mismatched"


def load_nebdft2k(splits: tuple[str, ...]) -> pd.DataFrame:
    index = pd.read_csv(NEB / "nebDFT2k_index.csv")
    index = index[index._split.isin(splits)].reset_index(drop=True)
    for name, key in MODELS.items():
        energies = {}
        for stage in ("transfer", "controlled_selection"):
            path = RUN / stage / "models" / key / "single_points.json"
            energies.update(json.loads(path.read_text())["hops"])
        index[name] = [float(np.ptp(energies[h]["ml_image_energies_eV"])) for h in index.edge_id]
    classes = []
    for hop in index.edge_id:
        with open(NEB / f"{hop}_relaxed.xyz") as handle:
            n = int(handle.readline())
            handle.readline()
            classes.append(host_class(Counter(handle.readline().split()[0] for _ in range(n))))
    return index.assign(host=classes).rename(columns={"em_dft": "dft", "chemsys": "system"})


def bootstrap(frame: pd.DataFrame, statistic, seed: int = 0) -> np.ndarray:
    """Statistic under resampling of whole chemical systems."""
    rng = np.random.default_rng(seed)
    groups = list(frame.reset_index(drop=True).groupby("system").indices.values())
    columns = {c: frame[c].to_numpy() for c in frame.columns}
    values = np.empty(RESAMPLES)
    for b in range(RESAMPLES):
        rows = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        values[b] = statistic({c: v[rows] for c, v in columns.items()})
    return values


def report(frame: pd.DataFrame, statistic, null: float) -> dict:
    """Estimate, 95% CI and one-sided bootstrap p-value against ``statistic <= null``."""
    values = bootstrap(frame, statistic)
    values = values[np.isfinite(values)]
    return {"estimate": float(statistic({c: frame[c].to_numpy() for c in frame.columns})),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
            "p_one_sided": float((1 + (values <= null).sum()) / (1 + values.size)),
            "hops": len(frame), "systems": int(frame.system.nunique())}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, p * (len(pvalues) - rank)))
        adjusted[name] = running
    return adjusted


def absolute_slope(ml: np.ndarray, dft: np.ndarray) -> float:
    """c minimising sum |dft - c * ml|: a weighted median of the ratios."""
    ratio = dft / ml
    order = np.argsort(ratio)
    weight = np.cumsum(ml[order])
    return float(ratio[order][np.searchsorted(weight, weight[-1] / 2)])


def error_gap(frame: pd.DataFrame, better: str, worse: str) -> pd.DataFrame:
    """Per-hop ``|worse - dft| - |better - dft|``; positive favours ``better``."""
    gap = (frame[worse] - frame.dft).abs() - (frame[better] - frame.dft).abs()
    return frame[["system"]].assign(gap=gap)


def mean_gap(columns: dict) -> float:
    return float(columns["gap"].mean())


def class_ratio(columns: dict) -> float:
    matched = columns["host"] == "matched"
    if matched.all() or not matched.any():
        return np.nan
    return float(np.median(columns["error"][~matched]) / np.median(columns["error"][matched]))


def class_test(frame: pd.DataFrame, model: str) -> dict:
    rows = frame[frame.host.isin(["matched", "mismatched"])]
    rows = rows[["system", "host"]].assign(error=(rows[model] - rows.dft).abs())
    result = report(rows, class_ratio, 1.0)
    for host, part in rows.groupby("host"):
        result[host] = {"hops": len(part), "systems": int(part.system.nunique()),
                        "median_error_eV": float(part.error.median()),
                        "mean_error_eV": float(part.error.mean())}
    return result


def eliminate(calibration: pd.DataFrame, test: pd.DataFrame, score: str) -> np.ndarray:
    """Share of calibration draws in which each test hop is discarded as slow."""
    rng = np.random.default_rng(0)
    groups = list(calibration.groupby("system").indices.values())
    predicted, dft = calibration[score].to_numpy(), calibration.dft.to_numpy()
    discarded = np.zeros(len(test))
    for _ in range(DRAWS):
        rows = np.array([rng.choice(g) for g in groups])
        fast = np.sort(predicted[rows][dft[rows] < FAST_EV])
        above = len(fast) - np.searchsorted(fast, test[score].to_numpy(), side="left")
        discarded += (1 + above) / (len(fast) + 1) <= BETA
    return discarded / DRAWS


def weighted_share(value: str, only_fast: bool):
    def statistic(columns: dict) -> float:
        weight = columns["weight"] * (columns["fast"] if only_fast else 1.0)
        return float((weight * columns[value]).sum() / weight.sum()) if weight.sum() else np.nan
    return statistic


def elimination_test(calibration: pd.DataFrame, test: pd.DataFrame) -> dict:
    calibration = calibration[~calibration.system.isin(set(test.system))].reset_index(drop=True)
    rows = pd.DataFrame({"system": test.system, "fast": (test.dft < FAST_EV).astype(float)})
    rows["weight"] = 1.0 / test.groupby("system").system.transform("size")
    rows["model"] = eliminate(calibration, test, "SevenNet-OMat")
    rows["bvse"] = eliminate(calibration, test, "em_bvse")
    rows["gain"] = rows.model - rows.bvse
    return {"calibration_systems": int(calibration.system.nunique()),
            "fast_lost": report(rows, weighted_share("model", True), 0.0),
            "fast_lost_bvse": report(rows, weighted_share("bvse", True), 0.0),
            "removed": report(rows, weighted_share("model", False), 0.0),
            "removed_minus_bvse": report(rows, weighted_share("gain", False), 0.0)}


def describe(frame: pd.DataFrame, models) -> dict:
    return {host: {"hops": len(part), "systems": int(part.system.nunique()),
                   **{m: {"mae_eV": float((part[m] - part.dft).abs().mean()),
                          "median_eV": float((part[m] - part.dft).abs().median()),
                          "bias_eV": float((part[m] - part.dft).mean())} for m in models}}
            for host, part in frame.groupby("host")}


def frozen_constants(development: pd.DataFrame) -> dict[str, float]:
    matched = development[development.host == "matched"]
    return {m: absolute_slope(matched[m].to_numpy(), matched.dft.to_numpy()) for m in MODELS}


def develop() -> dict:
    data = load_nebdft2k(("train", "val"))
    train, val = data[data._split == "train"], data[data._split == "val"]
    trial = frozen_constants(train)
    matched = val[val.host == "matched"].copy()
    for m in SOFT:
        matched[f"{m} x c"] = matched[m] * trial[m]
    return {"classes": describe(data, MODELS), "constants": frozen_constants(data),
            "class_ratio": {m: class_test(data, m) for m in MODELS},
            "rehearsal_train_to_val": {
                "constant": {m: report(error_gap(matched, f"{m} x c", m), mean_gap, 0.0)
                             for m in SOFT},
                "elimination_matched": elimination_test(
                    train[train.host == "matched"], val[val.host == "matched"])}}


def nebdft2k() -> dict:
    development = load_nebdft2k(("train", "val"))
    test = load_nebdft2k(("test",))
    constants = frozen_constants(development)
    records = pd.DataFrame(json.loads((RUN / "transfer/transfer_hop_records.json").read_text()))
    for name, key in MODELS.items():
        rows = records[records.model == key].set_index("hop_id").srt_material_eV
        test[f"{name} / s"] = test.edge_id.map(rows).astype(float)
        test[f"{name} x c"] = test[name] * constants[name]
    matched = test[test.host == "matched"].copy()
    scaled = matched[matched["SevenNet-OMat / s"].notna()]
    result = {
        "primary": {
            "H1_class_ratio": class_test(test, "SevenNet-OMat"),
            "H2_scale_hurts_best_model": report(
                error_gap(scaled, "SevenNet-OMat", "SevenNet-OMat / s"), mean_gap, 0.0)},
        "secondary": {
            "class_ratio": {m: class_test(test, m) for m in MODELS if m != "SevenNet-OMat"},
            "constant_beats_raw": {m: report(error_gap(matched, f"{m} x c", m), mean_gap, 0.0)
                                   for m in SOFT},
            "constant_beats_scale": {
                m: report(error_gap(matched[matched[f"{m} / s"].notna()], f"{m} x c", f"{m} / s"),
                          mean_gap, 0.0) for m in SOFT},
            "elimination": {host: elimination_test(development[development.host == host],
                                                   test[test.host == host].reset_index(drop=True))
                            for host in ("matched", "mismatched")}},
        "described": describe(test, [*MODELS, *(f"{m} x c" for m in SOFT)]),
        "constants": constants}
    return result


def load_external(reference: Path, results: list[Path], protocol: str) -> pd.DataFrame:
    with gzip.open(reference, "rt") as handle:
        pathways = json.load(handle)["pathways"]
    predicted = {}
    for path in results:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as handle:
            predicted.update(json.load(handle)["models"])
    known = {"-".join(sorted(s.split("-")))
             for s in pd.read_csv(NEB / "nebDFT2k_index.csv").chemsys}
    rows = []
    for key, path in pathways.items():
        reference_images = path["dft_neb_reference"]["images"]
        atoms = Counter(re.sub(r"[^A-Za-z]", "", s["element"])
                        for site in reference_images[0]["structure"]["sites"] for s in site["species"])
        row = {"path": key, "system": "-".join(sorted(atoms)),
               "ion": "+".join(e for e in ("Li", "Na") if e in atoms),
               "host": "f-block" if set(atoms) & F_BLOCK
               else "U-metal" if set(atoms) & U_METALS else "matched",
               "dft": float(np.ptp([i["energy_total_eV"] for i in reference_images]))}
        row["new_system"] = row["system"] not in known
        for name, model in EXTERNAL.items():
            entry = predicted[model][protocol]["pathways"].get(key)
            images = (entry or {}).get("images") or (entry or {}).get("final_fp_neb_images") or {}
            energies = [i["fp_energy_total_eV"] for i in images.values()]
            converged = (entry or {}).get("neb_status", {}).get("neb_converged", True)
            complete = converged and len(energies) > 0 and all(e is not None for e in energies)
            row[name] = float(np.ptp(energies)) if complete else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def external(reference: Path, results: list[Path]) -> dict:
    constants = frozen_constants(load_nebdft2k(("train", "val")))
    output = {"constants": constants}
    for protocol in ("fp_static_on_dft_neb", "full_fp_neb"):
        data = load_external(reference, results, protocol)
        for m in EXTERNAL:
            data[f"{m} x c"] = data[m] * constants[m]
        li = data[(data.ion == "Li") & (data.host == "matched")]
        populations = {"Li, new systems": li[li.new_system], "Li, all": li,
                       "Na": data[(data.ion == "Na") & (data.host == "matched")]}
        output[protocol] = {
            name: {"paths": len(part), "systems": int(part.system.nunique()),
                   "constant_beats_raw": {
                       m: report(error_gap(part[part[m].notna()], f"{m} x c", m), mean_gap, 0.0)
                       for m in EXTERNAL},
                   "refitted_constant": {
                       m: absolute_slope(part[m][part[m].notna()].to_numpy(),
                                         part.dft[part[m].notna()].to_numpy())
                       for m in EXTERNAL},
                   "described": describe(part, [*EXTERNAL, *(f"{m} x c" for m in EXTERNAL)])}
            for name, part in populations.items()}
        output[protocol]["U-metal paths, described"] = describe(
            data[(data.ion == "Li") & (data.host == "U-metal")], list(EXTERNAL))
    return output


def prune_setting(setting: tuple[int, float, int]) -> dict:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from e3sse.selection.conformal import (
        _bh_count_with_forced,
        orient_low_barrier_scores,
        weighted_conformal_pvalues,
        weighted_conformalized_selection,
    )
    calibration, shift, count = setting
    candidates, level, fast_rate = 74, 0.2, 0.45
    rng = np.random.default_rng([calibration, int(100 * shift)])
    found, sizes = np.zeros((count, 4)), []

    def barriers(n):
        return np.where(rng.random(n) < fast_rate, rng.uniform(0.1, 0.49, n),
                        rng.uniform(0.51, 2.0, n))

    for b in range(count):
        x, x_new = rng.standard_normal(calibration), rng.standard_normal(candidates) + shift
        w, w_new = (np.exp(shift * v - shift**2 / 2) for v in (x, x_new))
        y, y_new = barriers(calibration), barriers(candidates)
        v, v_new = orient_low_barrier_scores(y, y, y_new, FAST_EV)
        keys = rng.permutation(calibration + candidates)
        strict = weighted_conformalized_selection(
            v, w, v_new, w_new, level, calibration_tie_keys=keys[:calibration],
            test_tie_keys=keys[calibration:])["selected"]
        p = weighted_conformal_pvalues(v, w, v_new, w_new)
        below = (w[None] * (v[None] < v_new[:, None])).sum(1)
        reach = np.array([_bh_count_with_forced(np.delete(
            (below + w_new[j] * (v_new[j] < v_new)) / (w.sum() + w_new[j]), j),
            level, candidates) for j in range(candidates)])
        passed = p <= level * reach / candidates
        xi, size = rng.random(), 0
        for r in range(candidates, 0, -1):
            if (passed & (xi * reach <= r)).sum() >= r:
                size = r
                break
        random, slow = passed & (xi * reach <= size), y_new >= FAST_EV
        found[b] = [np.any(strict), (strict & slow).sum() / max(np.sum(strict), 1),
                    random.any(), (random & slow).sum() / max(random.sum(), 1)]
        sizes.append(w.sum() ** 2 / (w**2).sum())
    mean = found.mean(0)
    return {"calibration": calibration, "shift": shift, "replicates": count,
            "median_effective_size": float(np.median(sizes)),
            "deterministic_nonempty": mean[0], "deterministic_fdr": mean[1],
            "random_nonempty": mean[2], "random_fdr": mean[3]}


def pruning() -> dict:
    """How often weighted conformal selection returns anything when the predictor is perfect."""
    from concurrent.futures import ProcessPoolExecutor

    settings = [(n, s, 1000 if n < 1000 else 250)
                for n in (54, 200, 1000) for s in (0.0, 0.5, 1.0, 1.35)]
    with ProcessPoolExecutor(6) as pool:
        return {"candidates": 74, "alpha": 0.2, "fast_rate": 0.45,
                "settings": list(pool.map(prune_setting, settings))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["develop", "nebdft2k", "external", "pruning"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--results", type=Path, nargs="+")
    args = parser.parse_args()
    if args.stage == "external":
        result = external(args.reference, args.results)
    else:
        result = {"develop": develop, "nebdft2k": nebdft2k, "pruning": pruning}[args.stage]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"followup_{args.stage}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
