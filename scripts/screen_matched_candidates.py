"""Second, exploratory screen: matched candidates against matched calibration hops.

The rule was fixed in docs/matched_screen_plan.md, checked on labelled hops and applied to the
candidates once, on 2026-12-27. This script repeats both steps from the stored barriers.
Needs outputs/paper/robustness_external_barriers.csv from check_robustness.py.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import confirm_barrier_findings as cb
import numpy as np
import pandas as pd

LEVEL, DRAWS, SEED = 0.2, 2_000, 20261227
MODEL, KEY = "SevenNet-OMat", "SevenNet-omat"
LABELLED = ("development_ml_neb", "deployment_calibration", "weight_slice_ml_neb")
CANDIDATES = ("discovery", "weight_slice_ml_neb")


def stored(relative: str):
    return json.loads((cb.RUN / relative).read_text())


def unit_hosts() -> pd.DataFrame:
    """Host class of every unit of the screen, from the composition of its cell."""
    from ase.data import chemical_symbols
    paths, rows = stored("bvse_reproduction/bvse_path_index.json"), []
    for unit in stored("development_population/population_manifest.json")["units"]:
        entry = paths.get(unit["unit_key"]) or {}
        if unit["role"].startswith("excluded") or not entry.get("checkpoint"):
            continue
        shard = json.loads((cb.RUN / entry["checkpoint"].split(f"{cb.RUN.name}/")[1]).read_text())
        images = shard.get("result", shard).get("images")
        if images:
            cell = Counter(chemical_symbols[z] for z in images[0]["numbers"])
            rows.append({"unit_key": unit["unit_key"], "unit_id": unit["unit_id"], "side": unit["side"],
                         "system": "-".join(sorted(unit["chemical_system"].split("-"))),
                         "host": cb.host_class(cell)})
    return pd.DataFrame(rows)


def relaxed(stages: tuple[str, ...], candidates: bool, model: str = KEY) -> dict[str, dict]:
    out = {}
    for stage in stages:
        path = cb.RUN / stage / "models" / model / "ml_neb_records.json"
        for record in json.loads(path.read_text())["records"] if path.exists() else []:
            if record["status"] == "converged" and record["unit_key"].startswith("Q:") == candidates:
                out[record["unit_key"]] = record
    return out


def slow_minima(hops: pd.DataFrame, model: str) -> np.ndarray:
    """Lowest prediction among the slow hops of each chemical system that has one."""
    return np.sort(hops[hops.dft >= cb.FAST_EV].groupby("system")[model].min().to_numpy())


def margin(hops: pd.DataFrame, model: str) -> float:
    """Second-largest drop of a slow matched hop from fixed to relaxed geometry."""
    slow = hops[hops.dft >= cb.FAST_EV].set_index("edge_id")[model]
    records = [r for stage in LABELLED for r in relaxed((stage,), False, cb.MODELS[model]).values()]
    return float(np.sort([slow[r["unit_id"]] - r["barrier_eV"] for r in records if r["unit_id"] in slow])[-2])


def pvalues(predicted, minima: np.ndarray, shift: float) -> np.ndarray:
    return (1 + np.searchsorted(minima, np.asarray(predicted) + shift, side="right")) / (len(minima) + 1)


def select(p: np.ndarray, level: float = LEVEL) -> np.ndarray:
    """Benjamini-Hochberg."""
    ordered = np.sort(p)
    passing = np.nonzero(ordered <= level * np.arange(1, len(p) + 1) / len(p))[0]
    return p <= ordered[passing[-1]] if passing.size else np.zeros(len(p), bool)


def rates(selected: np.ndarray, dft: np.ndarray) -> tuple[float, float, int]:
    slow = dft >= cb.FAST_EV
    return ((selected & slow).sum() / max(selected.sum(), 1),
            (selected & ~slow).sum() / max((~slow).sum(), 1), int(selected.sum()))


def summary(draws: list[tuple[float, float, int]]) -> dict:
    fdp, power, size = np.array(draws, float).T
    return {"mean_fdp": fdp.mean(), "power": power.mean(), "mean_size": size.mean(),
            "nonempty": float((size > 0).mean()), "passed": bool(fdp.mean() <= LEVEL)}


def validate(job: tuple[str, pd.DataFrame, np.ndarray, float]) -> dict:
    """One random hop per test system in each draw."""
    name, test, minima, shift = job
    test = test.dropna(subset=["predicted", "dft"]).reset_index(drop=True)
    p, dft = pvalues(test.predicted, minima, shift), test.dft.to_numpy()
    groups, rng = list(test.groupby("system").indices.values()), np.random.default_rng(SEED)

    def draw(chosen: list) -> tuple[float, float, int]:
        rows = np.array([g[rng.integers(len(g))] for g in chosen])
        return rates(select(p[rows]), dft[rows])

    draws = [draw(groups) for _ in range(DRAWS)]
    resampled = np.array([np.mean([draw([groups[k] for k in chosen]) for _ in range(3)], axis=0) for chosen in
                          (rng.integers(0, len(groups), len(groups)) for _ in range(DRAWS))])
    return {"data": name, "hops": len(test), "systems": len(groups), "slow_hops": int((dft >= cb.FAST_EV).sum()),
            "calibration_systems": len(minima), "margin_eV": shift,
            **summary(draws), "fdp_ci95": np.quantile(resampled[:, 0], [0.025, 0.975]).tolist(),
            "power_ci95": np.quantile(resampled[:, 1], [0.025, 0.975]).tolist()}


def random_splits(hops: pd.DataFrame, size: int) -> dict:
    systems = {s: (g[MODEL].to_numpy(), g.dft.to_numpy()) for s, g in hops.groupby("system")}
    slowest = {s: p[d >= cb.FAST_EV].min() for s, (p, d) in systems.items() if (d >= cb.FAST_EV).any()}
    rng, draws = np.random.default_rng(7), []
    for _ in range(DRAWS):
        order = rng.permutation(hops.system.unique())
        minima = np.sort([slowest[s] for s in order[size:] if s in slowest])
        rows = [(s, rng.integers(len(systems[s][0]))) for s in order[:size]]
        predicted, dft = (np.array([systems[s][k][i] for s, i in rows]) for k in (0, 1))
        draws.append(rates(select(pvalues(predicted, minima, 0.0)), dft))
    return {"data": f"random splits, {size} test systems", **summary(draws)}


def main() -> None:
    hops = cb.load_nebdft2k(("train", "val", "test"))
    hops = hops[hops.host == "matched"].reset_index(drop=True)
    hosts, minima, shift = unit_hosts(), slow_minima(hops, MODEL), margin(hops, MODEL)
    test, rest = hops[hops._split == "test"], hops[hops._split != "test"]
    rest = slow_minima(rest[~rest.system.isin(set(test.system))], MODEL)
    test = test.assign(predicted=test[MODEL])
    paths = pd.read_csv(cb.OUT / "followup_external_paths.csv")
    paths = paths[(paths.ion == "Li") & (paths.host == "matched") & paths.new_system]
    barriers = pd.read_csv(cb.OUT / "robustness_external_barriers.csv")
    barriers = barriers[(barriers.model == cb.EXTERNAL["SevenNet-0"]) & (barriers.protocol == "full_fp_neb")]
    labelled = hosts[(hosts.host == "matched") & (hosts.side != "Q")].copy()
    records = relaxed(LABELLED, candidates=False)
    labelled["predicted"] = labelled.unit_key.map({k: r["barrier_eV"] for k, r in records.items()})
    labelled["dft"] = labelled.unit_id.map(hops.set_index("edge_id").dft)
    labelled = labelled.dropna(subset=["predicted"])
    jobs = [("matched test hops", test, rest, 0.0), ("matched test hops, with margin", test, rest, shift),
            ("external paths, SevenNet-0", paths.assign(predicted=paths["SevenNet-0"]),
             slow_minima(hops, "SevenNet-0"), 0.0),
            ("external relaxed paths, SevenNet-0, with margin",
             paths.assign(predicted=paths.path.map(barriers.set_index("path").barrier)),
             slow_minima(hops, "SevenNet-0"), margin(hops, "SevenNet-0")),
            ("labelled units of the screen, relaxed, with margin", labelled,
             slow_minima(hops[~hops.system.isin(set(labelled.system))], MODEL), shift)]
    with ProcessPoolExecutor(6) as pool:
        splits = pool.submit(random_splits, hops, 28)
        checks = [*pool.map(validate, jobs), splits.result()]
    if not all(check["passed"] for check in checks):
        sys.exit("a check failed; the rule is not applied to the candidates")

    records = relaxed(CANDIDATES, candidates=True)
    new = hosts[(hosts.side == "Q") & hosts.unit_key.isin(records)].copy()
    new["predicted_eV"] = new.unit_key.map({k: r["barrier_eV"] for k, r in records.items()})
    matched = new[new.host == "matched"].sort_values("predicted_eV").reset_index(drop=True)
    matched["p"] = pvalues(matched.predicted_eV, minima, shift)
    matched["selected"] = select(matched.p.to_numpy())
    result = {"calibration_systems": len(minima), "margin_eV": shift, "candidates": len(matched),
              "selected": int(matched.selected.sum()),
              "selected_without_margin": int(select(pvalues(matched.predicted_eV, minima, 0.0)).sum()),
              "predicted_below_threshold": int((matched.predicted_eV < cb.FAST_EV).sum()),
              "calibration_minima_eV": minima.tolist(),
              "smallest_possible_p": 1 / (len(minima) + 1), "first_threshold": LEVEL / len(matched),
              "checks": checks}
    (cb.OUT / "matched_screen.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    matched.to_csv(cb.OUT / "matched_screen.csv", index=False)
    hosts.to_csv(cb.OUT / "screen_unit_hosts.csv", index=False)


if __name__ == "__main__":
    main()
