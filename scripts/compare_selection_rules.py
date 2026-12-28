"""Why the first screen returned no list, and which selection rule can be trusted on known barriers.

    python scripts/compare_selection_rules.py

Post hoc. Applies three rules to the stored p-values of the first screen, tests the same rules on relaxed
hops with known DFT barriers, and counts how often a low prediction is a fast hop in matched hosts.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import check_robustness as screen
import confirm_barrier_findings as cb
import numpy as np
import pandas as pd
import screen_matched_candidates as matched
from scipy.stats import beta as beta_distribution

LEVEL, WORKERS, SEEDS, REPEATS = 0.2, 6, 5, 400
# correlation of the shift with the prediction, strength of the shift, error of the log weights
SETTINGS = [(r, *s) for r in (0.0, 0.5) for s in ((1.5, 0.0), (1.0, 0.8), (0.5, 1.2))]


def list_length(p: np.ndarray, m: int) -> int:
    """Number of candidates accepted by the Benjamini-Hochberg procedure."""
    passing = np.nonzero(np.sort(p) <= LEVEL * np.arange(1, len(p) + 1) / m)[0]
    return int(passing[-1]) + 1 if passing.size else 0


def apply_rules(predicted, dft, weight, new, new_weight, xi: float) -> tuple[dict, dict]:
    """Selected candidates of each rule, and the quantities behind them."""
    m, slow, total = len(new), dft >= cb.FAST_EV, weight.sum()
    below = (weight[slow][None] * (new[:, None] >= predicted[slow][None])).sum(1)
    p = (below + new_weight) / (total + new_weight)
    length = np.empty(m, int)
    for j in range(m):
        others = (below + new_weight[j] * (new[j] < new)) / (total + new_weight[j])
        others[j] = 0.0
        length[j] = list_length(others, m)
    passed = p <= LEVEL * length / m
    accepted = list_length(p, m)
    out = {"Benjamini-Hochberg": p <= LEVEL * accepted / m if accepted else np.zeros(m, bool)}
    for name, x in (("deterministic pruning", 1.0), ("random pruning", xi)):
        size = next((r for r in range(m, 0, -1) if (passed & (x * length <= r)).sum() >= r), 0)
        out[name] = passed & (x * length <= size)
    return out, {"p": p, "length": length, "passed": passed}


def first_screen() -> dict:
    s = screen.screen_inputs()
    keys = np.array(list(json.loads((cb.RUN / "density_ratio/density_ratio.json").read_text())["test_weights"]))
    lists, detail = apply_rules(s["predicted"], s["dft"], s["weight"], s["new_predicted"], s["new_weight"], 0.5)
    if lists["deterministic pruning"].any() or detail["passed"].sum() != 20:
        raise ValueError("the stored result of the first screen is not reproduced")
    chosen, hosts = lists["Benjamini-Hochberg"], matched.unit_hosts().set_index("unit_key").host
    records = matched.relaxed(matched.CANDIDATES, candidates=True)
    no_saddle = {k for k, r in records.items() if int(np.argmax(r["energies_eV"])) in (0, len(r["energies_eV"]) - 1)}
    largest = float(detail["p"][chosen].max())
    return {"selected": {name: int(v.sum()) for name, v in lists.items() if name != "random pruning"},
            "benjamini_hochberg_list": [{"unit_key": k, "predicted_eV": float(e), "p": float(p), "host": hosts[k],
                                         "highest_image_is_an_endpoint": k in no_saddle}
                                        for k, e, p in zip(keys[chosen], s["new_predicted"][chosen], detail["p"][chosen])],
            "estimated_false_share": largest * len(keys) / int(chosen.sum()), "largest_p": largest,
            "candidates_with_endpoint_highest": sorted(no_saddle & set(keys))}


def labelled_hops() -> pd.DataFrame:
    """Relaxed SevenNet-OMat barriers of units with a DFT barrier whose highest image is not an endpoint."""
    known = pd.read_csv(cb.NEB / "nebDFT2k_index.csv").set_index("edge_id").em_dft
    records = matched.relaxed(matched.LABELLED, candidates=False).values()
    rows = [(r["barrier_eV"], known.get(r["unit_id"])) for r in records
            if int(np.argmax(r["energies_eV"])) not in (0, len(r["energies_eV"]) - 1)]
    return pd.DataFrame(rows, columns=["predicted", "dft"]).dropna()


def simulate(job: tuple) -> tuple[tuple, float, dict]:
    predicted, dft, (correlation, shift, error), seed = job
    rng, rates, sizes = np.random.default_rng([20261228, seed]), {}, []
    z = np.log(np.clip(predicted, 0.05, None))
    z = (z - z.mean()) / z.std()
    for _ in range(REPEATS):
        x = correlation * z + np.sqrt(1 - correlation**2) * rng.normal(size=len(z))
        true = np.exp(shift * x)
        used = true * np.exp(error * rng.normal(size=len(z)))
        order = rng.permutation(len(z))
        known, rest = order[:54], order[54:]
        new = rng.choice(rest, 74, p=true[rest] / true[rest].sum())
        sizes.append(used[known].sum() ** 2 / (used[known] ** 2).sum())
        lists, _ = apply_rules(predicted[known], dft[known], used[known], predicted[new], used[new], rng.random())
        for name, chosen in lists.items():
            rates.setdefault(name, []).append(matched.rates(chosen, dft[new]))
    summary = {name: [np.mean([v[0] for v in r]), np.mean([v[1] for v in r]), np.mean([v[2] > 0 for v in r])]
               for name, r in rates.items()}
    return (correlation, shift, error), float(np.mean(sizes)), summary


def low_predictions(limits=((0.0, 0.40), (0.45, 0.55))) -> list[dict]:
    """Share of truly fast hops among matched reference hops in a range of the prediction."""
    hops = cb.load_nebdft2k(("train", "val", "test"))
    hops, out = hops[hops.host == "matched"], []
    for low, high in limits:
        g = hops[(hops[matched.MODEL] >= low) & (hops[matched.MODEL] < high)]
        systems = (g.dft < cb.FAST_EV).groupby(g.system).all()
        good, n = int(systems.sum()), len(systems)
        out.append({"predicted_eV": [low, high], "hops": len(g), "fast_share": float((g.dft < cb.FAST_EV).mean()),
                    "systems": n, "systems_with_only_fast_hops": good, "highest_dft_eV": float(g.dft.max()),
                    "system_share_lower_95": float(beta_distribution.ppf(0.05, good, n - good + 1))})
    return out


def main() -> None:
    hops = labelled_hops()
    jobs = [(hops.predicted.to_numpy(), hops.dft.to_numpy(), s, k) for s in SETTINGS for k in range(SEEDS)]
    pooled: dict = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for setting, size, summary in pool.map(simulate, jobs):
            pooled.setdefault(setting, []).append((size, summary))
    test = [{"correlation": s[0], "shift": s[1], "log_weight_error": s[2],
             "effective_size": float(np.mean([size for size, _ in runs])),
             "rules": {name: dict(zip(("false_share", "fast_hops_found", "list_returned"),
                                      np.mean([r[name] for _, r in runs], axis=0).tolist())) for name in runs[0][1]}}
            for s, runs in pooled.items()]
    result = {"first_screen": first_screen(), "labelled_hops": len(hops), "draws_per_setting": SEEDS * REPEATS,
              "rules_on_known_barriers": test, "low_predictions_in_matched_hosts": low_predictions()}
    (cb.OUT / "selection_rules.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
