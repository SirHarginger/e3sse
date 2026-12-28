"""Build paper/visualizer.mp4, a short film of the study drawn from its result files.

    python scripts/build_visualizer.py                    # full film
    python scripts/build_visualizer.py --stills 6,17,30   # PNG stills at these seconds

Needs Chrome or Chromium, Node 22 or later and ffmpeg. Working files go to scratch/visualizer/.
"""

from __future__ import annotations

import argparse
import json
import subprocess

import ase.io
import confirm_barrier_findings as cb
import numpy as np
import pandas as pd
import paper_style as ps
from scipy.spatial import ConvexHull

HERE = ps.ROOT / "scripts"
WORK = ps.ROOT / "scratch/visualizer"
COLOURS = dict(ps.MODELS.values())
POLYHEDRON_CUTOFF, SCENE_RADIUS = 2.6, 8.2


def results(name: str) -> dict:
    return json.loads((cb.OUT / f"followup_{name}.json").read_text())


def check(label: str, value: float, expected: float, tolerance: float = 1e-6) -> None:
    if not np.isclose(value, expected, atol=tolerance):
        raise ValueError(f"{label}: {value} differs from the stored result {expected}")


def typical_hop(matched: pd.DataFrame) -> str:
    """Matched test hop whose six predictions are closest to each potential's median ratio to DFT.

    Only hops with a central maximum and seven images are eligible.
    """
    ratios = matched[list(cb.MODELS)].div(matched.dft, axis=0)
    distance = (np.log(ratios) - np.log(ratios.median())).pow(2).sum(axis=1)
    for hop in matched.assign(distance=distance).sort_values("distance").edge_id:
        images = ase.io.read(cb.NEB / f"{hop}_relaxed.xyz", ":")
        energy = np.array([image.get_potential_energy() for image in images])
        if len(images) == 7 and energy.argmax() == 3:
            return hop
    raise ValueError("no eligible hop")


def crystal(images: list) -> dict:
    """Atoms and ZrF polyhedra around the path, in axes with x along the hop."""
    positions = np.array([image.positions for image in images])
    mover = int(np.linalg.norm(positions[-1] - positions[0], axis=1).argmax())
    path = positions[:, mover]
    centre = (path[0] + path[-1]) / 2
    along = (path[-1] - path[0]) / np.linalg.norm(path[-1] - path[0])
    bulge = path[len(path) // 2] - centre
    up = bulge - bulge @ along * along
    up /= np.linalg.norm(up)
    axes = np.array([along, up, np.cross(along, up)])

    first = images[0]
    shifts = np.array(np.meshgrid(*[(-1, 0, 1)] * 3)).T.reshape(-1, 3) @ first.cell.array
    symbols = np.array(first.get_chemical_symbols())
    points, names = [], []
    for symbol in ("Zr", "F", "Li"):
        own = first.positions[(symbols == symbol) & (np.arange(len(first)) != mover)]
        copies = (own[:, None] + shifts[None]).reshape(-1, 3)
        points.append(copies)
        names += [symbol] * len(copies)
    points, names = (np.vstack(points) - centre) @ axes.T, np.array(names)
    near = np.linalg.norm(points * [0.8, 1, 1], axis=1) < SCENE_RADIUS

    fluorine = points[names == "F"]
    polyhedra, used = [], set()
    for metal in points[(names == "Zr") & near]:
        shell = np.flatnonzero(np.linalg.norm(fluorine - metal, axis=1) < POLYHEDRON_CUTOFF)
        corners = fluorine[shell]
        used.update(shell.tolist())
        hull = ConvexHull(corners)
        faces = []
        for simplex, plane in zip(hull.simplices, hull.equations, strict=True):
            faces.append({"p": corners[simplex].round(3).tolist(), "n": plane[:3].round(3).tolist()})
        polyhedra.append(faces)
    return {"path": ((path - centre) @ axes.T).round(3).tolist(), "polyhedra": polyhedra,
            "F": fluorine[sorted(used)].round(3).tolist(),
            "Li": points[(names == "Li") & near].round(3).tolist()}


def hop_data(hop: str) -> dict:
    images = ase.io.read(cb.NEB / f"{hop}_relaxed.xyz", ":")
    dft = np.array([image.get_potential_energy() for image in images])
    curves = {}
    for name, key in cb.MODELS.items():
        stored = json.loads((cb.RUN / "transfer/models" / key / "single_points.json").read_text())
        energy = np.array(stored["hops"][hop]["ml_image_energies_eV"])
        curves[name] = (energy - energy.min()).round(4).tolist()
    counts = images[0].symbols.formula.count()
    counts["Li"] += 1
    divisor = np.gcd.reduce(list(counts.values()))
    formula = [[symbol, int(counts[symbol] // divisor)] for symbol in ("Li", "Zr", "F")]
    return {"id": hop.split("_")[0], "formula": formula, "dft": (dft - dft.min()).round(4).tolist(),
            "models": curves, "crystal": crystal(images)}


def scales() -> dict:
    table = pd.read_csv(ps.STUDY1 / "derived/study1_softening_estimates.csv", low_memory=False)
    table = table[(table.kind == "target_hop") & (table.scope == "material")
                  & (table.estimator_kind == "primary") & (table.component_set == "all")
                  & (table.population == "primary")].dropna(subset=["s_hat"])
    return {name: table[table.model == key].s_hat.round(4).tolist()
            for key, (name, _) in ps.MODELS.items()}


def correction(frame: pd.DataFrame, stored: dict, constants: dict) -> dict:
    out = {}
    for name in cb.SOFT:
        raw = (frame[name] - frame.dft).abs().mean()
        fixed = (constants[name] * frame[name] - frame.dft).abs().mean()
        check(f"{name} gain", raw - fixed, stored[name]["estimate"])
        out[name] = {"dft": frame.dft.round(4).tolist(), "raw": frame[name].round(4).tolist(),
                     "k": constants[name], "before": raw, "after": fixed,
                     "ci": stored[name]["ci95"]}
    return out


def dft_check() -> list[dict]:
    """Predicted and DFT energies on the path of each candidate, from the lowest image."""
    out = []
    for name, row in json.loads((cb.OUT / "candidate_dft.json").read_text()).items():
        if not isinstance(row, dict):
            continue
        images = len(row["predicted_profile_eV"])
        entry = {"name": name, "decision": row["decision"]}
        for key, profile in (("ml", row["predicted_profile_eV"]), ("nm", row["nm"]["profile_eV"]), ("sp", row["sp"]["profile_eV"])):
            if len(profile) < images:  # half of a symmetric path was computed
                profile = profile + profile[-2::-1]
            entry[key] = (np.array(profile) - min(profile)).round(4).tolist()
        check(f"{name} predicted", max(entry["ml"]), row["predicted_eV"], 1e-4)
        check(f"{name} DFT", max(entry["sp"]), row["sp"]["barrier_eV"], 1e-4)
        out.append(entry)
    return out


def collect() -> dict:
    test, external, develop = results("nebdft2k"), results("external"), results("develop")
    hops = cb.load_nebdft2k(("test",))
    matched = hops[hops.host == "matched"]
    best = "SevenNet-OMat"
    hosts = {}
    for host in ("matched", "mismatched"):
        rows = hops[hops.host == host]
        median = (rows[best] - rows.dft).abs().median()
        check(host, median, test["primary"]["H1_class_ratio"][host]["median_error_eV"])
        hosts[host] = {"dft": rows.dft.round(4).tolist(), "ml": rows[best].round(4).tolist(),
                       "median": median}

    paths = pd.read_csv(cb.OUT / "followup_external_paths.csv")
    paths = paths[(paths.ion == "Li") & (paths.host == "matched") & paths.new_system]
    stored = external["fp_static_on_dft_neb"]["Li, new systems"]["constant_beats_raw"]

    funnel = pd.read_csv(cb.RUN / "publication/derived/prospective_funnel.csv")
    funnel = funnel.set_index("gate")["count"]
    manifest = json.loads((cb.RUN / "development_population/population_manifest.json").read_text())
    candidates = sum(unit["side"] == "Q" for unit in manifest["units"])
    simulation = [[s["calibration"], s["shift"], s["deterministic_nonempty"]]
                  for s in results("pruning")["settings"]]
    return {
        "colours": COLOURS, "soft": cb.SOFT, "hop": hop_data(typical_hop(matched)),
        "scales": scales(), "hosts": hosts,
        "ratio": test["primary"]["H1_class_ratio"]["estimate"],
        "test": correction(matched, test["secondary"]["constant_beats_raw"], develop["constants"]),
        "external": correction(paths, stored, develop["constants"]),
        "funnel": [candidates, int(funnel["gate1"]),
                   int(funnel["ml_neb_converged"]), int(funnel["wcs_run"]),
                   int(funnel["selected"])],
        "simulation": simulation, "candidates": dft_check(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills", help="comma-separated times in seconds")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    page = (HERE / "visualizer.html").read_text()
    data = json.dumps(collect(), separators=(",", ":"))
    (WORK / "page.html").write_text(page.replace("__DATA__", data))
    command = ["node", str(HERE / "record_visualizer.mjs"), str(WORK / "page.html")]
    command += ["--stills", args.stills, "--out", str(WORK)] if args.stills else [
        "--jobs", str(args.jobs), "--out", str(ps.PAPER / "visualizer.mp4")]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
