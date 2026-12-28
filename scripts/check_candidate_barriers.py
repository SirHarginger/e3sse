"""DFT barriers of the two low matched candidates on their predicted paths (docs/candidate_dft_plan.md).

    python scripts/check_candidate_barriers.py run --pw "mpirun -np 10 pw.x" --pseudo DIR
    python scripts/check_candidate_barriers.py analyse

Finished calculations are kept and skipped, so an interrupted run can be repeated with the same command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import check_level_of_theory as dft
import confirm_barrier_findings as cb
import numpy as np
from ase import Atoms

RUNS = dft.ROOT / "outputs/candidate_dft"
RESULT = cb.OUT / "candidate_dft.json"
MODEL = cb.RUN / "discovery/models/SevenNet-omat"
CANDIDATES = {"mp-2356674_1_0_1_0_0": ("Li2NbF6", "Nb", range(5)), "mp-771969_0_1_0_0_0": ("mp-771969", "Cu", range(3))}
START_MOMENT, FAST, SLOW = 2.0, 0.40, 0.60


def paths() -> dict[str, dict]:
    """Stored relaxed images and predicted energies, keyed by hop."""
    found = {}
    for file in (MODEL / "shards").rglob("*.json"):
        text = file.read_text()
        if any(hop in text for hop in CANDIDATES):
            record = json.loads(text)
            record = record.get("result", record)
            if record.get("unit_id") in CANDIDATES:
                found[record["unit_id"]] = record
    return found


def jobs() -> list[tuple[str, str, int]]:
    """In the order in which they are run."""
    first, second = CANDIDATES
    return [(first, "nm", i) for i in CANDIDATES[first][2]] + [(first, "sp", i) for i in CANDIDATES[first][2]] \
        + [(first, "k2", i) for i in (0, 2)] + [(second, s, i) for s in ("nm", "sp") for i in CANDIDATES[second][2]]


def write_input(path: Path, atoms: Atoms, setting: str, metal: str, pseudo: Path, mixing: float) -> None:
    dft.write_input(path, atoms, "nm" if setting == "k2" else setting, pseudo, mixing)
    text = path.read_text().replace("disk_io='nowf'", "disk_io='nowf', tprnfor=.true.")
    if setting == "k2":
        text = text.replace("K_POINTS gamma", "K_POINTS automatic\n2 2 2 0 0 0")
    if setting == "sp":
        number = sorted(set(atoms.get_chemical_symbols())).index(metal) + 1
        potential = next(path.with_suffix(".pseudo").glob(f"{metal}[._]*")).read_text(errors="ignore")
        valence = float(re.search(r'z_valence="\s*([\d.Ee+-]+)', potential)[1])
        text, changed = re.subn(rf"starting_magnetization\({number}\)=0\.0000",
                                f"starting_magnetization({number})={START_MOMENT / valence:.4f}", text)
        if changed != 1:
            raise ValueError("the starting moment was not set")
    path.write_text(text)


def run(command: str, pseudo: Path) -> None:
    stored = paths()
    for hop, setting, image in jobs():
        name, metal, _ = CANDIDATES[hop]
        atoms = images(stored[hop])[image]
        folder = RUNS / setting
        folder.mkdir(parents=True, exist_ok=True)
        pools = [] if setting == "nm" else ["-nk", "2"]  # two spin directions, or groups of k-points
        for mixing in (0.3, 0.1):
            output = folder / f"{hop}.{image}.mix{mixing}.out"
            if output.exists() and "JOB DONE" in output.read_text(errors="ignore"):
                if dft.read_output(output):
                    break
                continue
            source = output.with_suffix(".in")
            write_input(source, atoms, setting, metal, pseudo, mixing)
            start = time.time()
            with output.open("w") as handle:
                code = subprocess.run([*shlex.split(command), *pools, "-in", str(source)], stdout=handle,
                                      stderr=subprocess.STDOUT, check=False).returncode
            for suffix in (".tmp", ".pseudo"):
                shutil.rmtree(source.with_suffix(suffix), ignore_errors=True)
            done = dft.read_output(output)
            print(name, setting, image, f"mix={mixing} exit={code} {time.time() - start:.0f}s",
                  "converged" if done else "NOT converged", flush=True)
            if done:
                break


def images(record: dict) -> list[Atoms]:
    band = record["band_geometry"]
    return [Atoms(numbers=band["numbers"], positions=p, cell=band["cell"], pbc=band["pbc"]) for p in band["positions"]]


def largest_force(path: Path) -> float:
    """Largest DFT force on an atom (eV/A)."""
    rows = re.findall(r"atom\s+\d+\s+type\s+\d+\s+force =\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", path.read_text())
    return float(np.linalg.norm(np.array(rows, float), axis=1).max() * dft.RYDBERG / 0.529177210903)


def analyse() -> None:
    records = json.loads((MODEL / "ml_neb_records.json").read_text())["records"]
    stored = {r["unit_id"]: r for r in records if r["unit_id"] in CANDIDATES}
    out = {"plan_sha256": hashlib.sha256((dft.ROOT / "docs/candidate_dft_plan.md").read_bytes()).hexdigest()}
    for hop, (name, _, _) in CANDIDATES.items():
        predicted = np.array(stored[hop]["energies_eV"])
        row = {"hop": hop, "predicted_eV": float(np.ptp(predicted)), "predicted_profile_eV": (predicted - predicted[0]).tolist()}
        for setting in ("nm", "sp", "k2"):
            wanted = [i for h, s, i in jobs() if (h, s) == (hop, setting)]
            files = [next((f for m in (0.3, 0.1) if dft.read_output(f := RUNS / setting / f"{hop}.{i}.mix{m}.out")), None) for i in wanted]
            if not wanted or None in files:
                row[setting] = None
                continue
            found = [dft.read_output(f) for f in files]
            energy = np.array([f["energy_eV"] for f in found])
            row[setting] = {"images": wanted, "barrier_eV": float(np.ptp(energy)), "profile_eV": (energy - energy[0]).tolist(),
                            "total_magnetisation": [f["total_magnetisation"] for f in found],
                            "absolute_magnetisation": [f["absolute_magnetisation"] for f in found],
                            "largest_force_eV_per_A": [largest_force(f) for f in files]}
        if row["nm"] and row["sp"]:
            both = [row[s]["barrier_eV"] for s in ("nm", "sp")]
            row["decision"] = "fast" if max(both) < FAST else "slow" if min(both) > SLOW else "unclear"
            row["steady_magnetisation"] = bool(np.ptp(row["sp"]["total_magnetisation"]) <= 1.0)
        out[name] = row
    RESULT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "analyse"))
    parser.add_argument("--pw", default="mpirun -np 10 pw.x")
    parser.add_argument("--pseudo", type=Path)
    args = parser.parse_args()
    run(args.pw, args.pseudo) if args.action == "run" else analyse()


if __name__ == "__main__":
    main()
