"""Compute DFT barriers with and without spin polarisation and U on published paths (docs/level_of_theory_plan.md).

    python scripts/check_level_of_theory.py list
    python scripts/check_level_of_theory.py run --settings nm spu --pw "mpirun -np 6 pw.x" --pseudo DIR
    python scripts/check_level_of_theory.py analyse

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
import sys
import time
from pathlib import Path

import numpy as np
from ase.data import atomic_masses, atomic_numbers
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import confirm_barrier_findings as published

DATA = ROOT / "data/raw/nebDFT2k"
RUNS = ROOT / "outputs/level_of_theory"
RESULT = ROOT / "outputs/paper/level_of_theory.json"
RYDBERG = 13.605693122994
MAX_ATOMS, MAX_BARRIER = 63, 3.0
PILOT = "mp-774631_2_4_0_0_0"
HUBBARD_U = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}
SHELL = {"Mo": "4d", "W": "5d"}
START_MOMENT = 5.0
POTENTIALS = ("SevenNet-OMat", "MACE-MP-0", "SevenNet-0")


def path_images(edge: str) -> list:
    return read(DATA / f"{edge}_relaxed.xyz", ":")


def chosen_hops():
    """One hop per chemical system by hash; no error enters the choice."""
    hops = published.load_nebdft2k(("train", "val", "test"))
    hops = hops[(hops.edge_id != PILOT) & (hops.dft < MAX_BARRIER)].copy()
    has_metal = hops.system.map(lambda s: bool(set(s.split("-")) & set(HUBBARD_U)))
    hops = hops[(hops.host == "mismatched") | ((hops.host == "matched") & has_metal)]
    hops["atoms"] = [int((DATA / f"{e}_relaxed.xyz").open().readline()) for e in hops.edge_id]
    hops = hops[hops.atoms <= MAX_ATOMS].copy()
    hops["order"] = hops.edge_id.map(lambda e: hashlib.sha256(e.encode()).hexdigest())
    return hops.sort_values("order").groupby(["host", "system"], as_index=False).first()


def write_input(path: Path, atoms, setting: str, pseudo: Path, mixing: float) -> None:
    library = json.loads(next(pseudo.glob("SSSP*efficiency.json")).read_text())
    files = {p.name: p for p in pseudo.rglob("*") if p.is_file()}
    elements = sorted(set(atoms.get_chemical_symbols()))
    ecutwfc = max(50.0, *(library[e]["cutoff_wfc"] for e in elements))
    ecutrho = max(8 * ecutwfc, *(library[e]["cutoff_rho"] for e in elements))
    folder = path.with_suffix(".pseudo")
    folder.mkdir(exist_ok=True)
    valence = {}
    for e in elements:
        source = files[library[e]["filename"]]
        if hashlib.md5(source.read_bytes()).hexdigest() != library[e]["md5"]:
            raise ValueError(f"pseudopotential {source} does not match its checksum")
        shutil.copy(source, folder)
        text = source.read_text(errors="ignore")
        found = re.search(r'z_valence="\s*([\d.Ee+-]+)', text) or re.search(r"([\d.]+)\s+Z valence", text)
        valence[e] = float(found[1])
    lines = [
        "&control",
        f" calculation='scf', prefix='x', outdir='{path.with_suffix('.tmp')}', pseudo_dir='{folder}', disk_io='nowf'",
        "/",
        "&system",
        f" ibrav=0, nat={len(atoms)}, ntyp={len(elements)}, ecutwfc={ecutwfc}, ecutrho={ecutrho}",
        f" occupations='smearing', smearing='gaussian', degauss={0.1 / RYDBERG:.8f}",
    ]
    if setting != "nm":
        lines.append(" nspin=2")
        lines += [
            f" starting_magnetization({i})={START_MOMENT / valence[e] if e in HUBBARD_U else 0.0:.4f}"
            for i, e in enumerate(elements, 1)
        ]
    lines += ["/", "&electrons", f" conv_thr=1e-6, mixing_beta={mixing}, mixing_mode='local-TF', electron_maxstep=200", "/"]
    lines.append("ATOMIC_SPECIES")
    lines += [f"{e} {atomic_masses[atomic_numbers[e]]:.4f} {library[e]['filename']}" for e in elements]
    lines.append("CELL_PARAMETERS angstrom")
    lines += ["{:.10f} {:.10f} {:.10f}".format(*v) for v in atoms.cell]
    lines.append("ATOMIC_POSITIONS angstrom")
    lines += ["{} {:.10f} {:.10f} {:.10f}".format(e, *p) for e, p in zip(atoms.get_chemical_symbols(), atoms.positions)]
    # The same single k-point; pw.x has no real-wavefunction shortcut for U on orthogonalised orbitals.
    lines += ["K_POINTS automatic", "1 1 1 0 0 0"] if setting == "spu" else ["K_POINTS gamma"]
    if setting == "spu":
        lines.append("HUBBARD (ortho-atomic)")
        lines += [f"U {e}-{SHELL.get(e, '3d')} {HUBBARD_U[e]}" for e in elements if e in HUBBARD_U]
    path.write_text("\n".join(lines) + "\n")


def read_output(path: Path) -> dict | None:
    """Energy at zero smearing (eV) and magnetisation of a converged run."""
    text = path.read_text(errors="ignore") if path.exists() else ""
    if "convergence has been achieved" not in text or "JOB DONE" not in text:
        return None
    last = lambda pattern: (re.findall(pattern, text, re.MULTILINE) or [None])[-1]
    free = float(last(r"^!\s+total energy\s+=\s+(-?[\d.]+)"))
    smearing = float(last(r"smearing contrib\. \(-TS\)\s+=\s+(-?[\d.]+)") or 0.0)
    total, absolute = last(r"total magnetization\s+=\s+(-?[\d.]+)"), last(r"absolute magnetization\s+=\s+(-?[\d.]+)")
    return {
        "energy_eV": (free - smearing / 2) * RYDBERG,
        "total_magnetisation": float(total) if total else 0.0,
        "absolute_magnetisation": float(absolute) if absolute else 0.0,
    }


def run(settings: list[str], command: str, pseudo: Path) -> None:
    hops = chosen_hops()
    for setting in settings:
        for hop in hops.itertuples():
            for number, atoms in enumerate(path_images(hop.edge_id)):
                stem = RUNS / setting / f"{hop.edge_id}.{number}"
                stem.parent.mkdir(parents=True, exist_ok=True)
                for mixing in (0.3, 0.1):
                    output = Path(f"{stem}.mix{mixing}.out")
                    if output.exists() and "JOB DONE" in output.read_text(errors="ignore"):
                        if read_output(output):
                            break
                        continue
                    source = output.with_suffix(".in")
                    write_input(source, atoms, setting, pseudo, mixing)
                    start = time.time()
                    with output.open("w") as handle:
                        code = subprocess.run([*shlex.split(command), "-in", str(source)], stdout=handle, stderr=subprocess.STDOUT, check=False).returncode
                    shutil.rmtree(source.with_suffix(".tmp"), ignore_errors=True)
                    shutil.rmtree(source.with_suffix(".pseudo"), ignore_errors=True)
                    done = read_output(output)
                    print(setting, hop.system, hop.edge_id, number, f"mix={mixing} exit={code} {time.time() - start:.0f}s", "converged" if done else "NOT converged", flush=True)
                    if done:
                        break


def analyse() -> None:
    from scipy.stats import spearmanr, wilcoxon

    rng = np.random.default_rng(0)
    rows = []
    for _, hop in chosen_hops().iterrows():
        row = {"edge_id": hop.edge_id, "system": hop.system, "host": hop.host, "atoms": int(hop.atoms), "published": float(hop.dft)}
        row |= {p: float(hop[p]) for p in POTENTIALS}
        count = len(path_images(hop.edge_id))
        for setting in ("nm", "sp", "spu"):
            found = [next((r for m in (0.3, 0.1) if (r := read_output(RUNS / setting / f"{hop.edge_id}.{i}.mix{m}.out"))), None) for i in range(count)]
            if all(found):
                energy = [f["energy_eV"] for f in found]
                row[setting] = max(energy) - min(energy)
                row[f"{setting}_relative_energies"] = [e - energy[0] for e in energy]
                row[f"{setting}_total_magnetisation"] = [f["total_magnetisation"] for f in found]
                row[f"{setting}_absolute_magnetisation"] = [f["absolute_magnetisation"] for f in found]
            else:
                row[setting] = None
        rows.append(row)

    def compare(selection: list[dict], potential: str, setting: str) -> dict:
        used = [r for r in selection if r["nm"] is not None and r[setting] is not None]
        if len(used) < 5:
            return {"hops": len(used)}
        before = np.array([abs(r[potential] - r["nm"]) for r in used])
        after = np.array([abs(r[potential] - r[setting]) for r in used])
        shift = np.array([r[setting] - r["nm"] for r in used])
        gap = np.array([r[potential] - r["nm"] for r in used])
        draws = rng.integers(0, len(used), (10000, len(used)))
        rho = spearmanr(shift, gap)
        return {
            "hops": len(used),
            "median_error_nm": float(np.median(before)),
            f"median_error_{setting}": float(np.median(after)),
            "median_reduction": float(np.median(before - after)),
            "median_reduction_interval": np.percentile(np.median((before - after)[draws], axis=1), [2.5, 97.5]).tolist(),
            "hops_with_smaller_error": int((after < before).sum()),
            "wilcoxon_p_one_sided": float(wilcoxon(before, after, alternative="greater").pvalue),
            "spearman_shift_gap": float(rho.statistic),
            "spearman_p": float(rho.pvalue),
        }

    test = [r for r in rows if r["host"] == "mismatched"]
    control = [r for r in rows if r["host"] == "matched"]
    reproduced = [r for r in test if r["nm"] is not None and abs(r["nm"] - r["published"]) <= 0.05]
    steady = [r for r in test if r["spu"] is not None and np.ptp(r["spu_total_magnetisation"]) <= 1.0]
    result = {
        "plan_sha256": hashlib.sha256((ROOT / "docs/level_of_theory_plan.md").read_bytes()).hexdigest(),
        "hops": rows,
        "check": {
            "hops_with_nm": sum(r["nm"] is not None for r in rows),
            "within_0.05_eV": sum(r["nm"] is not None and abs(r["nm"] - r["published"]) <= 0.05 for r in rows),
            "median_difference": float(np.median([abs(r["nm"] - r["published"]) for r in rows if r["nm"] is not None] or [np.nan])),
        },
        "primary": compare(test, "SevenNet-OMat", "spu"),
        "primary_reproduced_hops_only": compare(reproduced, "SevenNet-OMat", "spu"),
        "primary_steady_magnetisation_only": compare(steady, "SevenNet-OMat", "spu"),
        "secondary": {f"{p} {s}": compare(test, p, s) for p in POTENTIALS for s in ("spu", "sp") if (p, s) != ("SevenNet-OMat", "spu")},
        "control_median_abs_shift": {
            s: float(np.median([abs(r[s] - r["nm"]) for r in control if r["nm"] is not None and r[s] is not None] or [np.nan])) for s in ("sp", "spu")
        },
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "hops"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("list", "run", "analyse"))
    parser.add_argument("--settings", nargs="+", choices=("nm", "sp", "spu"), default=["nm", "spu", "sp"])
    parser.add_argument("--pw", default="mpirun -np 6 pw.x")
    parser.add_argument("--pseudo", type=Path)
    args = parser.parse_args()
    if args.action == "list":
        print(chosen_hops()[["host", "system", "edge_id", "atoms"]].to_string(index=False))
    elif args.action == "run":
        if args.pseudo is None:
            parser.error("--pseudo is required for run")
        run(args.settings, args.pw, args.pseudo.resolve())
    else:
        analyse()


if __name__ == "__main__":
    main()
