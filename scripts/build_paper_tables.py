"""LaTeX table bodies for the manuscript, generated from completed production outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from e3sse.figures.publication_style import MODEL_ORDER, MODEL_SHORT_NAMES


def barrier_table(run: Path, study1: Path) -> str:
    transfer = json.loads((run / "transfer/transfer_results.json").read_text())["results"]
    linear = json.loads((run / "linear_recalibration_comparator/linear_recalibration.json")
                        .read_text())
    summary = pd.read_csv(study1 / "derived/study1_model_summary.csv")
    s_bar = summary[summary.population == "primary"].set_index("model").s_bar
    rows = []
    for m in MODEL_ORDER:
        methods = transfer[m]["methods"]
        b3 = methods["B3_srt_material"]
        ci = b3["bootstrap"]["rho_srt_ci95"]
        mae = [b3["raw"]["mae_eV"]] + [methods[k]["method"]["mae_eV"] for k in (
            "B1_srt_global", "B2_srt_family", "B3_srt_material", "B4_srt_gated_correct_or_raw",
            "B6_oracle_own_path")] + [linear[m]["B5"]["mae_eV"]]
        rows.append(" & ".join([MODEL_SHORT_NAMES[m], f"{s_bar[m]:.2f}",
                                f"${b3['raw']['signed_mean_error_eV']:+.2f}$",
                                *(f"{v:.3f}" for v in mae),
                                f"${b3['rho_srt']:.2f}$ [${ci['low']:.2f}$, ${ci['high']:.2f}$]"])
                    + r" \\")
    return "\n".join(rows) + "\n"


def selection_table(run: Path) -> str:
    results = json.loads((run / "controlled_selection/study4_selection.json").read_text())["results"]
    rows = []
    for m in MODEL_ORDER:
        cells = [MODEL_SHORT_NAMES[m]]
        for key in ("raw|c=0.5|alpha=0.2|naive", "raw|c=0.5|alpha=0.2|BH",
                    "SRT_family|c=0.5|alpha=0.2|BH",
                    "SRT_gated_correct_or_raw|c=0.5|alpha=0.2|BH", "raw|c=0.5|alpha=0.1|BH"):
            r = results[m][key]
            cells.append(f"{r['realized_fdr']['realized_fdr']:.2f}/{r['mean_power']:.2f}")
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows) + "\n"


def checks(run: Path) -> dict:
    results = json.loads((run / "controlled_selection/study4_selection.json").read_text())["results"]
    identical = all(results[m][k.replace("raw|", "SRT_global|")] == results[m][k]
                    for m in results for k in results[m]
                    if k.startswith("raw|") and not k.endswith("naive"))
    transfer = json.loads((run / "transfer/transfer_results.json").read_text())["results"]
    sets = json.loads((run / "transfer/transfer_hop_sets.json").read_text())["hop_sets"]
    hops = pd.DataFrame(json.loads((run / "transfer/transfer_hop_records.json").read_text()))
    budget = {}
    for m in MODEL_ORDER:
        g = hops[(hops.model == m) & hops.hop_id.isin(sets[m]["label_budget_hops"])]
        rows = transfer[m]["label_budget_downstream"]["rows"]
        budget[MODEL_SHORT_NAMES[m]] = {
            "hops": len(g), "systems": int(g.chemical_system.nunique()),
            "raw_mae": round(float((g.raw_barrier_eV - g.dft_barrier_eV).abs().mean()), 3),
            "all_frames_mae": round(float((g.srt_material_eV - g.dft_barrier_eV).abs().mean()), 3),
            **{f"K={r['K']}": round(r["mean_abs_srt_error_eV"], 3) for r in rows}}
    return {"global_scale_selection_identical_to_raw": identical, "label_budget": budget}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--study1-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "barriers.tex").write_text(barrier_table(args.run_dir, args.study1_dir))
    (args.output_dir / "selection.tex").write_text(selection_table(args.run_dir))
    print(json.dumps(checks(args.run_dir), indent=1))


if __name__ == "__main__":
    main()
