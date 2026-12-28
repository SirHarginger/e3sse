"""Rebuild the reliability, selection, screening, weights and candidate figures."""

from __future__ import annotations

import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import paper_style as ps
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Outline
from matplotlib.ticker import NullFormatter
from scipy.interpolate import PchipInterpolator
from scipy.stats import gaussian_kde

MM = 1 / 25.4
INK, MUTED, GRID = ps.DFT, "#5F6570", "#E4E6EA"
MATCHED, MISMATCHED = "#1F6FB4", "#D9642B"
MODEL_IDS = list(ps.MODELS)
NAMES = [name for name, _ in ps.MODELS.values()]
COLOURS = [colour for _, colour in ps.MODELS.values()]
TICK_NAMES = [name.replace("M3GNet-", "M3GNet-\n").replace("-OMat", "-\nOMat").replace("Net-0", "Net-\n0")
              .replace("MACE-", "MACE-\n") for name in NAMES]
WHITE_EDGE = {"markeredgecolor": "white", "markeredgewidth": 0.7}


def load(relative: str):
    return json.loads((ps.RUN / relative).read_text())


def derived(name: str) -> pd.DataFrame:
    return pd.read_csv(ps.RUN / f"publication/derived/{name}.csv")


def tint(colour: str, amount: float) -> tuple[float, ...]:
    return tuple(1 - (1 - c) * amount for c in to_rgb(colour))


def axes_mm(fig, left: float, bottom: float, width: float, height: float, **kwargs):
    total_w, total_h = fig.get_size_inches() / MM
    return fig.add_axes((left / total_w, bottom / total_h, width / total_w, height / total_h),
                        **kwargs)


def letter(ax, name: str, left_mm: float = 11, up_mm: float = 1.5) -> None:
    box = ax.get_position()
    width, height = ax.figure.get_size_inches() / MM
    ax.figure.text(box.x0 - left_mm / width, box.y1 + up_mm / height, f"({name})",
                   fontsize=9, fontweight="bold", ha="left", va="bottom")


def transfer_hops() -> pd.DataFrame:
    hops = pd.DataFrame(load("transfer/transfer_hop_records.json"))
    hops["rho_F"] = [scores["rho_F"] for scores in hops.scores]
    hops["passed"] = hops.gate_passes.eq(True)
    raw = (hops.raw_barrier_eV - hops.dft_barrier_eV).abs()
    hops["corrected_error"] = (hops.srt_material_eV - hops.dft_barrier_eV).abs()
    hops["gated_error"] = hops.corrected_error.where(hops.passed, raw)
    return hops


def draw_blow_up(fig, hops: pd.DataFrame) -> None:
    ax = axes_mm(fig, 13, 79, 66, 47)
    top = axes_mm(fig, 13, 127, 66, 11, sharex=ax)
    bar = axes_mm(fig, 18, 88, 22, 2)
    data = hops.dropna(subset=["corrected_error"]).sort_values("rho_F")
    norm = PowerNorm(3, vmin=0.27, vmax=1)
    cmap = "viridis_r"
    rejected, passed = data[~data.passed], data[data.passed]
    ax.scatter(rejected.s_material, rejected.corrected_error, c=rejected.rho_F, cmap=cmap,
               norm=norm, s=9, lw=0, alpha=0.75)
    points = ax.scatter(passed.s_material, passed.corrected_error, c=passed.rho_F, cmap=cmap,
                        norm=norm, s=13, lw=0.55, edgecolor=INK)
    ax.set(xscale="log", yscale="log", xlim=(0.004, 2), ylim=(3e-4, 1500),
           xlabel=r"Force scale $\hat{s}$ of the material",
           ylabel=r"Corrected barrier error (eV)")
    ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    worst = data.loc[data.corrected_error.idxmax()]
    ax.annotate(f"{worst.corrected_error:.0f} eV", (worst.s_material, worst.corrected_error),
                (5, 6), textcoords="offset points", va="center", fontsize=7.5,
                color=INK, fontweight="bold")
    colorbar = fig.colorbar(points, cax=bar, orientation="horizontal", ticks=[0.3, 0.7, 0.9, 1])
    colorbar.solids.set_edgecolor("face")
    bar.tick_params(labelsize=7, length=2, top=False)
    bar.set_title(r"Non-collinearity $\rho_F$", fontsize=7, pad=2.5)

    bins = np.geomspace(0.004, 2, 46)
    top.hist([passed.s_material, rejected.s_material], bins, stacked=True,
             color=[ps.GATED, "#C9CDD5"], lw=0)
    top.set_yticks([])
    top.tick_params(which="both", labelbottom=False, bottom=False, top=False)
    top.spines[["top", "left", "right"]].set_visible(False)
    top.text(0.02, 0.84, f"Rejected by gate ({len(rejected)})", transform=top.transAxes,
             color=MUTED, fontsize=7, va="center")
    top.text(0.02, 0.48, f"Passed gate, outlined ({len(passed)})", transform=top.transAxes,
             color="#1E7551", fontsize=7, va="center")
    letter(top, "a", up_mm=-2)


def half_violin(ax, values, centre: float, side: int, colour: str) -> None:
    logs = np.log10(values)
    grid = np.linspace(logs.min(), logs.max(), 300)
    density = gaussian_kde(logs, 0.25)(grid)
    edge = centre + side * 0.42 * density / density.max()
    ax.fill_betweenx(10**grid, centre, edge, color=tint(colour, 0.78), lw=0)
    ax.plot(edge, 10**grid, color=colour, lw=0.7)


def draw_error_violins(fig, hops: pd.DataFrame, summary: dict) -> None:
    ax = axes_mm(fig, 95, 79, 92, 55)
    for x, (model, name) in enumerate(zip(MODEL_IDS, NAMES, strict=True)):
        group = hops[hops.model.eq(model)]
        stats = summary[f"tm_hubbard_u_secondary|{name}"]
        half_violin(ax, group.corrected_error.dropna(), x - 0.02, -1, ps.CORRECTED)
        half_violin(ax, group.gated_error.dropna(), x + 0.02, 1, ps.GATED)
        ax.plot([x - 0.4, x - 0.02], [stats["srt_mae_ungated_supported"]] * 2, color=INK, lw=1.4)
        ax.plot([x + 0.02, x + 0.4], [stats["correct_or_raw_mae"]] * 2, color=INK, lw=1.4)
        for y, key, colour in ((0.955, "raw_mae", ps.RAW),
                               (0.895, "srt_mae_ungated_supported", ps.CORRECTED),
                               (0.835, "correct_or_raw_mae", ps.GATED)):
            ax.text(x, y, f"{stats[key]:.2f}", transform=ax.get_xaxis_transform(), ha="center",
                    va="center", color=colour, fontsize=7.5)
    for y, label, colour in ((0.955, "Raw", ps.RAW), (0.895, "Corrected", ps.CORRECTED),
                             (0.835, "Gated", ps.GATED)):
        ax.text(-0.62, y, label, transform=ax.get_xaxis_transform(), ha="right", va="center",
                color=colour, fontsize=7.5)
    ax.text(-0.62, 1.03, "MAE (eV)", transform=ax.get_xaxis_transform(), ha="right",
            va="center", fontsize=7.5)
    ax.set(yscale="log", xlim=(-1.75, 5.55), ylim=(1e-4, 2e4), ylabel="Barrier error (eV)")
    ax.set_xticks(range(6), TICK_NAMES, fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    letter(ax, "b")


def spread(values: np.ndarray, gap: float) -> np.ndarray:
    order = np.argsort(values)
    placed = values[order].astype(float)
    for _ in range(200):
        for i in range(len(placed) - 1):
            overlap = gap - (placed[i + 1] - placed[i])
            if overlap > 0:
                placed[i] -= overlap / 2
                placed[i + 1] += overlap / 2
    result = np.empty_like(placed)
    result[order] = placed
    return result


def draw_risk_coverage(fig) -> None:
    ax = axes_mm(fig, 13, 12, 49, 50)
    curves = derived("risk_coverage_curves").query("score == 'rho_F'")
    ends = []
    for model, colour in zip(MODEL_IDS, COLOURS, strict=True):
        curve = curves[curves.model.eq(model)].sort_values("coverage")
        final = curve.risk_eV.iloc[-1]
        ends.append(final)
        ax.axhline(final, color=colour, lw=0.7, ls=(0, (1.5, 2)))
        ax.plot(curve.coverage, curve.risk_eV, color=colour, lw=1.7)
    for y, end, name, colour in zip(spread(np.array(ends), 0.019), ends, NAMES, COLOURS,
                                    strict=True):
        ax.annotate(name, (1.0, end), (1.045, y), color=ps.TEXT.get(colour, colour), fontsize=7, va="center",
                    annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": colour, "lw": 0.6,
                                "shrinkA": 0, "shrinkB": 0})
    ax.set(xlim=(0, 1), ylim=(0, 0.37), xlabel=r"Fraction of hops kept, lowest $\rho_F$ first",
           ylabel="MAE of corrected barriers (eV)")
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    letter(ax, "c")


def draw_ranking_gain(fig) -> None:
    ax = axes_mm(fig, 107, 12, 36, 50)
    records = load("reliability/reliability_results.json")["models"]
    summary = derived("risk_coverage_summary").set_index(["model", "score"]).aurc
    for y, (model, colour) in enumerate(zip(MODEL_IDS, COLOURS, strict=True)):
        result = records[model]["P4"]
        ax.plot([result["ci95"]["low"], result["ci95"]["high"]], [y, y], color=colour, lw=2.2,
                solid_capstyle="round", alpha=0.45)
        ax.plot(result["delta_aurc"], y, "o", ms=6, color=colour, **WHITE_EDGE)
        by_size = (summary[model, "abs_raw_barrier_baseline"]
                   - records[model]["random_aurc_selective"])
        ax.plot(by_size, y + 0.27, "D", ms=3.6, mfc="white", mec=INK, mew=0.8)
    ax.axvline(0, color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.set(xlim=(-0.21, 0.1), ylim=(5.6, -0.95), xlabel="Change in AURC against\nrandom order (eV)")
    ax.set_yticks(range(6), NAMES)
    ax.set_xticks([-0.2, -0.1, 0, 0.1], ["−0.2", "−0.1", "0", "0.1"])
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=5.5, color=MUTED, label=r"By $\rho_F$"),
        Line2D([], [], marker="D", ls="", ms=3.6, mfc="white", mec=INK, label="By barrier size")],
        loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, handletextpad=0.1,
        columnspacing=0.8, borderpad=0.2)
    letter(ax, "d", left_mm=21)


def draw_gate_cost(fig, summary: dict) -> None:
    ax = axes_mm(fig, 148, 12, 39, 50)
    styles = (("raw_mae", ps.RAW, "o", "Raw"), ("srt_mae_ungated_supported", ps.CORRECTED, "s",
                                               "Corrected"), ("correct_or_raw_mae", ps.GATED,
                                                              "^", "Gated"))
    for y, name in enumerate(NAMES):
        stats = summary[f"primary|{name}"]
        values = [stats[key] for key, *_ in styles]
        lanes = [y - 0.22, y, y + 0.22]
        ax.plot(values, lanes, color="#C9CDD5", lw=1.1, zorder=1)
        for value, lane, (_, colour, marker, _) in zip(values, lanes, styles, strict=True):
            ax.plot(value, lane, marker, ms=5.5, color=colour, **WHITE_EDGE)
    ax.set(xlim=(0.05, 0.5), ylim=(5.6, -0.95), xlabel="MAE over the 25\nfirst-stage hops (eV)")
    ax.set_yticks(range(6), [])
    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], marker=m, ls="", ms=5.5, color=c, label=n)
                       for _, c, m, n in styles], loc="lower right", handletextpad=0.2)
    letter(ax, "e", left_mm=3)


def reliability(posthoc: dict) -> None:
    fig = plt.figure(figsize=(ps.DOUBLE, 142 * MM))
    hops = transfer_hops()
    secondary = hops[hops.population.eq("tm_hubbard_u_secondary")]
    draw_blow_up(fig, secondary)
    draw_error_violins(fig, secondary, posthoc["populations"])
    draw_risk_coverage(fig)
    draw_ranking_gain(fig)
    draw_gate_cost(fig, posthoc["populations"])
    ps.save(fig, "reliability")


PREDICTORS = (("raw", "Raw barriers"), ("SRT_family", "Family-corrected barriers"))


def draw_fdr_power(fig, results: dict, predictor: str, title: str, left: float, name: str) -> None:
    ax = axes_mm(fig, left, 72, 80, 56)
    ax.axhspan(0.2, 0.4, color="#FBEDEE", lw=0)
    ax.axhline(0.2, color=ps.RAW, lw=1, ls=(0, (4, 3)))
    for model, colour in zip(MODEL_IDS, COLOURS, strict=True):
        ends = []
        for procedure in ("naive", "BH"):
            entry = results[model][f"{predictor}|c=0.5|alpha=0.2|{procedure}"]
            fdr = entry["realized_fdr"]
            ends.append((entry["mean_power"], fdr["realized_fdr"]))
            ax.errorbar(*ends[-1], yerr=fdr["mc_se"], xerr=entry["power_mc_se"], color=colour,
                        lw=0.8, alpha=0.6, zorder=2)
        ax.annotate("", ends[1], ends[0], zorder=3, arrowprops={
            "arrowstyle": "-|>,head_width=0.22,head_length=0.45", "color": colour, "lw": 1.5,
            "shrinkA": 3, "shrinkB": 3,
            "connectionstyle": f"arc3,rad={0.12 if ends[0][0] - ends[1][0] > 0.1 else 0}"})
        marker = ps.MARKERS[NAMES[MODEL_IDS.index(model)]]
        ax.plot(*ends[0], marker, ms=5.5, mfc="white", mec=colour, mew=1.4, zorder=4)
        ax.plot(*ends[1], marker, ms=6, color=colour, zorder=5, **WHITE_EDGE)
    ax.set(xlim=(0.5, 1.04), ylim=(0, 0.4), xlabel="Power")
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.text(0.03, 0.95, title, transform=ax.transAxes, va="top", fontsize=8.5)
    letter(ax, name, left_mm=11 if name == "a" else 5)
    return ax


def draw_power_change(fig, results: dict) -> None:
    rows = (("SRT_family", "s", "Family correction"),
            ("SRT_gated_correct_or_raw", "o", "Gated correction"))
    for left, threshold, name in ((25, 0.5, "c"), (63, 0.3, "")):
        ax = axes_mm(fig, left, 12, 35, 42)
        ax.axvline(0, color=INK, lw=0.8, ls=(0, (4, 3)))
        for y, (model, colour) in enumerate(zip(MODEL_IDS, COLOURS, strict=True)):
            if y % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color="#F5F6F8", lw=0)
            for offset, (predictor, marker, _) in zip((-0.19, 0.19), rows, strict=True):
                entry = results[model][f"{predictor}-raw|c={threshold}|alpha=0.2|BH"]
                interval = entry["ci95"]
                ax.plot([interval["low"], interval["high"]], [y + offset] * 2, color=colour, lw=1.4)
                ax.plot(entry["mean_power_difference"], y + offset, marker, ms=4.6, color=colour,
                        mec="white", mew=0.4)
        ax.set(xlim=(-0.135, 0.09), ylim=(5.5, -0.5), xlabel="Change in power")
        ax.set_xticks([-0.1, 0], ["−0.1", "0"])
        ax.set_xticks([-0.05, 0.05], minor=True)
        ax.set_yticks(range(6), NAMES if name else [])
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"$c$ = {threshold} eV", fontsize=8, pad=4)
        if name:
            letter(ax, name, left_mm=23, up_mm=6)
            ax.legend(handles=[Line2D([], [], marker=m, ls="", ms=5, color=MUTED, label=label)
                               for _, m, label in rows], loc="lower left", ncol=2,
                      bbox_to_anchor=(0.12, 1.09), handletextpad=0.1, columnspacing=1.2)


def draw_all_settings(fig, results: dict) -> None:
    ax = axes_mm(fig, 116, 14, 71, 44)
    groups = [("naive", c, 0.2) for c in (0.5, 0.3)] + [
        ("BH", c, alpha) for alpha in (0.2, 0.1) for c in (0.5, 0.3)]
    predictors = (("raw", "o"), ("SRT_family", "s"), ("SRT_gated_correct_or_raw", "^"))
    for x, (procedure, threshold, alpha) in enumerate(groups):
        if procedure == "BH":
            ax.fill_between([x - 0.45, x + 0.45], 0, alpha, color="#EAF4F1", lw=0)
            ax.plot([x - 0.45, x + 0.45], [alpha, alpha], color=ps.RAW, lw=1.1, ls=(0, (4, 3)))
        for lane, (model, colour) in enumerate(zip(MODEL_IDS, COLOURS, strict=True)):
            for predictor, marker in predictors:
                entry = results[model][f"{predictor}|c={threshold}|alpha={alpha}|{procedure}"]
                ax.plot(x + (lane - 2.5) * 0.145, entry["realized_fdr"]["realized_fdr"], marker,
                        ms=3.8, color=colour, mec="white", mew=0.35)
    ax.axvline(1.5, color="#B9BEC7", lw=0.8)
    ax.set(xlim=(-0.55, 5.55), ylim=(0, 0.52), ylabel="Realised false discovery rate")
    ax.set_xticks(range(6), [f"{threshold} eV" for _, threshold, _ in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    for x, text in ((0.5, "Naive"), (2.5, "Conformal\n$\\alpha$ = 0.2"),
                    (4.5, "Conformal\n$\\alpha$ = 0.1")):
        ax.text(x, -0.115, text, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8)
    ax.legend(handles=[Line2D([], [], marker=marker, ls="", ms=4.5, color=MUTED, label=label)
                       for (_, marker), label in zip(predictors, ("Raw", "Family", "Gated"),
                                                     strict=True)],
              loc="upper right", title="Barrier used", alignment="left", handletextpad=0.2)
    letter(ax, "d", left_mm=11, up_mm=2)


def selection() -> None:
    study = load("controlled_selection/study4_selection.json")
    fig = plt.figure(figsize=(ps.DOUBLE, 134 * MM))
    first, second = (draw_fdr_power(fig, study["results"], predictor, title, left, name)
                     for (predictor, title), left, name in zip(PREDICTORS, (13, 105), "ab",
                                                               strict=True))
    first.set_ylabel("Realised false discovery rate")
    second.set_ylabel("")
    first.legend(handles=[Line2D([], [], marker=ps.MARKERS[name], ls="", ms=5.5, color=colour, label=name)
                          for name, colour in zip(NAMES, COLOURS, strict=True)],
                 loc="lower left", ncol=2, handletextpad=0.2, columnspacing=1)
    second.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec=MUTED, mew=1.4,
               label="Naive thresholding"),
        Line2D([], [], marker="o", ls="", ms=5.5, color=MUTED, label="Conformal selection"),
        Line2D([], [], color=ps.RAW, lw=1, ls=(0, (4, 3)), label="Nominal level")],
        loc="lower left", handletextpad=0.5)
    draw_power_change(fig, study["h5b"])
    draw_all_settings(fig, study["results"])
    ps.save(fig, "selection")


def ribbon(ax, x0: float, x1: float, start, end, colour, **kwargs) -> None:
    mid = (x0 + x1) / 2
    vertices = [(x0, start[1]), (mid, start[1]), (mid, end[1]), (x1, end[1]),
                (x1, end[0]), (mid, end[0]), (mid, start[0]), (x0, start[0]), (x0, start[0])]
    codes = [Outline.MOVETO] + [Outline.CURVE4] * 3 + [Outline.LINETO] + [Outline.CURVE4] * 3 + [
        Outline.CLOSEPOLY]
    ax.add_patch(PathPatch(Outline(vertices, codes), facecolor=colour, lw=0, **kwargs))


def screening_stages() -> list[tuple[int, str, str]]:
    units = load("development_population/population_manifest.json")["units"]
    sides = Counter((unit["side"], unit["role"]) for unit in units)
    counts = load("discovery_selection/discovery_selection.json")["funnel"]["counts"]
    outside = sides["Q", "excluded_gate0"]
    return [
        (outside + counts["gate1"], "candidate systems", "elements or hop length\nnot in the reference data"),
        (counts["gate1"], "covered", "path not built"),
        (counts["ml_neb_attempted"], "ML-NEB runs", "not converged"),
        (counts["ml_neb_converged"], "converged", "used to fit\nweights"),
        (counts["wcs_run"], "tested", "not selected"),
        (counts["selected"], "selected", ""),
    ]


def draw_attrition(fig) -> None:
    ax = axes_mm(fig, 4, 70, 182, 48)
    stages = screening_stages()
    xs = [0, 1.15, 2.1, 3.1, 4.1, 5.1]
    shades = LinearSegmentedColormap.from_list("flow", ["#1D3557", "#2B6C9E", "#4FB0AE"])
    for i, (x, (count, label, reason)) in enumerate(zip(xs, stages, strict=True)):
        colour = shades(i / 5)
        if count:
            ax.add_patch(Rectangle((x, -count), 0.07, count, color=colour, lw=0))
        else:
            ax.add_patch(Rectangle((x, -74), 0.07, 74, fill=False, ec=ps.RAW, lw=1,
                                   ls=(0, (2, 1.5))))
        ax.text(x + 0.035, 46, f"{count}", ha="center", va="bottom", fontsize=13,
                fontweight="bold", color=colour if count else ps.RAW)
        ax.text(x + 0.035, 40, label, ha="center", va="top", fontsize=7.5, color=INK)
        if i == len(stages) - 1:
            continue
        kept = stages[i + 1][0]
        lost = count - kept
        if kept:
            ribbon(ax, x + 0.07, xs[i + 1], (0, -kept), (0, -kept), tint("#2B6C9E", 0.3))
        drop = -kept - 60
        ribbon(ax, x + 0.07, x + 0.6, (-kept, -count), (drop, drop - lost), tint(ps.RAW, 0.35))
        ax.text(x + 0.64, drop - lost / 2, f"{lost}", va="center", fontsize=9, color=ps.RAW,
                fontweight="bold")
        ax.text(x + 0.64, drop - lost / 2 - 22, reason, va="top", fontsize=7, color=MUTED)
    ax.set(xlim=(-0.42, 5.4), ylim=(-450, 95))
    ax.axis("off")
    letter(ax, "a", left_mm=2, up_mm=-3)


def followup(name: str) -> dict:
    return json.loads((ps.ROOT / f"outputs/paper/followup_{name}.json").read_text())


def draw_pruning(fig, ratio: dict) -> None:
    """Chance of a non-empty list with a perfect predictor, against effective sample size."""
    ax = axes_mm(fig, 13, 12, 50, 48)
    settings = pd.DataFrame(followup("pruning")["settings"])
    styles = (("random_nonempty", "#7F4C98", "o", "Random pruning"),
              ("deterministic_nonempty", "#5F6570", "s", "Deterministic pruning"))
    for (_, rows), dash in zip(settings.groupby("calibration"), ((None, None), (5, 1.5), (1.5, 1.2)),
                               strict=True):
        for key, colour, marker, _ in styles:
            line, = ax.plot(rows.median_effective_size, rows[key], color=colour, marker=marker,
                            ms=4, mec="white", mew=0.5, lw=1.4)
            if dash[0]:
                line.set_dashes(dash)
    effective = ratio["diagnostics"]["calibration_effective_sample_size"]
    real = next(s for s in json.loads((ps.ROOT / "outputs/paper/robustness.json").read_text())[
        "screen_with_perfect_predictor"] if s["fast_share"] == 0.45)
    ax.axvline(effective, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
    for key, colour, marker, _ in styles:
        ax.plot(effective, real[key], marker=marker, ms=7, mfc="white", mec=colour, mew=1.6, zorder=5)
    ax.text(effective * 1.08, 0.36, "first screen", rotation=90, ha="left", va="center", fontsize=7,
            color=INK)
    ax.set(xscale="log", xlim=(6, 1500), ylim=(-0.04, 1.06), xlabel="Effective calibration size",
           ylabel="Chance of a non-empty list")
    ax.set_xticks([10, 100, 1000], ["10", "100", "1000"])
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ms=4, lw=1.4, label=t)
                       for _, c, m, t in styles], loc="lower center", bbox_to_anchor=(0.45, 0.985),
              ncol=2, handlelength=1.5, handletextpad=0.4, columnspacing=0.8)
    letter(ax, "b")


def draw_elimination(fig) -> None:
    ax = axes_mm(fig, 152, 12, 35, 48)
    hosts = followup("nebdft2k")["secondary"]["elimination"]
    ax.axvspan(0, 0.1, color="#ECEEF1", lw=0)
    for host, colour in (("matched", MATCHED), ("mismatched", MISMATCHED)):
        part = hosts[host]
        x, y = part["fast_lost"], part["removed"]
        ax.plot(x["ci95"], [y["estimate"]] * 2, color=tint(colour, 0.5), lw=1.6)
        ax.plot([x["estimate"]] * 2, y["ci95"], color=tint(colour, 0.5), lw=1.6)
        ax.plot(x["estimate"], y["estimate"], "o", ms=6.5, color=colour, mec="white", mew=0.6)
        ax.plot(part["fast_lost_bvse"]["estimate"], y["estimate"] - part["removed_minus_bvse"]["estimate"], "D",
                ms=5, mfc="white", mec=colour, mew=1.3)
        ax.text(0.355, y["estimate"] + 0.035, host.capitalize(), fontsize=7.5, color=colour,
                fontweight="bold", ha="right")
    ax.text(0.05, 0.97, "target", ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.set(xlim=(0, 0.37), ylim=(0, 1), xlabel="Share of fast hops lost", ylabel="Share of hops discarded")
    ax.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.5, color=MUTED, label="uMLIP"),
                       Line2D([], [], ls="", marker="D", ms=4.5, mfc="white", mec=MUTED, mew=1.2, label="Bond valence")],
              loc="lower center", bbox_to_anchor=(0.45, 0.985), ncol=2, handletextpad=0, columnspacing=0.4)
    letter(ax, "d", left_mm=10)


def draw_predictions(fig) -> None:
    """Predicted barriers of calibration hops and candidates in the two screens."""
    ax = axes_mm(fig, 90, 12, 48, 48)
    units = pd.read_csv(ps.ROOT / "outputs/paper/screen_unit_hosts.csv").set_index("unit_key").host
    second = json.loads((ps.ROOT / "outputs/paper/matched_screen.json").read_text())
    matched = pd.read_csv(ps.ROOT / "outputs/paper/matched_screen.csv").predicted_eV.to_numpy()
    weights = load("density_ratio/density_ratio.json")["calibration_weights"]
    calibration = {u["unit_key"]: u["prediction"]["prediction_eV"]
                   for u in load("deployment_calibration/deployed_units.json")["units"] if u["unit_key"] in weights}
    candidates = derived("prospective_candidates").set_index("unit_key").deployed_prediction_eV.to_dict()
    ax.axvspan(0.05, 0.5, color="#ECEEF1", lw=0, zorder=0)
    rows = ((3, "calibration", calibration), (2, "candidates", candidates),
            (1, "calibration", np.array(second["calibration_minima_eV"])), (0, "candidates", matched))
    ticks = []
    for y, label, values in rows:
        if isinstance(values, dict):
            colours = [MATCHED if units[k] == "matched" else MISMATCHED for k in values]
            values = np.array(list(values.values()))
        else:
            colours = [MATCHED] * len(values)
        offsets = swarm(np.log10(values), 0.062, 0.078)
        offsets *= min(1, 0.4 / np.abs(offsets).max())
        ax.scatter(values, y + offsets, s=7, color=colours, edgecolor="white", lw=0.25, zorder=2)
        ax.text(0.056, y + 0.31, f"{(values < 0.5).sum()} of {len(values)}", fontsize=7, color=INK, va="center")
        ticks.append((y, label))
    dft = json.loads((ps.ROOT / "outputs/paper/candidate_dft.json").read_text())
    checked = [r["predicted_eV"] for r in dft.values() if isinstance(r, dict)]
    ax.scatter(checked, [0] * len(checked), s=38, facecolor="none", edgecolor=INK, lw=0.9, zorder=3)
    ax.axhline(1.5, color="#B9BEC6", lw=0.8)
    ax.axvline(0.5, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set(xscale="log", xlim=(0.05, 11), ylim=(-0.5, 3.6), xlabel="Predicted barrier (eV)")
    ax.set_xticks([0.1, 0.5, 1, 5], ["0.1", "0.5", "1", "5"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([y for y, _ in ticks], [t for _, t in ticks])
    ax.tick_params(axis="y", length=0)
    for y, text in ((2.5, "First screen"), (0.5, "Second screen")):
        ax.text(-0.32, (y + 0.5) / 4, text, transform=ax.transAxes, rotation=90, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=INK)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.5, color=c, label=t)
                       for c, t in ((MATCHED, "Matched"), (MISMATCHED, "Other hosts"))],
              loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=2, handletextpad=0, columnspacing=0.8)
    letter(ax, "c", left_mm=18)


def swarm(values: np.ndarray, width: float, height: float) -> np.ndarray:
    placed: list[tuple[float, float]] = []
    offsets = np.zeros(len(values))
    for index in np.argsort(values):
        for step in range(400):
            offset = (step + 1) // 2 * 0.01 * (-1) ** step
            if all((values[index] - x) ** 2 / width**2 + (offset - y) ** 2 / height**2 >= 1
                   for x, y in placed):
                break
        placed.append((values[index], offset))
        offsets[index] = offset
    return offsets


def draw_weights(fig, ratio: dict, weighted: dict) -> None:
    ax = axes_mm(fig, 6, 12, 80, 48)
    alpha = weighted["alpha"]
    limit = alpha * weighted["total_calibration_weight"] / (1 - alpha)
    blocked = sum(weight > limit for weight in ratio["test_weights"].values())
    ax.fill_between([limit, 1500], -0.68, 0.62, color="#FBEDEE", lw=0)
    ax.text(165, 0.4, f"{blocked} cannot\nbe selected", color=ps.RAW, fontsize=7, ha="center",
            va="center", linespacing=1.1)
    groups = ((1.27, "calibration_weights", ps.NEUTRAL, "Calibration"),
              (0, "test_weights", ps.GATED, "Candidates"))
    for y, key, colour, label in groups:
        weights = np.array(list(ratio[key].values()))
        ax.scatter(weights, y + swarm(np.log10(weights), 0.2, 0.074), s=12, color=tint(colour, 0.85),
                   edgecolor="white", lw=0.4)
        ax.text(0.0009, y + 0.5, f"{label} ({len(weights)})", color=colour, fontsize=7.5,
                fontweight="bold", va="center")
    effective = ratio["diagnostics"]["calibration_effective_sample_size"]
    ax.text(0.0009, 1.64, f"effective size {effective:.1f}", fontsize=7, color=MUTED, va="center")
    ax.set(xscale="log", xlim=(6e-4, 1500), ylim=(-0.68, 1.92), xlabel="Density-ratio weight")
    ax.set_xticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.set_yticks([])
    ax.minorticks_off()


def weights(posthoc: dict) -> None:
    fig = plt.figure(figsize=(ps.SINGLE, 64 * MM))
    draw_weights(fig, load("density_ratio/density_ratio.json"), posthoc["weighted_selection"])
    ps.save(fig, "weights")


def screening() -> None:
    fig = plt.figure(figsize=(ps.DOUBLE, 120 * MM))
    draw_attrition(fig)
    draw_pruning(fig, load("density_ratio/density_ratio.json"))
    draw_predictions(fig)
    draw_elimination(fig)
    ps.save(fig, "screening")


def candidates() -> None:
    """Predicted and DFT energies on the relaxed path of each candidate that was checked."""
    results = json.loads((ps.ROOT / "outputs/paper/candidate_dft.json").read_text())
    done = {name: r for name, r in results.items() if isinstance(r, dict) and r["nm"] and r["sp"]}
    fig = plt.figure(figsize=(ps.SINGLE, 65 * MM))
    width = (74 - 10 * (len(done) - 1)) / len(done)
    titles = {"Li2NbF6": "$\\mathbf{Li_2NbF_6}$"}
    for i, (name, result) in enumerate(done.items()):
        ax = axes_mm(fig, 13 + i * (width + 10), 11, width, 42)
        profiles = ((result["predicted_profile_eV"], ps.CORRECTED, "s", 7, "SevenNet-OMat"),
                    (result["nm"]["profile_eV"], MUTED, "o", 5, "DFT, no spin"),
                    (result["sp"]["profile_eV"], INK, "D", 2.8, "DFT, spin-polarised"))
        x, fine = np.linspace(0, 1, len(result["predicted_profile_eV"])), np.linspace(0, 1, 200)
        ax.axhspan(0.4, 0.6, color="#EDEEF0", lw=0, zorder=0)
        ax.axhline(0.5, color=ps.RAW, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for energy, colour, marker, size, label in profiles:
            energy, computed = np.array(energy), len(energy)
            if computed < len(x):  # half of a symmetric path was computed
                energy = np.concatenate([energy, energy[-2::-1]])
            energy = energy - energy.min()
            ax.plot(fine, PchipInterpolator(x, energy)(fine), color=colour, lw=1.3, zorder=2)
            ax.plot(x[computed:], energy[computed:], marker, ms=size, mfc="none", mec=colour, mew=0.8, zorder=3)
            ax.plot(x[:computed], energy[:computed], marker, ms=size, color=colour, mec="white", mew=0.5, label=label, zorder=3)
        ax.set(xlim=(-0.06, 1.06), ylim=(-0.03, 0.68), xlabel="Position along the path")
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.text(0.5, 0.04, titles.get(name, name), transform=ax.transAxes, ha="center", fontsize=8, fontweight="bold")
        if i == 0:
            ax.text(0.5, 0.59, "unclear", color=MUTED, fontsize=7, ha="center", va="top")
            ax.text(0.5, 0.39, "fast", color=MUTED, fontsize=7, ha="center", va="top")
            ax.text(0.5, 0.61, "slow", color=MUTED, fontsize=7, ha="center", va="bottom")
            ax.set_ylabel("Relative energy (eV)")
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=3, handletextpad=0.2,
                       columnspacing=1)
        if len(done) > 1:
            letter(ax, "ab"[i])
    ps.save(fig, "candidates")


def main() -> None:
    ps.use_style()
    posthoc = json.loads(ps.POSTHOC.read_text())
    reliability(posthoc)
    selection()
    screening()
    weights(posthoc)
    candidates()


if __name__ == "__main__":
    main()
