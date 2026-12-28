"""Draw the force-softening and migration-barrier figures of the manuscript."""

from __future__ import annotations

import hashlib
import json
import math

import ase.io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import paper_style as ps
from matplotlib.colors import LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
from scipy.interpolate import PchipInterpolator
from scipy.stats import gaussian_kde

MM = 1 / 25.4
PRIMARY, TM = "primary", "tm_hubbard_u_secondary"
SOFTEST, STIFFEST = "M3GNet-MatPES-PBE-v2025.1-PES", "SevenNet-omat"
FORCE_X, FORCE_Y = (0, 0.6), (-0.15, 0.6)
N_PROFILES = 4
SOFT = ("CHGNet", "M3GNet-MP", "M3GNet-MatPES")
FORMULA_ORDER = ["Li", "Ca", "Ga", "Bi", "Si", "Ge", "N", "O", "S"]
LEVELS = {
    "Global": "B1_srt_global",
    "Family": "B2_srt_family",
    "Material": "B3_srt_material",
    "Own\npath": "B6_oracle_own_path",
}


def tint(color: str, amount: float) -> tuple[float, ...]:
    return tuple(1 - (1 - np.array(to_rgb(color))) * amount)


def load_json(*parts: str):
    return json.loads(ps.RUN.joinpath(*parts).read_text())


def load_hops() -> pd.DataFrame:
    return pd.DataFrame(load_json("transfer", "transfer_hop_records.json"))


def load_scales() -> pd.DataFrame:
    table = pd.read_csv(ps.STUDY1 / "derived/study1_softening_estimates.csv", low_memory=False)
    keep = (
        (table["kind"] == "target_hop")
        & (table["scope"] == "material")
        & (table["estimator_kind"] == "primary")
        & (table["component_set"] == "all")
    )
    table = table[keep].dropna(subset=["s_hat"])
    return table.assign(rho=np.sqrt(table["residual_fraction"]))


def load_frame_forces(model: str, population: str, hops: pd.DataFrame):
    """Per-frame DFT force norm, projected ML force (both per sqrt(3N)) and pooled slope."""
    index = np.load(ps.RUN / "transfer/test_frame_index/frame_offsets.npz")
    stats = np.load(ps.RUN / f"transfer/models/{model}/test_frames/frame_statistics.npz")
    if not np.array_equal(index["frame_index"], stats["frame_index"]):
        raise ValueError(f"frame order differs for {model}")
    sxx, sxy, atoms = (
        np.bincount(stats["element_frame_row"], stats[f"element_{key}"], len(index["frame_index"]))
        for key in ("sxx", "sxy", "n_atoms")
    )
    populations = hops.groupby("material_id")["population"].first()
    keep = pd.Series(index["material_id"]).map(populations).eq(population).to_numpy()
    sxx, sxy, scale = sxx[keep], sxy[keep], np.sqrt(3 * atoms[keep])
    return np.sqrt(sxx) / scale, sxy / np.sqrt(sxx) / scale, sxy.sum() / sxx.sum()


def draw_force_density(axes, colorbar_axis, hops: pd.DataFrame) -> None:
    cases = [
        (SOFTEST, PRIMARY, "no TM/U"),
        (STIFFEST, PRIMARY, "no TM/U"),
        (STIFFEST, TM, "with TM/U"),
    ]
    for ax, (model, population, label) in zip(axes, cases, strict=True):
        name, color = ps.MODELS[model]
        dft, projected, slope = load_frame_forces(model, population, hops)
        inside = (dft <= FORCE_X[1]) & (projected >= FORCE_Y[0]) & (projected <= FORCE_Y[1])
        print(
            f"{name} {label}: slope {slope:.3f}, {len(dft)} frames, {(~inside).sum()} off axes, "
            f"{(projected <= 0).sum()} not positive"
        )
        mesh = ax.hexbin(
            dft[inside],
            projected[inside],
            gridsize=(62, 45),
            extent=(*FORCE_X, *FORCE_Y),
            norm=LogNorm(1, 3000),
            cmap="viridis",
            linewidths=0.1,
            mincnt=1,
            rasterized=True,
        )
        print(f"largest bin {mesh.get_array().max():.0f}")
        line = np.array(FORCE_X)
        ax.plot(line, line, color="black", lw=0.9, ls=(0, (4, 2.5)))
        ax.plot(line, slope * line, color=ps.RAW, lw=1.6)
        ax.text(0, 1.025, name, color=ps.TEXT.get(color, color), fontsize=8, fontweight="bold", transform=ax.transAxes)
        ax.text(
            1,
            1.025,
            f"slope {slope:.2f}",
            color=ps.RAW,
            fontsize=8,
            fontweight="bold",
            transform=ax.transAxes,
            ha="right",
        )
        ax.text(0.7, 1.025, label, fontsize=7, transform=ax.transAxes, ha="right")
        ax.set(
            xlim=FORCE_X, ylim=FORCE_Y, xticks=np.arange(0, 0.7, 0.2), yticks=np.arange(0, 0.7, 0.2)
        )
        ax.xaxis.set_major_formatter("{x:.1g}")
        ax.yaxis.set_major_formatter("{x:.1g}")
        ax.tick_params(labelleft=ax is axes[0])
    axes[0].annotate(
        "",
        (0.545, 0.375),
        (0.545, 0.535),
        arrowprops={
            "arrowstyle": "-|>",
            "color": ps.RAW,
            "lw": 1.2,
            "connectionstyle": "arc3,rad=-0.25",
        },
    )
    axes[0].text(0.535, 0.565, "softening", color=ps.RAW, fontsize=7.5, ha="right", va="center")
    axes[0].set_ylabel(r"ML force along DFT force (eV Å$^{-1}$)")
    axes[1].set_xlabel(r"DFT force, r.m.s. per component (eV Å$^{-1}$)")
    bar = plt.colorbar(mesh, cax=colorbar_axis)
    bar.set_label("Frames per bin")
    bar.outline.set_linewidth(0.6)


def half_density(values: np.ndarray, width: float, upper_bound: float | None = None):
    """Kernel density over the data range, reflected at a hard upper bound when given."""
    kernel = gaussian_kde(values)
    grid = np.linspace(values.min(), values.max(), 400)
    density = kernel(grid)
    if upper_bound is not None:
        density += kernel(2 * upper_bound - grid)
    return grid, width * density / density.max()


def draw_split_violins(ax, scales: pd.DataFrame) -> None:
    ax.axhline(1, color="black", lw=0.9, ls=(0, (4, 2.5)), zorder=0)
    for x, (model, (name, color)) in enumerate(ps.MODELS.items()):
        for population, side, fill in ((PRIMARY, -1, color), (TM, 1, tint(color, 0.35))):
            values = scales.query("model == @model and population == @population")["s_hat"]
            grid, density = half_density(values.to_numpy(), 0.42)
            offset = x + side * 0.015
            ax.fill_betweenx(
                grid, offset, offset + side * density, facecolor=fill, edgecolor=color, lw=0.7
            )
            for quantile, style in ((0.25, ":"), (0.5, "-"), (0.75, ":")):
                level = values.quantile(quantile)
                reach = np.interp(level, grid, density)
                ax.plot(
                    [offset, offset + side * reach],
                    [level, level],
                    ls=style,
                    color="white" if side < 0 else color,
                    lw=1.4 if quantile == 0.5 else 0.9,
                )
            below = 100 * (values < 1).mean()
            print(
                f"{name} {population}: n {len(values)}, median {values.median():.3f}, "
                f"below 1 {below:.1f}%, range {values.min():.2f} to {values.max():.2f}"
            )
            ax.text(
                x + side * 0.04,
                -0.72,
                f"{below:.1f}%",
                ha="right" if side < 0 else "left",
                va="center",
                fontsize=7,
                color=ps.TEXT.get(color, color),
                fontweight="bold" if side < 0 else "normal",
            )
    for text, tip, middle in (("stiffer", 1.75, 1.4), ("softer", 0.25, 0.6)):
        ax.annotate(
            "",
            (-0.66, tip),
            (-0.66, 1.03 if tip > 1 else 0.97),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#4A4E55",
                "lw": 0.9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.text(-0.72, middle, text, rotation=90, ha="right", va="center", fontsize=7.5)
    ax.axhline(-0.54, color="#B9BDC4", lw=0.6)
    ax.text(-0.92, -0.72, r"$\hat{s}$ < 1:", va="center", fontsize=7)
    ax.set(
        xlim=(-0.98, 5.55),
        ylim=(-0.9, 2.12),
        ylabel=r"Force scale $\hat{s}$",
        yticks=np.arange(-0.5, 2.1, 0.5),
    )
    ax.set_xticks(range(len(ps.MODELS)), [name for name, _ in ps.MODELS.values()])
    for tick, (_, color) in zip(ax.get_xticklabels(), ps.MODELS.values(), strict=True):
        tick.set(color=ps.TEXT.get(color, color), fontweight="bold")
    ax.tick_params(axis="x", length=0)
    handles = [
        Patch(facecolor="#5F646D", label="without TM/U (284 hops)"),
        Patch(facecolor="#D3D5D9", edgecolor="#5F646D", label="with TM/U (935 hops)"),
    ]
    ax.legend(handles=handles, loc="upper right", ncols=2, columnspacing=1.4, handlelength=1.3)


def draw_residual_ridges(ax, scales: pd.DataFrame) -> None:
    for row, (model, (name, color)) in enumerate(reversed(ps.MODELS.items())):
        for population, fill, z in ((TM, tint(color, 0.35), 2), (PRIMARY, color, 3)):
            values = scales.query("model == @model and population == @population")["rho"]
            grid, density = half_density(values.to_numpy(), 0.86, upper_bound=1)
            ax.fill_between(
                grid,
                row,
                row + density,
                facecolor=fill,
                edgecolor=color,
                lw=0.7,
                alpha=0.88,
                zorder=z - row,
            )
            ax.plot(grid, row + density, color=color, lw=0.7, zorder=4 - row)
            print(f"{name} {population}: median rho {values.median():.3f}")
        ax.axhline(row, color="#B9BDC4", lw=0.5, zorder=-10)
        ax.text(0.17, row + 0.47, name, color=ps.TEXT.get(color, color), fontsize=7, fontweight="bold")
    ax.set(xlim=(0.15, 1.02), ylim=(-0.1, 6.05), xlabel=r"Non-collinearity $\rho_F$")
    ax.yaxis.set_major_locator(NullLocator())


def plot_softening(hops: pd.DataFrame) -> None:
    scales = load_scales()
    figure = plt.figure(figsize=(ps.DOUBLE, 134 * MM))
    top = figure.add_gridspec(
        1,
        4,
        width_ratios=[1, 1, 1, 0.045],
        left=0.07,
        right=0.935,
        top=0.955,
        bottom=0.55,
        wspace=0.1,
    )
    bottom = figure.add_gridspec(
        1, 2, width_ratios=[2.5, 1], left=0.07, right=0.985, top=0.44, bottom=0.075, wspace=0.07
    )
    axes = [figure.add_subplot(top[i]) for i in range(3)]
    draw_force_density(axes, figure.add_subplot(top[3]), hops)
    violin, ridge = figure.add_subplot(bottom[0]), figure.add_subplot(bottom[1])
    draw_split_violins(violin, scales)
    draw_residual_ridges(ridge, scales)
    ps.panel(axes[0], "a", dx=-0.05, dy=1.015)
    ps.panel(violin, "b")
    ps.panel(ridge, "c")
    ps.save(figure, "softening")


def read_dft_images(hop_id: str, expected_sha256: str) -> list[ase.Atoms]:
    path = ps.NEB_DFT / f"{hop_id}_relaxed.xyz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"checksum mismatch: {path}")
    return ase.io.read(path, ":")


def host_formula(image: ase.Atoms) -> str:
    """Reduced formula of the host, with the single Li vacancy of the hop filled."""
    counts = image.symbols.formula.count()
    counts["Li"] += 1
    divisor = math.gcd(*counts.values())
    ordered = sorted(counts, key=FORMULA_ORDER.index)
    amounts = {symbol: counts[symbol] // divisor for symbol in ordered}
    return "".join(f"{symbol}$_{{{n}}}$" if n > 1 else symbol for symbol, n in amounts.items())


def draw_profiles(axes, hops: pd.DataFrame) -> None:
    images = load_json("transfer", "models", SOFTEST, "single_points.json")["hops"]
    selected = []
    for hop in hops.query("model == @SOFTEST").sort_values("dft_barrier_eV")[::-1].itertuples():
        dft_images = read_dft_images(hop.hop_id, images[hop.hop_id]["relaxed_sha256"])
        dft = np.array([image.get_potential_energy() for image in dft_images])
        if 0 < dft.argmax() < len(dft) - 1:  # an endpoint maximum is not a saddle
            selected.append((hop, dft_images, dft))
        if len(selected) == N_PROFILES:
            break
    for ax, (hop, dft_images, dft) in zip(axes, selected, strict=True):
        record = images[hop.hop_id]
        raw = np.array(record["ml_image_energies_eV"])
        curves = [
            (dft - dft.min(), hop.dft_barrier_eV, ps.DFT, "o"),
            (raw - raw.min(), hop.raw_barrier_eV, ps.RAW, "s"),
            ((raw - raw.min()) / hop.s_material, hop.srt_material_eV, ps.CORRECTED, "D"),
        ]
        x = np.linspace(0, 1, len(dft))
        fine = np.linspace(0, 1, 300)
        for column, (energy, barrier, color, marker) in enumerate(curves):
            if not np.isclose(energy.max(), barrier, atol=1e-6):
                raise ValueError(f"profile and stored barrier differ for {hop.hop_id}")
            ax.plot(fine, PchipInterpolator(x, energy)(fine), color=color, lw=1.4)
            ax.plot(x, energy, marker, color=color, ms=3.6, mec="white", mew=0.5)
            arrow = 1.14 + 0.2 * column
            ax.plot([x[energy.argmax()], arrow], [barrier, barrier], color=color, lw=0.5, ls=":")
            ax.annotate(
                "",
                (arrow, barrier),
                (arrow, 0),
                arrowprops={
                    "arrowstyle": "<->",
                    "color": color,
                    "lw": 1.0,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 6,
                },
            )
            ax.text(
                arrow,
                barrier + 0.06,
                f"{barrier:.2f}",
                color=color,
                fontsize=7,
                ha="center",
                va="bottom",
                zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
            )
        print(
            hop.hop_id,
            hop.chemical_system,
            f"DFT {hop.dft_barrier_eV:.2f}, "
            f"raw {hop.raw_barrier_eV:.2f}, corrected {hop.srt_material_eV:.2f}, "
            f"s {hop.s_material:.3f}",
        )
        ax.text(
            0.05,
            0.955,
            host_formula(dft_images[0]),
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            fontweight="bold",
        )
        ax.text(
            0.05, 0.86, f"$\\hat{{s}}$ = {hop.s_material:.2f}", transform=ax.transAxes, va="top", fontsize=7
        )
        ax.set(xlim=(-0.08, 1.71), ylim=(-0.12, 3.1), yticks=range(4), xticks=[0, 0.5, 1])
        ax.tick_params(labelleft=ax is axes[0], right=False)
    axes[0].set_ylabel("Relative energy (eV)")
    axes[1].set_xlabel("Position of the image along the path (0: first, 1: last)", x=1)


def draw_parity(axes, hops: pd.DataFrame, results: dict) -> None:
    columns = {
        "raw_barrier_eV": ("Raw", "raw"),
        "srt_material_eV": ("Material-level scale", "method"),
    }
    limits = (0, 2.7)
    for ax, (column, (title, key)) in zip(axes, columns.items(), strict=True):
        ax.plot(limits, limits, color="black", lw=0.9, ls=(0, (4, 2.5)), zorder=0)
        ax.text(0.05, 0.955, title, transform=ax.transAxes, va="top", fontsize=8, fontweight="bold")
        ax.text(0.05, 0.878, "MAE (eV)", transform=ax.transAxes, va="top", fontsize=7)
        soft = [item for item in ps.MODELS.items() if item[1][0] in SOFT]
        for row, (model, (name, color)) in enumerate(soft):
            data = hops[hops["model"] == model]
            mae = results[model]["methods"]["B3_srt_material"][key]["mae_eV"]
            ax.scatter(
                data["dft_barrier_eV"],
                data[column],
                s=17,
                marker=ps.MARKERS[name],
                color=color,
                alpha=0.8,
                edgecolor="white",
                linewidth=0.4,
            )
            ax.text(
                0.05 + 0.125 * row,
                0.81,
                f"{mae:.2f}",
                color=ps.TEXT.get(color, color),
                fontsize=7.2,
                fontweight="bold",
                transform=ax.transAxes,
                va="top",
            )
        ax.set(
            xlim=limits,
            ylim=limits,
            xticks=[0, 1, 2],
            yticks=[0, 1, 2],
            aspect="equal",
            xlabel="DFT barrier (eV)",
        )
        ax.tick_params(labelleft=ax is axes[0])
    axes[0].set_ylabel("Predicted barrier (eV)")


def draw_error_by_level(ax, results: dict, linear: dict) -> None:
    ax.axvspan(3.5, 5.6, color="#F1F2F4", zorder=0)
    for model, (name, color) in ps.MODELS.items():
        methods = results[model]["methods"]
        errors = [methods["B3_srt_material"]["raw"]["mae_eV"]]
        errors += [methods[key]["method"]["mae_eV"] for key in LEVELS.values()]
        errors.append(linear[model]["B5"]["mae_eV"])
        print(
            name,
            "MAE raw/global/family/material/own path/linear",
            " ".join(f"{error:.3f}" for error in errors),
        )
        marker = ps.MARKERS[name]
        ax.plot(range(4), errors[:4], marker + "-", color=color, ms=5.4, mec="white", mew=0.6, lw=1.6)
        ax.plot([4, 5], errors[4:], marker, color="white", mec=color, mew=1.2, ms=4.6)
    ax.text(4.5, 0.485, "comparators", ha="center", va="top", fontsize=7.5)
    ax.set(xlim=(-0.4, 5.5), ylim=(0, 0.5), ylabel="Barrier MAE (eV)")
    ax.set_xticks(range(6), ["Raw", *LEVELS, "Linear\nfit"])


def plot_barriers(hops: pd.DataFrame) -> None:
    hops = hops[hops["population"] == PRIMARY]
    results = load_json("transfer", "transfer_results.json")["results"]
    linear = load_json("linear_recalibration_comparator", "linear_recalibration.json")
    figure = plt.figure(figsize=(ps.DOUBLE, 131 * MM))
    top = figure.add_gridspec(
        1, N_PROFILES, left=0.055, right=0.99, top=0.94, bottom=0.605, wspace=0
    )
    pair = figure.add_gridspec(1, 2, left=0.055, right=0.6, top=0.455, bottom=0.075, wspace=0.06)
    profiles = [figure.add_subplot(top[i]) for i in range(N_PROFILES)]
    parity = [figure.add_subplot(pair[i]) for i in range(2)]
    level = figure.add_axes([0.67, 0.075, 0.32, 0.38])
    draw_profiles(profiles, hops)
    draw_parity(parity, hops, results)
    draw_error_by_level(level, results, linear)
    name = ps.MODELS[SOFTEST][0]
    curves = [
        Line2D([], [], color=color, marker=marker, ms=4, mec="white", mew=0.5, label=label)
        for color, marker, label in (
            (ps.DFT, "o", "DFT"),
            (ps.RAW, "s", f"{name}, raw"),
            (ps.CORRECTED, "D", f"{name}, corrected"),
        )
    ]
    figure.legend(handles=curves, loc="lower center", bbox_to_anchor=(0.52, 0.94), ncols=3)
    models = [
        Line2D([], [], ls="", color=color, marker=ps.MARKERS[label], ms=5, label=label)
        for label, color in ps.MODELS.values()
    ]
    figure.legend(
        handles=models,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.482),
        ncols=6,
        handletextpad=0.2,
        columnspacing=2.2,
    )
    ps.panel(profiles[0], "a")
    ps.panel(parity[0], "b")
    ps.panel(level, "c")
    ps.save(figure, "barriers")


def main() -> None:
    ps.use_style()
    hops = load_hops()
    plot_softening(hops)
    plot_barriers(hops)


if __name__ == "__main__":
    main()
