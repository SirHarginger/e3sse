"""Draw paper/reference.pdf (matched and mismatched hosts) and paper/transfer.pdf (constants)."""

from __future__ import annotations

import json

import confirm_barrier_findings as cb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import paper_style as ps
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

MM = 1 / 25.4
COLOUR = dict(ps.MODELS.values())
MATCHED, MISMATCHED, INK, MUTED = "#1B7F5C", "#D1495B", "#22262B", "#5F6670"
BARRIER = (np.sqrt, np.square)


def load(name: str) -> dict:
    return json.loads((cb.OUT / f"followup_{name}.json").read_text())


def tint(colour: str, amount: float) -> tuple[float, ...]:
    return tuple(1 - amount * (1 - c) for c in to_rgb(colour))


def axes_mm(fig, left, bottom, width, height, **kwargs):
    w, h = fig.get_size_inches() / MM
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kwargs)


def letter(ax, name: str, left_mm: float = 10, up_mm: float = 2) -> None:
    box = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    ax.text(-left_mm * MM / box.width, 1 + up_mm * MM / box.height, f"({name})",
            transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def root_scale(ax, top: float, ticks: list[float], both: bool = True) -> None:
    root = (lambda v: np.sqrt(np.clip(v, 0, None)), np.square)
    for axis in ("x", "y") if both else ("y",):
        getattr(ax, f"set_{axis}scale")("function", functions=root)
        getattr(ax, f"set_{axis}lim")(0, top)
        getattr(ax, f"set_{axis}ticks")(ticks, [f"{t:g}" for t in ticks])


def draw_hosts(fig, development: pd.DataFrame, test: pd.DataFrame) -> None:
    panels = ((13, "matched", MATCHED, "Matched hosts"),
              (75, "mismatched", MISMATCHED, "Mismatched hosts"))
    for left, host, colour, title in panels:
        ax = axes_mm(fig, left, 76, 54, 54)
        for data, face, edge, size in ((development, tint(colour, 0.45), "none", 9),
                                       (test, colour, "white", 17)):
            rows = data[data.host == host]
            ax.scatter(rows.dft, rows["SevenNet-OMat"], s=size, color=face, edgecolor=edge, lw=0.4,
                       alpha=0.75 if edge == "none" else 1, zorder=2 if edge == "none" else 3)
        root_scale(ax, 8, [0, 0.1, 0.5, 1, 2, 4, 8])
        ax.plot([0, 8], [0, 8], color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
        error = (test[test.host == host]["SevenNet-OMat"] - test[test.host == host].dft).abs()
        ax.set_title(f"{title}: median test error {error.median():.3f} eV", fontsize=7,
                     color=colour, fontweight="bold", pad=4)
        ax.set_xlabel("DFT barrier (eV)")
        if host == "matched":
            ax.set_ylabel("SevenNet-OMat barrier (eV)")
            letter(ax, "a", up_mm=1)
            ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc=tint(MUTED, 0.5), mec="none",
                                      label="Train and validation"),
                               Line2D([], [], ls="", marker="o", ms=4.6, mfc=MUTED, mec="white",
                                      label="Test")], loc="lower right", handletextpad=0.1,
                      borderaxespad=0.3)


def draw_ratio(fig, develop: dict, test: dict) -> None:
    ax = axes_mm(fig, 155, 76, 32, 54)
    ratios = {"SevenNet-OMat": test["primary"]["H1_class_ratio"], **test["secondary"]["class_ratio"]}
    names = list(cb.MODELS)[::-1]
    for y, name in enumerate(names):
        for offset, result, filled in ((0.16, develop["class_ratio"][name], False),
                                       (-0.16, ratios[name], True)):
            colour = COLOUR[name]
            ax.plot(result["ci95"], [y + offset] * 2, color=tint(colour, 0.55), lw=2.2,
                    solid_capstyle="round", zorder=2)
            ax.plot(result["estimate"], y + offset, "o", ms=5, mfc=colour if filled else "white",
                    mec=colour, mew=1.2, zorder=3)
    ax.axvline(1, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log")
    ax.set(xlim=(0.4, 11), ylim=(-0.6, 5.6), xlabel="Median error,\nmismatched / matched")
    ax.set_yticks(range(6), names)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=MUTED, mew=1.2,
                              label="Train/val."),
                       Line2D([], [], ls="", marker="o", ms=4.5, color=MUTED, label="Test")],
              loc="lower center", bbox_to_anchor=(0.4, 0.99), ncols=2, handletextpad=0,
              columnspacing=0.6)
    letter(ax, "b", left_mm=22)


def strip(ax, values, x: float, colour: str, rng) -> None:
    values = np.asarray(values)
    ax.scatter(x + rng.uniform(-0.16, 0.16, len(values)), values, s=10, color=tint(colour, 0.6),
               edgecolor="white", lw=0.25, zorder=2)
    ax.plot([x - 0.24, x + 0.24], [np.median(values)] * 2, color=INK, lw=1.8, zorder=3,
            solid_capstyle="butt")
    ax.text(x, 3.2e-4, f"{np.median(values):.3f}", fontsize=7, ha="center", va="center", color=INK,
            fontweight="bold")


def draw_charge(fig, explore: dict) -> None:
    ax, rng = axes_mm(fig, 13, 13, 76, 46), np.random.default_rng(1)
    labels = []
    for i, metal in enumerate(("V", "Cr", "Mo")):
        for j, (host, colour) in enumerate((("matched", MATCHED), ("mismatched", MISMATCHED))):
            values = explore["charge_state"][metal][host]
            strip(ax, values, 1.0 * j + 2.4 * i, colour, rng)
            labels.append((1.0 * j + 2.4 * i, f"$d^0$\n({len(values)})" if j == 0
                           else f"reduced\n({len(values)})"))
        ax.text(0.5 + 2.4 * i, 14, metal, ha="center", va="top", fontsize=9, fontweight="bold")
    ax.set_yscale("log")
    ax.set(ylim=(1.8e-4, 20), xlim=(-0.6, 6.5), ylabel="SevenNet-OMat error (eV)")
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    ax.set_xticks([x for x, _ in labels], [t for _, t in labels])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_minor_formatter(NullFormatter())
    letter(ax, "c")


def draw_relaxation(fig, explore: dict) -> None:
    ax = axes_mm(fig, 111, 13, 76, 46)
    names = list(cb.MODELS)
    for i, name in enumerate(names):
        for offset, host, colour in ((-0.17, "matched", MATCHED), (0.17, "mismatched", MISMATCHED)):
            part = explore["relaxation"][name][host]
            start, end = part["mae_fixed_eV"], part["mae_relaxed_eV"]
            ax.plot([i + offset] * 2, [start, end], color=tint(colour, 0.45), lw=2.2, zorder=1)
            ax.plot(i + offset, start, "o", ms=5.6, mfc="white", mec=colour, mew=1.3, zorder=2)
            ax.plot(i + offset, end, "o", ms=4.6, color=colour, zorder=3)
    ax.set(xlim=(-0.6, 5.6), ylim=(0, 0.92), ylabel="Mean barrier error (eV)")
    ax.set_xticks(range(6), [n.replace("-", "-\n", 1) for n in names])
    ax.tick_params(axis="x", length=0)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=MUTED, mew=1.3,
                              label="Fixed DFT geometry"),
                       Line2D([], [], ls="", color=MUTED, marker="o", ms=4.6, label="Relaxed path"),
                       Line2D([], [], color=MATCHED, lw=2.5, label="Matched"),
                       Line2D([], [], color=MISMATCHED, lw=2.5, label="Mismatched")],
              loc="lower center", bbox_to_anchor=(0.5, 0.99), ncols=4, columnspacing=0.8, handlelength=1.1, handletextpad=0.4)
    letter(ax, "d")


def reference(development: pd.DataFrame, test: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(ps.DOUBLE, 137 * MM))
    draw_hosts(fig, development, test)
    draw_ratio(fig, load("develop"), load("nebdft2k"))
    draw_charge(fig, load("explore"))
    draw_relaxation(fig, load("explore"))
    ps.save(fig, "reference")


def draw_three_errors(fig, test: pd.DataFrame, constants: dict) -> None:
    ax = axes_mm(fig, 27, 73, 52, 50)
    matched = test[test.host == "matched"]
    styles = (("raw", ps.RAW, "o", "Raw"), ("scale", "#9AA3AD", "D", "Force scale"),
              ("constant", ps.CORRECTED, "s", "Constant"))
    for y, name in enumerate(list(cb.MODELS)[::-1]):
        values = {"raw": matched[name], "scale": matched[f"{name} / s"],
                  "constant": matched[name] * constants[name]}
        errors = {k: (v - matched.dft).abs().mean() for k, v in values.items()}
        ax.plot([min(errors.values()), max(errors.values())], [y, y], color="#DADDE1", lw=2, zorder=1)
        ax.plot(errors["raw"], y, "o", ms=8.5, mfc="white", mec=ps.RAW, mew=1.5, zorder=2)
        for key, colour, marker, _ in styles[1:]:
            ax.plot(errors[key], y, marker, ms=4.8, color=colour, mec="white", mew=0.4, zorder=3)
    ax.set(xlim=(0, 0.56), ylim=(-0.6, 5.6), xlabel="MAE on 67 matched test hops (eV)")
    ax.set_yticks(range(6), list(cb.MODELS)[::-1])
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], ls="", marker=m, ms=7 if t == "Raw" else 5, mec=c, mew=1.4,
                              mfc="white" if t == "Raw" else c, label=t) for _, c, m, t in styles], loc="lower center", bbox_to_anchor=(0.42, 0.99),
              ncols=3, handletextpad=0.1, columnspacing=0.9)
    letter(ax, "a", left_mm=24)


def draw_external(fig, paths: pd.DataFrame, constants: dict, result: dict) -> None:
    rows = paths[(paths.ion == "Li") & (paths.host == "matched") & paths.new_system]
    described = result["fp_static_on_dft_neb"]["Li, new systems"]["described"]["matched"]
    for i, name in enumerate(cb.SOFT):
        ax = axes_mm(fig, 12 + 62 * i, 12, 50, 44)
        for dft, raw in zip(rows.dft, rows[name], strict=True):
            ax.plot([dft, dft], [raw, raw * constants[name]], color="#D5D9DE", lw=0.8, zorder=1)
        ax.scatter(rows.dft, rows[name], s=13, facecolor="white", edgecolor=ps.RAW, lw=0.9, zorder=2)
        ax.scatter(rows.dft, rows[name] * constants[name], s=15, color=ps.CORRECTED,
                   edgecolor="white", lw=0.4, zorder=3)
        root_scale(ax, 1.5, [0, 0.05, 0.2, 0.5, 1])
        ax.plot([0, 1.5], [0, 1.5], color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.set_title(name, fontsize=8, fontweight="bold", color=INK, pad=4)
        ax.text(0.97, 0.18, f"raw {described[name]['mae_eV']:.3f} eV", color=ps.RAW,
                transform=ax.transAxes, ha="right", fontsize=7.5)
        ax.text(0.97, 0.08, f"$\\times$ {constants[name]:.2f}: "
                f"{described[f'{name} x c']['mae_eV']:.3f} eV", color=ps.CORRECTED,
                transform=ax.transAxes, ha="right", fontsize=7.5)
        ax.set_xlabel("External DFT barrier (eV)")
        if i == 0:
            ax.set_ylabel("Predicted barrier (eV)")
            letter(ax, "c", left_mm=11)


def draw_gains(fig, test: dict, result: dict) -> None:
    ax = axes_mm(fig, 118, 73, 69, 50)
    static, relaxed = result["fp_static_on_dft_neb"], result["full_fp_neb"]
    groups = (("Matched test hops", test["secondary"]["constant_beats_raw"]),
              ("External Li, primary", static["Li, new systems"]["constant_beats_raw"]),
              ("External Li, relaxed", relaxed["Li, new systems"]["constant_beats_raw"]),
              ("External Na", static["Na"]["constant_beats_raw"]))
    for i, (_, gains) in enumerate(groups):
        y0 = len(groups) - 1 - i
        if i == 1:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="#EEF4FA", lw=0, zorder=0)
        for offset, name in zip((0.25, 0, -0.25), cb.SOFT, strict=True):
            gain = gains[name]
            ax.plot(gain["ci95"], [y0 + offset] * 2, color=tint(COLOUR[name], 0.55), lw=2.4,
                    solid_capstyle="round", zorder=2)
            ax.plot(gain["estimate"], y0 + offset, "o", ms=5, color=COLOUR[name], mec="white",
                    mew=0.5, zorder=3)
    ax.axvline(0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set(xlim=(-0.04, 0.235), ylim=(-0.5, 3.5), xlabel="Error removed by the constant (eV)")
    ax.set_yticks(range(4), [label for label, _ in groups][::-1])
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, color=COLOUR[n], label=n)
                       for n in cb.SOFT], loc="lower center", bbox_to_anchor=(0.42, 0.99), ncols=3,
              handletextpad=0, columnspacing=0.8)
    letter(ax, "b", left_mm=31)


def transfer(test: pd.DataFrame) -> None:
    results, external = load("nebdft2k"), load("external")
    fig = plt.figure(figsize=(ps.DOUBLE, 131 * MM))
    draw_three_errors(fig, test, results["constants"])
    draw_gains(fig, results, external)
    draw_external(fig, pd.read_csv(cb.OUT / "followup_external_paths.csv"), results["constants"],
                  external)
    ps.save(fig, "transfer")


def main() -> None:
    ps.use_style()
    test = cb.load_nebdft2k(("test",))
    records = pd.DataFrame(json.loads((cb.RUN / "transfer/transfer_hop_records.json").read_text()))
    for name, key in cb.MODELS.items():
        scaled = records[records.model == key].set_index("hop_id").srt_material_eV
        test[f"{name} / s"] = test.edge_id.map(scaled).astype(float)
    reference(cb.load_nebdft2k(("train", "val")), test)
    transfer(test)


if __name__ == "__main__":
    main()
