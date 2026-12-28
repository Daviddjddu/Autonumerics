"""Figure of section 3.2: a, correct solver written versus submitted; b, trials with a correct submission per problem.

All values are computed from the archived results; no API calls. """
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
import numpy as np

import auto_c_analysis_core as c
import no_diagnostics_analysis as n

WORK = Path(__file__).resolve().parent
INK, INK2, GRID = "#1a1a1a", "#55595e", "#e4e6e8"
LIGHT, DARK = "#84b9f3", "#1757ac"  # one hue: generated / submitted
RAMP = ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"]
FONTS = Path("/usr/local/texlive/2024/texmf-dist/fonts/opentype/public/lm")  # Latin Modern, the font of the paper
PROBLEMS = [("wave_1d_dirichlet_sine", "Wave 1D"), ("helmholtz_2d_dirichlet_sin_sin", "Helmholtz 2D"),
            ("heat_1d_neumann_cosine", "Heat 1D"), ("poisson_2d_dirichlet_sin_sin", "Poisson 2D"),
            ("convection_diffusion_2d_periodic_mode", "Conv.–diff. 2D"), ("advection_2d_periodic_sin", "Advection 2D"),
            ("porous_medium_1d_barenblatt_m2", "Porous medium 1D"), ("stefan_1d_one_phase_similarity", "Stefan 1D"),
            ("convection_diffusion_1d_boundary_layer_eps1e3", "Boundary layer 1D"), ("burgers_1d_riemann_step_shock", "Burgers shock 1D"),
            ("poisson_2d_unit_disk_smooth_manufactured", "Poisson on disk"), ("advection_2d_vortex_reversal", "Vortex reversal 2D")]


def main():
    written = defaultdict(int)
    for system, _, _, errors, _ in json.load(open(WORK / "tables/generation_quality.json")):
        written[system] += any(e[1] for e in errors)
    systems = [("One-shot", n.load(n.NEW / "selector_no_diagnostics", "one_shot_no_diagnostics"), written["one_shot"]),
               ("Single\nagent", n.load(n.NEW / "matched_no_diagnostics", "single_agent_matched_no_diagnostics"), written["single"]),
               ("Auto-\nNumerics", c.auto("multi_abc"), written["multi"]),
               ("One-shot +\noracle-free\nselector", c.auto("one_shot_abc"), written["one_shot"])]
    rng = np.random.default_rng(1)
    for face in ("lmroman10-regular.otf", "lmroman10-bold.otf"):
        if (FONTS / face).is_file():
            font_manager.fontManager.addfont(FONTS / face)
    plt.rcParams.update({"font.family": "Latin Modern Roman", "font.size": 10, "axes.linewidth": .6, "xtick.major.width": .6,
                         "ytick.major.width": .6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.edgecolor": INK, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(7.09, 3.75), dpi=300)
    a = fig.add_axes([.075, .165, .445, .725])
    b = fig.add_axes([.705, .165, .29, .725])

    table, width = [], .34
    for x, (name, result, some) in enumerate(systems):
        ok = np.array([[n.ok(result[p, t], None) for t in range(1, 11)] for p, _ in PROBLEMS], float)
        table.append(ok.sum(1).astype(int))
        value, upper = 100 * ok.mean(), 100 * some / 120
        low, high = np.percentile(100 * np.mean([rng.choice(row, (10000, 10)).mean(1) for row in ok], 0), [2.5, 97.5])
        print(f"{name!r:28s} submitted {value:.1f} [{low:.1f}, {high:.1f}]  written {upper:.1f}", table[-1])
        a.bar(x - width / 2 - .01, upper, width, color=LIGHT, zorder=2, label="Generated" if x == 0 else None)
        a.bar(x + width / 2 + .01, value, width, color=DARK, zorder=2, label="Submitted" if x == 0 else None)
        a.errorbar(x + width / 2 + .01, value, [[value - low], [high - value]], color=INK, lw=.9, capsize=2.5, capthick=.9, zorder=3)
        a.text(x - width / 2 - .01, upper + 1.2, f"{upper:.1f}", ha="center", va="bottom", fontsize=9)
        a.text(x + width / 2 + .01, high + 1.2, f"{value:.1f}", ha="center", va="bottom", fontsize=9)
    a.set_xlim(-.5, 3.5)
    a.set_ylim(0, 90)
    a.set_yticks(range(0, 81, 20))
    a.set_xticks(range(4), [s[0] for s in systems])
    a.tick_params(axis="x", length=0, pad=5)
    a.tick_params(axis="y", length=2.5)
    a.set_ylabel("Trials with a correct solver (%)")
    a.grid(axis="y", color=GRID, lw=.6, zorder=0)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    a.legend(loc="lower left", bbox_to_anchor=(-.01, .985), ncol=2, frameon=False, handlelength=1, handleheight=.9,
             handletextpad=.5, columnspacing=1.6, borderaxespad=0, fontsize=10)

    counts = np.array(table).T
    b.pcolormesh(np.arange(5), np.arange(13), counts, cmap=LinearSegmentedColormap.from_list("ramp", RAMP), vmin=0, vmax=10,
                 edgecolors="white", linewidth=1.2)
    for (row, column), count in np.ndenumerate(counts):
        b.text(column + .5, row + .52, str(count), ha="center", va="center", fontsize=9.5, color="white" if count >= 8 else INK)
    b.set_ylim(12, 0)
    b.set_xticks(np.arange(4) + .5, ["One-shot", "Single\nagent", "Auto-\nNumerics", "One-shot +\noracle-free\nselector"], fontsize=7.4)
    b.set_yticks(np.arange(12) + .5, [label for _, label in PROBLEMS], fontsize=10)
    b.tick_params(length=0, pad=4)
    for side in b.spines.values():
        side.set_visible(False)
    for axis in (a, b):
        axis.get_xticklabels()[2].set_fontweight("bold")  # AutoNumerics
    fig.text(.006, .955, "(a)", fontsize=11, fontweight="bold", va="center")
    fig.text(.545, .955, "(b)", fontsize=11, fontweight="bold", va="center")
    for out in (WORK / "figures/equal_budget_comparison.png", WORK / "figures/equal_budget_comparison.pdf"):
        fig.savefig(out)


if __name__ == "__main__":
    main()
