"""Numbers for section 3.5/3.6 and the appendix: selection on the 24 frozen pools, with ranks and wins against the direct models."""
import json, re
from pathlib import Path
from reselect_original24 import aliases, frozen_errors
W = Path(__file__).resolve().parent
values, table = frozen_errors()
tex = (W / "tables/original24/submitted_direct_table.tex").read_text()
order = ["advection_2d_periodic_sin","allen_cahn_1d_stationary_tanh","biharmonic_2d_dirichlet_sin_sin","burgers_1d_viscous_periodic","burgers_inviscid_1d_periodic_implicit","cahn_hilliard_1d_periodic","convection_diffusion_2d_periodic_mode","euler_1d_linear_acoustics","fokker_planck_2d_ou_gaussian","gray_scott_2d_periodic","heat_1d_neumann_cosine","heat_2d_dirichlet_sin_sin","helmholtz_2d_dirichlet_sin_sin","helmholtz_5d_dirichlet_prod_sin","kdv_1d_soliton","laplace_2d_dirichlet_harmonic","maxwell_3d_plane_wave_periodic","navier_stokes_2d_taylor_green","poisson_2d_dirichlet_sin_sin","reaction_diffusion_2d_linear_dirichlet","schrodinger_1d_free_periodic_mode","shallow_water_1d_linearized","vorticity_2d_diffusion_mode","wave_1d_dirichlet_sine"]
def num(cell):
    m = re.search(r"([\d.]+)\{\\times\}10\^\{(-?\d+)\}", cell); return float(m[1]) * 10 ** int(m[2]) if m else None
rows = [l.rstrip("\\ ").split("&") for l in tex.splitlines() if l.count("&") == 5 and "times" in l]
assert len(rows) == 24 and set(order) == set(values)
stat = {k: dict(passed=0, top1=0, lowest=0, top3=0) for k in ("archived", "none", "ab", "abc")}; wtl = {k: {"4.1": [0, 0, 0], "5.5": [0, 0, 0]} for k in stat}
for p, r in zip(order, rows):
    e = values[p]; names = aliases(p); pool = {q: (e.get(q) if e.get(q) is not None else float("inf")) for q in names.values()}
    oracle = table[p]["oracle_best_plan_id"]; line = []
    for k in stat:
        if k == "archived":
            v = float(table[p]["blind_selected_metric_value"]); plan = next((table[p][c] for c in table[p] if "blind" in c and c.endswith("plan_id")), None)
        else:
            plan = names.get(json.loads((W / f"runs/auto_layer_c_v2/selection/original24/{p}__{k}.json").read_text())["selection"]["selected_candidate_id"]); v = pool.get(plan, float("inf"))
        s = stat[k]; s["passed"] += v <= 1e-2; s["top1"] += plan == oracle; s["lowest"] += v <= min(pool.values()); s["top3"] += sum(x < v for x in pool.values()) < 3
        for m, c in (("4.1", 4), ("5.5", 5)):
            d = num(r[c])
            if d is not None: wtl[k][m][0 if float(f"{v:.2e}") < d else 1 if float(f"{v:.2e}") == d else 2] += 1
        line.append(f"{plan}:{v:.2e}")
    print(f"{r[0].strip():24s} tex {r[2].strip():34s} oracle {oracle}:{pool[oracle]:.2e} |", " ".join(line))
print(stat); print(wtl)
