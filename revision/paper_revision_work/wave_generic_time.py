"""Check the observed order of the archived 1D wave solver at a generic final time (no API calls).

The grid study uses T = 5, where sin(pi*T) = 0, so the leading phase error cancels and the error scales like h^4.
Here we replay the same archived solver, unchanged, at final times where sin(pi*T) != 0, with the same CFL number 0.8.
"""
import json
import numpy as np
import grid_study as gs

PROBLEM, PLAN, SIZES = "wave_1d_dirichlet_sine", "plan_plan_fd_2ndorder_leapfrog", (17, 33, 65, 129)


def main():
    folder = gs.ARCHIVE / PROBLEM / "code" / PLAN
    run, = sorted(folder.glob("saved_solver_Dense_*_run.py"))
    prefix = run.name.removesuffix("_run.py")
    spec = gs.read_json(folder / f"{prefix}_pde_spec.json")
    plan = gs.read_json(folder / f"{prefix}_plan.json")
    out = {}
    for T in (5.0, 4.5, 4.3):
        errs = []
        for n in SIZES:
            h = 1 / (n - 1)
            steps = int(np.ceil(T / (0.8 * h)))
            steps += -steps % 4
            dt = T / steps
            s = {**spec, "t_span": [0.0, T], "final_time": T}
            p = {**plan, "spatial_discretization": {**plan["spatial_discretization"], "Nx": n},
                 "time_stepping": {**plan["time_stepping"], "dt": dt * (1 + 8*np.finfo(float).eps), "t_final": T}}
            status, o = gs._replay(run, s, p, timeout_s=90, capture_fields=("u0", "v0", "dt", "Nt"))
            assert status["status"] == "success", status
            x = o["coord__x"]
            assert np.isclose(o["t"][-1], T)
            exact = np.cos(np.pi*T) * np.sin(np.pi*x)
            errs.append(gs.relative_l2(o["u"], exact, (x,)))
        orders = [float(np.log2(a/b)) for a, b in zip(errs, errs[1:])]
        out[str(T)] = {"sin_pi_T": float(np.sin(np.pi*T)), "errors": errs, "observed_orders": orders}
        print(T, ["%.3e" % e for e in errs], ["%.2f" % q for q in orders])
    (gs.WORK / "tables/wave_generic_time.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
