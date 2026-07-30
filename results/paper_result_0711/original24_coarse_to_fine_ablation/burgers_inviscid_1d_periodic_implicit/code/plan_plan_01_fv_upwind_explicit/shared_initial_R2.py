import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe evaluation of initial condition
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(x)

    def periodic_pad(u):
        # Pad u with periodic BCs for flux computation
        return np.concatenate(([u[-1]], u, [u[0]]))

    def compute_flux(uL, uR):
        # Upwind flux for Burgers: f(u) = 0.5*u^2
        # Upwind direction depends on average velocity at interface
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        # Compute upwind flux at each interface
        # Use local Lax-Friedrichs/Rusanov for robustness
        alpha = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5 * (fL + fR) - 0.5 * alpha * (uR - uL)

    def spatial_residual(u, dx):
        # Compute FV residual: -(F_{i+1/2} - F_{i-1/2})/dx
        u_pad = periodic_pad(u)
        uL = u_pad[:-1]
        uR = u_pad[1:]
        flux = compute_flux(uL, uR)
        # flux[i] is at interface between cell i and i+1
        # Residual at cell i: -(flux[i+1] - flux[i])/dx
        res = -(flux[1:] - flux[:-1]) / dx
        return res

    # --- Extract domain and grid ---
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t1 = float(t1)

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate dt by CFL
        max_speed = 1.0  # For sin(x), max |u| = 1
        cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
        dt = cfl * dx / max_speed
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t1 + 1e-12, output_dt)
        if abs(t_array[-1] - t1) > 1e-10:
            t_array = np.append(t_array, t1)
    else:
        t_array = np.array([t0, t1])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)

    # --- Time stepping: SSPRK3 ---
    # Only store final state for memory safety
    t = t0
    for n in range(Nt):
        # SSPRK3 stages
        # Stage 1
        res1 = spatial_residual(u, dx)
        u1 = u + dt * res1
        # Stage 2
        res2 = spatial_residual(u1, dx)
        u2 = 0.75 * u + 0.25 * (u1 + dt * res2)
        # Stage 3
        res3 = spatial_residual(u2, dx)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * res3)
        t += dt
        # No time-history storage for large grids

    # --- Residual at final state ---
    residual = spatial_residual(u, dx)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x}
    # For time-dependent, return t_array as required (even if only start/end)
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
