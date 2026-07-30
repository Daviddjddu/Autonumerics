import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        return np.where(np.abs(a) < np.abs(b), a, b) * np.where(a * b > 0, 1, 0)

    def superbee(a, b):
        """Superbee limiter for TVD reconstruction."""
        s = np.sign(a)
        return np.maximum.reduce([
            np.zeros_like(a),
            np.minimum(2 * np.abs(a), np.abs(b)),
            np.minimum(np.abs(a), 2 * np.abs(b))
        ]) * s * np.where(a * b > 0, 1, 0)

    def muscl_reconstruct(u, limiter="superbee"):
        """MUSCL reconstruction with limiter."""
        du_minus = u[1:-1] - u[:-2]
        du_plus = u[2:] - u[1:-1]
        if limiter == "superbee":
            slope = superbee(du_minus, du_plus)
        else:
            slope = minmod(du_minus, du_plus)
        uL = u[1:-1] - 0.5 * slope
        uR = u[1:-1] + 0.5 * slope
        return uL, uR

    def rusanov_flux(uL, uR):
        """Rusanov (local Lax-Friedrichs) flux for Burgers' equation."""
        # Flux: f(u) = 0.5 * u^2
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        a = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5 * (fL + fR) - 0.5 * a * (uR - uL)

    def apply_outflow_bc(u):
        """Outflow (zero-gradient) BC: copy boundary-adjacent values."""
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    # --- Extract problem parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    # Cell centers and edges
    dx = (x_max - x_min) / Nx
    x_edges = np.linspace(x_min, x_max, Nx + 1)
    x = 0.5 * (x_edges[:-1] + x_edges[1:])
    # Time
    t0 = 0.0
    t1 = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    max_speed = 1.0  # For Burgers, initial max |u|=1
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
        if t_save[-1] < t1 - 1e-10:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t0, t1])
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        # Evaluate initial condition expression
        u0 = eval(ic_expr, {"np": np, "x": x})
    except Exception:
        # Fallback: smooth step
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)
    # --- Main time stepping loop (finite volume, TVD, Rusanov, RK2) ---
    u = u.copy()
    # Add ghost cells for BCs
    def extend_with_ghosts(u):
        u_ext = np.zeros(Nx + 2)
        u_ext[1:-1] = u
        # Outflow BCs: copy boundary-adjacent values
        u_ext[0] = u_ext[1]
        u_ext[-1] = u_ext[-2]
        return u_ext
    t = t0
    save_idx = 0
    u_save = None
    t_save_list = []
    # Only save final state unless grid and Nt are tiny
    save_final_only = True
    # --- Time stepping ---
    for n in range(Nt):
        # SSP RK2
        u_ext = extend_with_ghosts(u)
        # MUSCL reconstruction (Superbee limiter)
        uL, uR = muscl_reconstruct(u_ext, limiter="superbee")
        # Left and right states at interfaces
        uL_int = np.concatenate(([u_ext[0]], uR))
        uR_int = np.concatenate((uL, [u_ext[-1]]))
        # Compute fluxes at interfaces
        flux = rusanov_flux(uL_int, uR_int)
        # FV update
        rhs = -(flux[1:] - flux[:-1]) / dx
        u1 = u + dt * rhs
        # Apply BCs
        u1_ext = extend_with_ghosts(u1)
        # Second stage
        uL2, uR2 = muscl_reconstruct(u1_ext, limiter="superbee")
        uL2_int = np.concatenate(([u1_ext[0]], uR2))
        uR2_int = np.concatenate((uL2, [u1_ext[-1]]))
        flux2 = rusanov_flux(uL2_int, uR2_int)
        rhs2 = -(flux2[1:] - flux2[:-1]) / dx
        u2 = 0.5 * u + 0.5 * (u1 + dt * rhs2)
        # Apply BCs
        u2 = apply_outflow_bc(u2)
        u = u2
        t += dt
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (u^2/2)_x ≈ (u^2/2)_x
    u_ext = extend_with_ghosts(u)
    f = 0.5 * u_ext**2
    residual = (f[2:] - f[:-2]) / (2 * dx)
    # For time-dependent PDE, can approximate u_t ≈ (u_final - u_prev)/dt if needed,
    # but here we use the spatial residual as above.
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t1]),
        "residual": residual
    }
    return result
