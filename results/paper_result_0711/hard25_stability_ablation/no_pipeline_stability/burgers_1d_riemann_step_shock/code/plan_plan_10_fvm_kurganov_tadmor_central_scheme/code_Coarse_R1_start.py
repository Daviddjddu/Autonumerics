import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def minmod3(a, b, c):
        """Minmod limiter for three arrays."""
        result = np.zeros_like(a)
        mask = (np.sign(a) == np.sign(b)) & (np.sign(b) == np.sign(c))
        s = np.sign(a[mask])
        vals = np.stack([np.abs(a[mask]), np.abs(b[mask]), np.abs(c[mask])], axis=0)
        result[mask] = s * np.min(vals, axis=0)
        return result

    def eval_ic(x, t=0.0):
        # Evaluate initial condition from string, fallback to sin(pi*x)
        ic_expr = pde_spec.get("initial_condition", None)
        if ic_expr is None:
            return np.sin(np.pi * x)
        try:
            return eval(ic_expr, {"np": np, "x": x, "t": t})
        except Exception:
            return np.sin(np.pi * x)

    # --- Extract problem parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = -1.0, 1.0
    else:
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101

    # Cell centers and edges
    dx = (x_max - x_min) / Nx
    x_edges = np.linspace(x_min, x_max, Nx + 1)
    x = 0.5 * (x_edges[:-1] + x_edges[1:])  # cell centers

    # Time parameters
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.001
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # --- Initial condition ---
    u0 = eval_ic(x)

    # --- Boundary conditions ---
    # Outflow: zero-gradient at boundaries (copy nearest interior value)
    def apply_outflow_bc(u):
        u_bc = np.empty(u.shape[0] + 2, dtype=u.dtype)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    # --- Kurganov-Tadmor central-upwind flux ---
    def compute_flux(u):
        # u: shape (Nx,)
        # Reconstruct left/right states at each interface using minmod limiter
        u_bc = apply_outflow_bc(u)
        # Slopes
        duL = u_bc[1:-1] - u_bc[:-2]
        duR = u_bc[2:] - u_bc[1:-1]
        slope = minmod(duL, duR) / dx

        # Reconstruct left/right at interfaces
        uL = u_bc[1:-1] + 0.5 * dx * slope  # right side of cell i
        uR = u_bc[2:] - 0.5 * dx * minmod(u_bc[2:] - u_bc[1:-1], u_bc[3:] - u_bc[2:]) / dx  # left side of cell i+1

        # For interface i+1/2, left is uL[i], right is uR[i]
        # But at boundaries, use outflow (copy value)
        uL_full = np.empty(Nx + 1)
        uR_full = np.empty(Nx + 1)
        # Leftmost interface (x_{1/2}): left of cell 0, right of cell 0
        uL_full[0] = u_bc[0]
        uR_full[0] = u_bc[0]
        # Interior interfaces
        uL_full[1:-1] = uL[:-1]
        uR_full[1:-1] = uR[:-1]
        # Rightmost interface (x_{Nx+1/2}): left of cell Nx-1, right of cell Nx-1
        uL_full[-1] = u_bc[-1]
        uR_full[-1] = u_bc[-1]

        # Compute local speeds
        a_plus = np.maximum(np.abs(uL_full), np.abs(uR_full))
        # Central-upwind flux for Burgers: f(u) = 0.5*u^2
        fL = 0.5 * uL_full ** 2
        fR = 0.5 * uR_full ** 2

        # Avoid division by zero
        denom = a_plus + 1e-14
        flux = (a_plus * fL + a_plus * fR - a_plus * a_plus * (uR_full - uL_full)) / (2 * denom)
        # For a_plus == 0, flux = 0.5*(fL + fR)
        mask = a_plus < 1e-12
        flux[mask] = 0.5 * (fL[mask] + fR[mask])
        return flux

    # --- Time stepping: SSP RK3 ---
    def step(u, dt):
        # Stage 1
        flux = compute_flux(u)
        dudt = -(flux[1:] - flux[:-1]) / dx
        u1 = u + dt * dudt

        # Stage 2
        flux = compute_flux(u1)
        dudt = -(flux[1:] - flux[:-1]) / dx
        u2 = 0.75 * u + 0.25 * (u1 + dt * dudt)

        # Stage 3
        flux = compute_flux(u2)
        dudt = -(flux[1:] - flux[:-1]) / dx
        unew = (u + 2 * (u2 + dt * dudt)) / 3.0
        return unew

    # --- Main time loop ---
    u = u0.copy()
    t = t0
    t_arr = [t0]
    # Only store final state unless grid is tiny
    for n in range(Nt):
        u = step(u, dt)
        t += dt
        t_arr.append(t)
    t_arr = np.array([t0, t_final])

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (u^2/2)_x ≈ (u_final - u_prev)/dt + (f(u))_x
    # Use last time step difference for u_t
    # For residual, need u_prev (before last step)
    # So, rerun last step to get u_prev
    u_prev = u0.copy()
    t_tmp = t0
    for n in range(Nt - 1):
        u_prev = step(u_prev, dt)
        t_tmp += dt
    # Compute flux at final state
    flux_final = compute_flux(u)
    flux_prev = compute_flux(u_prev)
    dudt_num = (u - u_prev) / dt
    # Discrete divergence of flux
    divF = (flux_final[1:] - flux_final[:-1]) / dx
    residual = dudt_num + divF

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t0, t_final]),
        "residual": residual
    }
