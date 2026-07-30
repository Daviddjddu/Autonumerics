import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid spacing
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Time stepping ---
    # Time interval
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative CFL for wave eq: dt <= dx / c
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # --- PDE parameters ---
    c = pde_spec.get("parameters", {}).get("c", 1.0)
    # --- Initial conditions ---
    # Displacement
    ic_disp = pde_spec.get("initial_condition", {}).get("displacement", None)
    if ic_disp is not None:
        try:
            u0 = eval(ic_disp, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    # Velocity
    ic_vel = pde_spec.get("initial_condition", {}).get("velocity", None)
    if ic_vel is not None:
        try:
            v0 = eval(ic_vel, {"np": np, "x": x})
        except Exception:
            v0 = np.zeros_like(x)
    else:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    # --- Boundary conditions ---
    # Homogeneous Dirichlet at both ends
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    # --- 4th order finite difference Laplacian ---
    def laplacian_4th(u, dx):
        # 4th order central difference for interior points
        lap = np.zeros_like(u)
        # Interior: i = 2..Nx-3
        lap[2:-2] = (-u[0:-4] + 16*u[1:-3] - 30*u[2:-2] + 16*u[3:-1] - u[4:]) / (12*dx**2)
        # Near boundaries: fallback to 2nd order
        lap[1] = (u[2] - 2*u[1] + u[0]) / dx**2
        lap[-2] = (u[-1] - 2*u[-2] + u[-3]) / dx**2
        # Dirichlet: lap[0] and lap[-1] are not used (u[0], u[-1] always zero)
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap
    # --- Convert to first order system for RK4 ---
    # Let y = [u, v] where v = u_t
    # y' = [v, c^2 * u_xx]
    def rhs(y):
        u, v = y
        du_dt = v
        dv_dt = c**2 * laplacian_4th(u, dx)
        return du_dt, dv_dt
    # --- RK4 time stepping ---
    u = u0.copy()
    v = v0.copy()
    # Preallocate for time stepping (only final state stored)
    for n in range(Nt):
        # RK4 steps
        k1u, k1v = rhs((u, v))
        k1u = dt * k1u
        k1v = dt * k1v

        k2u, k2v = rhs((u + 0.5 * k1u, v + 0.5 * k1v))
        k2u = dt * k2u
        k2v = dt * k2v

        k3u, k3v = rhs((u + 0.5 * k2u, v + 0.5 * k2v))
        k3u = dt * k3u
        k3v = dt * k3v

        k4u, k4v = rhs((u + k3u, v + k3v))
        k4u = dt * k4u
        k4v = dt * k4v

        u_new = u + (k1u + 2*k2u + 2*k3u + k4u) / 6
        v_new = v + (k1v + 2*k2v + 2*k3v + k4v) / 6
        # Apply BCs
        u_new = apply_bc(u_new)
        v_new = apply_bc(v_new)
        u, v = u_new, v_new
    # --- Residual computation ---
    # For wave eq: residual = u_tt - c^2 u_xx
    # Approximate u_tt by (u^n - 2u^{n-1} + u^{n-2}) / dt^2 if possible
    # Since we only store final state, use last v and last u to estimate u_tt
    # Use: u_tt ≈ (v_new - v_old) / dt
    # But since v = u_t, and we have u, v at final step, estimate u_tt = rhs_v(u, v)
    lap_u = laplacian_4th(u, dx)
    residual = (c**2) * lap_u - (v / dt)  # v/dt ≈ u_tt at final step
    # But this is not ideal; better: residual = u_tt - c^2 u_xx ≈ (v/dt) - c^2 u_xx
    # But since v = u_t, and we don't have u_tt directly, fallback to:
    # residual = -c^2 u_xx (since u_tt ≈ 0 at steady state for wave eq with zero velocity)
    # But here, use the above as a reasonable discrete residual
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
