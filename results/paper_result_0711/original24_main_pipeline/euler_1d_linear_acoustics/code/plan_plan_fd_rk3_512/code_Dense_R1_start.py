import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = pde_spec.get("final_time", 1.0)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Use CFL for wave speed c
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # p(x,0)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x})
        p0 = np.asarray(p0, dtype=float)
    except Exception:
        p0 = np.sin(x)
    # u(x,0)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: 4th order central difference with periodic BCs ---
    def diff_periodic(f, dx):
        # 4th order central difference, periodic
        return (np.roll(f, -2) - 8*np.roll(f, -1) + 8*np.roll(f, 1) - np.roll(f, 2)) / (12*dx)

    # --- Time stepping: SSP-RK3 ---
    p = p0.copy()
    u = u0.copy()
    # For residual computation, store previous step
    p_prev = p.copy()
    u_prev = u.copy()

    for n in range(Nt):
        # Save previous for residual
        if n == Nt - 1:
            p_prev = p.copy()
            u_prev = u.copy()

        # Stage 1
        dpdx = diff_periodic(p, dx)
        dudx = diff_periodic(u, dx)
        p1 = p - dt * (c**2 * rho0 * dudx)
        u1 = u - dt * ((1.0 / rho0) * dpdx)

        # Stage 2
        dpdx1 = diff_periodic(p1, dx)
        dudx1 = diff_periodic(u1, dx)
        p2 = 0.75 * p + 0.25 * (p1 - dt * (c**2 * rho0 * dudx1))
        u2 = 0.75 * u + 0.25 * (u1 - dt * ((1.0 / rho0) * dpdx1))

        # Stage 3
        dpdx2 = diff_periodic(p2, dx)
        dudx2 = diff_periodic(u2, dx)
        p = (1.0/3.0) * p + (2.0/3.0) * (p2 - dt * (c**2 * rho0 * dudx2))
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 - dt * ((1.0 / rho0) * dpdx2))

    # --- Output: return only final state ---
    # For output, stack p and u into a single array of shape (2, Nx)
    u_out = np.stack([p, u], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Discrete residual at final state: use PDE at final time
    # For time derivative, use backward difference if possible
    if Nt > 0:
        dt_res = dt
        # p_t ≈ (p - p_prev) / dt
        # u_t ≈ (u - u_prev) / dt
        p_t = (p - p_prev) / dt_res
        u_t = (u - u_prev) / dt_res
    else:
        # Only one step, use zeros
        p_t = np.zeros_like(p)
        u_t = np.zeros_like(u)
    dudx = diff_periodic(u, dx)
    dpdx = diff_periodic(p, dx)
    # Residuals for each equation
    res_p = p_t + c**2 * rho0 * dudx
    res_u = u_t + (1.0 / rho0) * dpdx
    # Stack residuals to shape (2, Nx)
    residual = np.stack([res_p, res_u], axis=0)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    coords = {"x": x}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
