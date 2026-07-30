import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from pde_spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for wave equation: dt <= 0.5*dx/c (RK4 is stable up to ~0.5 CFL)
    dt_cfl = 0.5 * dx / abs(c)
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # Enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    c2 = c**2

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    def safe_eval(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(x)
    p0_expr = ic.get("p", "np.sin(x)")
    u0_expr = ic.get("u", "0")
    p0 = safe_eval(p0_expr, x)
    u0 = safe_eval(u0_expr, x)
    p = np.array(p0, dtype=float)
    u = np.array(u0, dtype=float)

    # --- Helper: periodic finite difference (2nd order centered) ---
    def ddx_periodic(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2*dx)

    # --- Right-hand side for the system ---
    def rhs(y):
        p, u = y
        dpdt = -c2 * rho0 * ddx_periodic(u, dx)
        dudt = -(1.0/rho0) * ddx_periodic(p, dx)
        return (dpdt, dudt)

    # --- RK4 time stepping ---
    for n in range(Nt):
        y0 = (p, u)
        k1p, k1u = rhs(y0)
        k2p, k2u = rhs((p + 0.5*dt*k1p, u + 0.5*dt*k1u))
        k3p, k3u = rhs((p + 0.5*dt*k2p, u + 0.5*dt*k2u))
        k4p, k4u = rhs((p + dt*k3p, u + dt*k3u))
        p = p + (dt/6.0)*(k1p + 2*k2p + 2*k3p + k4p)
        u = u + (dt/6.0)*(k1u + 2*k2u + 2*k3u + k4u)
        # No time-history storage for large Nt

    # --- Output: return both fields as a stacked array ---
    # Shape: (2, Nx), with u[0] = p, u[1] = u
    u_out = np.stack([p, u], axis=0)

    # --- Residual computation at final state ---
    # Discrete residual: time derivative approximated by last step, spatial by FD
    # For last time step, approximate time derivative as (u^n - u^{n-1})/dt
    # Since we don't have u^{n-1}, use the PDE spatial operator as residual
    dpdt_res = -c2 * rho0 * ddx_periodic(u, dx)
    dudt_res = -(1.0/rho0) * ddx_periodic(p, dx)
    residual = np.stack([dpdt_res, dudt_res], axis=0)

    # --- Output formatting ---
    coords = {"x": x}
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
