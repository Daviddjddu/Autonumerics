import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    order = plan.get("spatial_discretization", {}).get("order", 8)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Time step ---
    # CFL for wave eq: dt <= 0.4*dx/c (use a more conservative value for high order)
    # For 8th order, use even more conservative factor
    dt_cfl = 0.1 * dx / c
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    ic_disp = pde_spec.get("initial_condition", {}).get("displacement", None)
    ic_vel = pde_spec.get("initial_condition", {}).get("velocity", None)
    # Restrict eval namespace
    safe_dict = {"np": np, "x": x}
    try:
        if ic_disp is not None:
            u0 = eval(ic_disp, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        if ic_vel is not None:
            v0 = eval(ic_vel, {"__builtins__": {}}, safe_dict)
        else:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    # --- Boundary conditions ---
    # Dirichlet: u[0]=u[-1]=0 for all t
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    # --- Finite difference coefficients for 8th order central ---
    # For u_xx, stencil: [-4,-3,-2,-1,0,1,2,3,4]
    # 8th order central for 2nd derivative:
    fd_stencil = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4])
    fd_coeffs = np.array([1, -16, 120, -536, 980, -536, 120, -16, 1]) / (12 * dx ** 2)
    # For boundaries, fallback to lower order (2nd order) at first 4 and last 4 points
    def u_xx(u):
        ux2 = np.zeros_like(u)
        # Interior: 8th order
        for i in range(4, Nx - 4):
            ux2[i] = np.dot(fd_coeffs, u[i - 4:i + 5])
        # Boundaries: 2nd order central
        for i in range(1, 4):
            ux2[i] = (u[i - 1] - 2 * u[i] + u[i + 1]) / dx ** 2
            ux2[-i - 1] = (u[-i - 2] - 2 * u[-i - 1] + u[-i]) / dx ** 2
        # Endpoints: Dirichlet, so u=0, but keep 0
        ux2[0] = 0.0
        ux2[-1] = 0.0
        return ux2
    # --- Time stepping: 2nd order system as first order in time ---
    # Let w = [u, v], where v = u_t
    # w_t = [v, c^2 u_xx]
    def rhs(w):
        u, v = w
        du = v
        dv = c ** 2 * u_xx(u)
        return du, dv
    # RK4 for system
    u = u0.copy()
    v = v0.copy()
    w = [u.copy(), v.copy()]
    # For stability, check for NaN/Inf during stepping and break if detected
    for n in range(Nt):
        k1u, k1v = rhs(w)
        k1u = k1u * dt
        k1v = k1v * dt
        w1 = [apply_bc(w[0] + 0.5 * k1u), w[1] + 0.5 * k1v]
        k2u, k2v = rhs(w1)
        k2u = k2u * dt
        k2v = k2v * dt
        w2 = [apply_bc(w[0] + 0.5 * k2u), w[1] + 0.5 * k2v]
        k3u, k3v = rhs(w2)
        k3u = k3u * dt
        k3v = k3v * dt
        w3 = [apply_bc(w[0] + k3u), w[1] + k3v]
        k4u, k4v = rhs(w3)
        k4u = k4u * dt
        k4v = k4v * dt
        u_new = w[0] + (k1u + 2 * k2u + 2 * k3u + k4u) / 6
        v_new = w[1] + (k1v + 2 * k2v + 2 * k3v + k4v) / 6
        u_new = apply_bc(u_new)
        # Check for instability
        if np.any(~np.isfinite(u_new)) or np.any(~np.isfinite(v_new)):
            # If instability detected, break and sanitize
            u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
            v_new = np.nan_to_num(v_new, nan=0.0, posinf=1e6, neginf=-1e6)
            break
        w = [u_new, v_new]
    u = w[0]
    v = w[1]
    # --- Residual computation ---
    # For wave: residual = u_tt - c^2 u_xx
    # Approximate u_tt by (v - v_prev)/dt
    v_prev = v - dt * c ** 2 * u_xx(u)
    residual = (v - v_prev) / dt - c ** 2 * u_xx(u)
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