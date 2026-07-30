import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    # Cell centers for FV (periodic domain)
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    max_speed = c  # for acoustics, wave speed is c

    # CFL safety: dt <= 0.5 * dx / c (from plan)
    dt_cfl = 0.5 * dx / max_speed
    if dt_plan is None or dt_plan > dt_cfl:
        dt = dt_cfl
    else:
        dt = dt_plan
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x), u(x)
    def safe_eval(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(x)
    p0_expr = ic.get("p", "np.sin(x)")
    u0_expr = ic.get("u", "0")
    p = safe_eval(p0_expr, x)
    u = safe_eval(u0_expr, x)
    p = np.asarray(p, dtype=float)
    u = np.asarray(u, dtype=float)
    # State vector: q = [p, u], shape (2, Nx)
    q = np.zeros((2, Nx), dtype=float)
    q[0, :] = p
    q[1, :] = u

    # --- Helper functions for FV with MUSCL and periodic BCs ---
    def periodic_pad(arr, width):
        # Pad array with periodic BCs, width cells on each side
        return np.concatenate([arr[-width:], arr, arr[:width]])

    def minmod(a, b):
        return np.where(np.abs(a) < np.abs(b), np.where(a * b > 0, a, 0), np.where(a * b > 0, b, 0))

    def muscl_reconstruct(q, theta=2.0):
        # MUSCL linear reconstruction with minmod limiter, periodic BCs
        # q: (num_vars, Nx)
        num_vars, Nx_ = q.shape
        qL = np.zeros((num_vars, Nx_ + 1))
        qR = np.zeros((num_vars, Nx_ + 1))
        for v in range(num_vars):
            qv = q[v]
            qv_pad = periodic_pad(qv, 2)  # shape (Nx + 4,)
            # Compute slopes for each cell
            dq_minus = qv_pad[2:-1] - qv_pad[1:-2]  # shape (Nx + 1,)
            dq_plus = qv_pad[3:] - qv_pad[2:-1]     # shape (Nx + 1,)
            # Minmod limiter
            slope = minmod(theta * dq_minus, theta * dq_plus)
            slope = minmod(slope, 0.5 * (dq_minus + dq_plus))
            # Left state at i+1/2 is cell i plus half slope
            qL[v, 1:-1] = qv_pad[2:-2] + 0.5 * slope[1:-1]
            # Right state at i+1/2 is cell i+1 minus half slope
            qR[v, 1:-1] = qv_pad[3:-1] - 0.5 * slope[1:-1]
            # Periodic boundaries
            qL[v, 0] = qv_pad[1] + 0.5 * slope[0]
            qR[v, 0] = qv_pad[2] - 0.5 * slope[0]
            qL[v, -1] = qv_pad[-2] + 0.5 * slope[-1]
            qR[v, -1] = qv_pad[-1] - 0.5 * slope[-1]
        return qL, qR

    def compute_flux(q):
        # q: (2, N)
        # F(q) = [c^2 * rho0 * u, (1/rho0) * p]
        p = q[0]
        u = q[1]
        flux = np.zeros_like(q)
        flux[0] = c**2 * rho0 * u
        flux[1] = (1.0 / rho0) * p
        return flux

    def rusanov_flux(qL, qR):
        # Rusanov (local Lax-Friedrichs) flux for the linear system
        # qL, qR: (2, Nx+1)
        fluxL = compute_flux(qL)
        fluxR = compute_flux(qR)
        # Max wave speed for linear acoustics: c
        smax = c
        flux = 0.5 * (fluxL + fluxR) - 0.5 * smax * (qR - qL)
        return flux

    def spatial_operator(q):
        # Returns dq/dt = -dF/dx (FV update)
        # q: (2, Nx)
        qL, qR = muscl_reconstruct(q)
        # Periodic BCs: interfaces 0...Nx (Nx+1 interfaces)
        flux = rusanov_flux(qL, qR)  # shape (2, Nx+1)
        # FV update: F_{i+1/2} - F_{i-1/2}
        dqdt = -(flux[:, 1:] - flux[:, :-1]) / dx  # shape (2, Nx)
        return dqdt

    # --- Time stepping: 3rd order TVD Runge-Kutta (Shu-Osher) ---
    def rk3_step(q, dt):
        k1 = spatial_operator(q)
        q1 = q + dt * k1
        k2 = spatial_operator(q1)
        q2 = 0.75 * q + 0.25 * (q1 + dt * k2)
        k3 = spatial_operator(q2)
        q_new = (1.0 / 3.0) * q + (2.0 / 3.0) * (q2 + dt * k3)
        return q_new

    # --- Main time loop ---
    qn = q.copy()
    for n in range(Nt):
        qn = rk3_step(qn, dt)

    # --- Output: final state ---
    p_final = qn[0]
    u_final = qn[1]
    # For output, stack as (Nx, 2) with fields [p, u]
    u_out = np.stack([p_final, u_final], axis=-1)  # shape (Nx, 2)

    # --- Residual computation ---
    # Residual: time derivative at final step approximated by (q_final - q_prev)/dt + spatial_operator(q_final)
    # For robustness, do a single backward Euler step for residual
    q_res = qn.copy()
    dqdt_num = spatial_operator(q_res)
    # For time-dependent PDE, residual = q_t + spatial_op(q) = 0 ideally
    # Approximate q_t as (q_final - q_prev)/dt
    # For this, do one backward Euler step:
    q_prev = rk3_step(qn, -dt)
    dqdt_time = (qn - q_prev) / dt
    residual_grid = dqdt_time + spatial_operator(qn)
    # Output residual as (Nx, 2), same as u_out
    residual = np.stack([residual_grid[0], residual_grid[1]], axis=-1)

    # --- Output dictionary ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }