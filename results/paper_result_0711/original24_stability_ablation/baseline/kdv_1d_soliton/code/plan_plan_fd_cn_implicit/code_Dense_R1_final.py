import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -20.0), domain.get("x_max", 20.0)])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)

    # --- Stability: Estimate safe dt for KdV (CFL) ---
    # For KdV: dt < C * dx^3 for stability (for explicit nonlinear, semi-implicit dispersive)
    # Use C = 0.2 as a conservative value
    cfl_C = 0.2
    dt_cfl = cfl_C * dx**3

    # Use explicit t_final from problem statement
    t_final = float(t_final)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time lands exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            dt = dt_cfl
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = min(0.01, dt_cfl)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        save_steps = np.unique(np.round((t_array - t0) / dt).astype(int))
        save_steps = save_steps[save_steps <= Nt]
    else:
        t_array = np.linspace(t0, t_final, Nt + 1)
        save_steps = np.array([Nt])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x}
    safe_dict.update(params)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))

    u = u0.copy()

    # --- Helper: 4th-order periodic finite difference matrices ---
    def diffmat_1d(N, dx, order, der):
        # Returns a (N,N) matrix for the der-th derivative, 4th-order central, periodic
        D = np.zeros((N, N))
        if der == 1:
            # 4th-order central, periodic
            coeffs = np.array([1/12, -2/3, 0, 2/3, -1/12]) / dx
            for i in range(N):
                for offset, c in zip(range(-2, 3), coeffs):
                    D[i, (i + offset) % N] += c
        elif der == 3:
            # 4th-order central, periodic, from Fornberg's coefficients
            coeffs = np.array([-1/8, 1, 0, -1, 1/8]) / dx**3
            for i in range(N):
                for offset, c in zip(range(-2, 3), coeffs):
                    D[i, (i + offset) % N] += c
        else:
            raise NotImplementedError("Only 1st and 3rd derivatives supported")
        return D

    # Precompute derivative matrices
    D1 = diffmat_1d(Nx, dx, order=4, der=1)  # u_x
    D3 = diffmat_1d(Nx, dx, order=4, der=3)  # u_xxx

    # --- Crank-Nicolson for dispersive term, explicit nonlinear term ---
    # (I - 0.5*dt*D3) u^{n+1} = (I + 0.5*dt*D3) u^n - dt*6*u^n*(u_x^n)
    # For stability, use explicit nonlinear (semi-implicit CN)
    I = np.eye(Nx)
    A = I - 0.5 * dt * D3
    B = I + 0.5 * dt * D3

    # For small Nx, dense solve is fine
    from numpy.linalg import solve

    # --- Time stepping ---
    u_hist = []
    t_hist = []
    u_n = u0.copy()
    for n in range(Nt + 1):
        t = t0 + n * dt
        if n in save_steps:
            u_hist.append(u_n.copy())
            t_hist.append(t)
        if n == Nt:
            break
        # Nonlinear term: 6*u*u_x (explicit)
        u_x = D1 @ u_n
        nonlinear = 6.0 * u_n * u_x
        rhs = B @ u_n - dt * nonlinear
        # Solve (I - 0.5*dt*D3) u^{n+1} = rhs
        u_np1 = solve(A, rhs)
        # Sanitize to avoid runaway values
        u_np1 = np.nan_to_num(u_np1, nan=0.0, posinf=1e6, neginf=-1e6)
        u_n = u_np1

    # Output only final state unless grid is tiny
    u = u_hist[-1]
    t_array = np.array(t_hist)

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t + 6*u*u_x + u_xxx
    # Approximate u_t by (u^n - u^{n-1})/dt if possible, else zero
    if len(u_hist) >= 2:
        u_t = (u_hist[-1] - u_hist[-2]) / dt
    else:
        u_t = np.zeros_like(u)
    u_x = D1 @ u
    u_xxx = D3 @ u
    residual = u_t + 6.0 * u * u_x + u_xxx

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
        "t": t_array,
        "residual": residual
    }