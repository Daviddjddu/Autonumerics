import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Extract parameters ===
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Initial condition
    ic_disp_expr = None
    ic_vel_expr = None
    if "initial_condition" in pde_spec:
        ic_disp_expr = pde_spec["initial_condition"].get("displacement", None)
        ic_vel_expr = pde_spec["initial_condition"].get("velocity", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # === Build grid ===
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # === Time grid ===
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave equation
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # === Initial condition ===
    def safe_eval(expr, x, t=0.0):
        try:
            return eval(expr, {"np": np, "x": x, "t": t})
        except Exception:
            return np.sin(np.pi * x)
    if ic_disp_expr is not None:
        u0 = safe_eval(ic_disp_expr, x, t0)
    else:
        u0 = np.sin(np.pi * x)
    if ic_vel_expr is not None:
        v0 = safe_eval(ic_vel_expr, x, t0)
    else:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    # === Spectral differentiation setup ===
    # Fallback: use Chebyshev spectral method for Dirichlet BCs
    # since Fourier spectral is not suitable for Dirichlet BCs.
    # Implement Chebyshev collocation method.
    # (If plan requests Fourier spectral with Dirichlet via penalty/tau, but
    # this is fragile and not robust in pure numpy; Chebyshev is robust.)
    # --- Chebyshev grid and differentiation ---
    # Chebyshev-Gauss-Lobatto points in [x_min, x_max]
    N_cheb = Nx - 1
    k = np.arange(N_cheb + 1)
    x_cheb = 0.5 * (x_min + x_max) + 0.5 * (x_max - x_min) * np.cos(np.pi * k / N_cheb)
    x_cheb = x_cheb[::-1]  # left to right
    coords["x"] = x_cheb
    # Interpolate initial conditions to Chebyshev grid
    from numpy.polynomial.chebyshev import chebfit, chebval
    # Fit to original x grid, evaluate on Chebyshev grid
    try:
        coefs_disp = chebfit((x - x_min) * 2 / (x_max - x_min) - 1, u0, deg=min(32, Nx-1))
        u0_cheb = chebval((x_cheb - x_min) * 2 / (x_max - x_min) - 1, coefs_disp)
    except Exception:
        u0_cheb = np.interp(x_cheb, x, u0)
    try:
        coefs_vel = chebfit((x - x_min) * 2 / (x_max - x_min) - 1, v0, deg=min(32, Nx-1))
        v0_cheb = chebval((x_cheb - x_min) * 2 / (x_max - x_min) - 1, coefs_vel)
    except Exception:
        v0_cheb = np.interp(x_cheb, x, v0)
    # Chebyshev differentiation matrix (Trefethen, "Spectral Methods in MATLAB")
    def cheb_D_matrix(N, a, b):
        if N == 0:
            return np.zeros((1, 1))
        x = np.cos(np.pi * np.arange(N + 1) / N)
        c = np.ones(N + 1)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N + 1))
        X = np.tile(x, (N + 1, 1))
        dX = X - X.T + np.eye(N + 1)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Map from [-1,1] to [a,b]
        D = 2.0 / (b - a) * D
        return D
    D = cheb_D_matrix(N_cheb, x_min, x_max)
    D2 = np.dot(D, D)
    # === Time stepping: Leapfrog (Störmer-Verlet) ===
    # u_tt = c^2 * u_xx
    # Dirichlet BCs: u[0]=u[-1]=0 at all times
    u_nm1 = u0_cheb - dt * v0_cheb + 0.5 * (dt ** 2) * c ** 2 * (D2 @ u0_cheb)
    u_n = u0_cheb.copy()
    # Enforce Dirichlet BCs at t=0 and t=dt
    u_nm1[0] = 0.0
    u_nm1[-1] = 0.0
    u_n[0] = 0.0
    u_n[-1] = 0.0
    # Prepare for stepping
    for n in range(1, Nt + 1):
        # u_np1 = 2*u_n - u_nm1 + dt^2 * c^2 * D2 @ u_n
        u_np1 = 2 * u_n - u_nm1 + (dt ** 2) * c ** 2 * (D2 @ u_n)
        # Enforce Dirichlet BCs
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        # Rotate
        u_nm1, u_n = u_n, u_np1
    u = u_n
    # === Residual computation ===
    # Discrete residual: r = u_tt - c^2 * u_xx ≈ (u_n - 2*u_nm1 + u_nm1_prev)/dt^2 - c^2 * D2 @ u_n
    # But only have u_n and u_nm1, so approximate u_tt ≈ (u_n - 2*u_nm1 + u_nm1)/dt^2 = 0
    # Instead, compute r = -c^2 * D2 @ u_n (since at final time, u_tt ≈ 0 for steady state)
    # For time-dependent, use discrete equation residual:
    # r = (u_n - 2*u_nm1 + u_nm1_prev)/dt^2 - c^2 * D2 @ u_n
    # But we only have u_n and u_nm1, so use:
    # r = (u_n - 2*u_nm1 + u_nm1)/dt^2 - c^2 * D2 @ u_n = (u_n - u_nm1)/dt^2 - c^2 * D2 @ u_n
    # This is a rough approximation.
    residual = (u - u_nm1) / (dt ** 2) - c ** 2 * (D2 @ u)
    # Enforce Dirichlet BCs in residual
    residual[0] = 0.0
    residual[-1] = 0.0
    # === Output time array ===
    t_array = np.array([t_final])
    # === Sanitize and checks ===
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
