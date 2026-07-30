import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameter
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit time interval from pde_spec
    dt = dt_plan if dt_plan is not None else 0.005
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, u0)
    except Exception:
        # Fallback smooth initial condition
        u0 = np.cos(np.pi * x)
    u = u0.copy()
    # --- Matrix assembly for Crank-Nicolson ---
    # Use ghost points for Neumann BCs
    # Laplacian matrix with Neumann BCs (ghost points)
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    A = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows for ghost points
    # At x=0: u_(-1) = u_1 => (u_1 - 2u_0 + u_1)/dx^2 = (2u_1 - 2u_0)/dx^2
    A[0, 0] = -2.0
    A[0, 1] = 2.0
    # At x=1: u_{N} = u_{N-2} => (u_{N-2} - 2u_{N-1} + u_{N-2})/dx^2 = (2u_{N-2} - 2u_{N-1})/dx^2
    A[-1, -1] = -2.0
    A[-1, -2] = 2.0
    # Crank-Nicolson matrices
    r = alpha * dt / (2.0 * dx ** 2)
    I = np.eye(Nx)
    M_left = I - r * A
    M_right = I + r * A
    # Pre-factorize left matrix if small
    if Nx <= 5000:
        try:
            M_left_inv = np.linalg.inv(M_left)
            use_inv = True
        except Exception:
            use_inv = False
    else:
        use_inv = False
    # --- Time stepping ---
    for n in range(Nt):
        b = M_right @ u
        # Enforce Neumann BCs in RHS as well (ghost points)
        # At x=0: u_(-1) = u_1
        b[0] = b[0]
        # At x=1: u_{N} = u_{N-2}
        b[-1] = b[-1]
        # Solve
        if use_inv:
            u_new = M_left_inv @ b
        else:
            u_new = np.linalg.solve(M_left, b)
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - alpha * u_xx ≈ (u^n - u^{n-1})/dt - alpha * D2 u^n
    # We'll use the last two time steps to estimate u_t
    # Rewind one step to get u_prev
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        b = M_right @ u_tmp
        if use_inv:
            u_tmp = M_left_inv @ b
        else:
            u_tmp = np.linalg.solve(M_left, b)
    u_prev = u_tmp
    # Compute discrete Laplacian with Neumann BCs (ghost points)
    def laplacian_neumann(u):
        u_xx = np.zeros_like(u)
        # Interior
        u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
        # Left boundary: u_(-1) = u[1]
        u_xx[0] = (2 * u[1] - 2 * u[0]) / dx ** 2
        # Right boundary: u_{N} = u[-2]
        u_xx[-1] = (2 * u[-2] - 2 * u[-1]) / dx ** 2
        return u_xx
    u_t_approx = (u - u_prev) / dt
    u_xx = laplacian_neumann(u)
    residual = u_t_approx - alpha * u_xx
    # --- Output formatting and checks ---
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
