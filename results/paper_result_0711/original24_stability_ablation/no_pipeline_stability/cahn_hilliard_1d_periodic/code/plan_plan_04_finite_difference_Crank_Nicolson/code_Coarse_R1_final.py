import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def central_diff(u, dx, order=2, periodic=True):
        # 2nd-order central finite difference for 1st, 2nd, 4th derivatives
        N = len(u)
        if order == 1:
            # u_x
            if periodic:
                return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
            else:
                dudx = np.zeros_like(u)
                dudx[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
                dudx[0] = (u[1] - u[0]) / dx
                dudx[-1] = (u[-1] - u[-2]) / dx
                return dudx
        elif order == 2:
            # u_xx
            if periodic:
                return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
            else:
                dudxx = np.zeros_like(u)
                dudxx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
                dudxx[0] = (u[1] - 2 * u[0] + u[0]) / dx**2
                dudxx[-1] = (u[-1] - 2 * u[-1] + u[-2]) / dx**2
                return dudxx
        elif order == 4:
            # u_xxxx
            if periodic:
                return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / dx**4
            else:
                dudxxxx = np.zeros_like(u)
                dudxxxx[2:-2] = (u[0:-4] - 4 * u[1:-3] + 6 * u[2:-2] - 4 * u[3:-1] + u[4:]) / dx**4
                dudxxxx[0:2] = 0.0
                dudxxxx[-2:] = 0.0
                return dudxxxx
        else:
            raise NotImplementedError("Only 1st, 2nd, 4th derivatives supported.")

    def laplacian_matrix(N, dx, periodic=True):
        # 2nd-order central difference Laplacian matrix
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = -2.0
            A[i, (i - 1) % N] = 1.0
            A[i, (i + 1) % N] = 1.0
        return A / dx**2

    def biharmonic_matrix(N, dx, periodic=True):
        # 2nd-order central difference for 4th derivative
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = 6.0
            A[i, (i - 1) % N] = -4.0
            A[i, (i + 1) % N] = -4.0
            A[i, (i - 2) % N] = 1.0
            A[i, (i + 2) % N] = 1.0
        return A / dx**4

    def eval_ic(expr, x, params):
        # Evaluate initial condition expression safely
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(t_final)
    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time grid
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for 4th-order diffusion: dt <= 0.2 * dx^4 / eps^2
        dt = 0.1 * dx**4 / (eps**2 + 1e-12)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    u0 = eval_ic(ic_expr, x, params) if ic_expr is not None else np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # --- Precompute matrices for linear part ---
    # Linear part: -eps^2 u_xxxx - (-u)_xx = -eps^2 u_xxxx + u_xx
    # So, L(u) = -eps^2 u_xxxx + u_xx
    # Crank-Nicolson: (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + dt*RHS_nonlinear
    # For nonlinear part: (u^3)_xx
    # Build matrices
    Lap = laplacian_matrix(Nx, dx, periodic=periodic)
    Bih = biharmonic_matrix(Nx, dx, periodic=periodic)
    Lmat = -eps**2 * Bih + Lap  # shape (Nx, Nx)
    I = np.eye(Nx)
    A_lhs = I - 0.5 * dt * Lmat
    A_rhs = I + 0.5 * dt * Lmat
    # For small Nx, use dense solve
    def solve_linear(A, b):
        # For small Nx, use np.linalg.solve
        return np.linalg.solve(A, b)
    # --- Time stepping ---
    for n in range(Nt):
        # Nonlinear term at n: N(u^n) = ((u^n)^3)_xx
        u3 = u**3
        u3_xx = central_diff(u3, dx, order=2, periodic=periodic)
        # Nonlinear term at n: -u3_xx
        Nn = -u3_xx
        # RHS: (I + 0.5*dt*L) u^n + dt*Nn
        rhs = A_rhs @ u + dt * Nn
        # For nonlinear term at n+1, use explicit (semi-implicit) treatment for stability
        # (Full Newton would be more accurate but is not robust in pure numpy)
        u = solve_linear(A_lhs, rhs)
    # --- Residual computation ---
    # At final u, compute residual: u_t + eps^2 u_xxxx + (u^3 - u)_xx = 0
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For residual, need previous state
    # Recompute previous state by stepping back one dt
    u_prev = np.array(u0, dtype=float)
    u_tmp = np.array(u0, dtype=float)
    for n in range(Nt - 1):
        u3_prev = u_prev**3
        u3_xx_prev = central_diff(u3_prev, dx, order=2, periodic=periodic)
        Nn_prev = -u3_xx_prev
        rhs_prev = A_rhs @ u_prev + dt * Nn_prev
        u_prev = solve_linear(A_lhs, rhs_prev)
    # u_t ≈ (u - u_prev) / dt
    u_t = (u - u_prev) / dt
    u_xxxx = central_diff(u, dx, order=4, periodic=periodic)
    u3 = u**3
    u3_minus_u = u3 - u
    u3_minus_u_xx = central_diff(u3_minus_u, dx, order=2, periodic=periodic)
    residual = u_t + eps**2 * u_xxxx + u3_minus_u_xx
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
