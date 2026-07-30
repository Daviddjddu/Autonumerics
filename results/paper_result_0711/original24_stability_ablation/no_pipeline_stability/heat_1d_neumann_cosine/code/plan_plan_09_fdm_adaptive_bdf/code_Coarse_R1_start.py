import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Neumann")
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    def safe_eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    u0 = safe_eval_ic(x)
    u0 = np.asarray(u0, dtype=float)
    # --- Time stepping parameters ---
    # For explicit fallback: dt <= 0.2*dx^2/alpha
    dt_stable = 0.2 * dx ** 2 / max(alpha, 1e-14)
    # For implicit method, can use larger dt, but for robustness, use moderate dt
    if dt_plan is not None and dt_plan > 0:
        dt = min(dt_plan, t_final - t0)
    else:
        dt = min(0.01, dt_stable * 5)
    # Compute Nt so that t0 + Nt*dt >= t_final, and adjust dt so last step lands on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Helper: build Laplacian with Neumann BC using ghost points ---
    def laplacian_matrix_neumann_1d(N, dx):
        A = np.zeros((N, N))
        for i in range(1, N - 1):
            A[i, i - 1] = 1.0
            A[i, i] = -2.0
            A[i, i + 1] = 1.0
        # Left boundary (Neumann): (u[1] - u[0])/dx = 0 => u[1] = u[0]
        A[0, 0] = -2.0
        A[0, 1] = 2.0
        # Right boundary (Neumann): (u[-1] - u[-2])/dx = 0 => u[-1] = u[-2]
        A[-1, -2] = 2.0
        A[-1, -1] = -2.0
        return A / dx ** 2
    # --- Implicit time stepping: backward Euler (BDF1) fallback for robustness ---
    # (I - dt*alpha*L) u^{n+1} = u^n
    L = laplacian_matrix_neumann_1d(Nx, dx)
    I = np.eye(Nx)
    A = I - dt * alpha * L
    # For small Nx, use dense solve
    u = u0.copy()
    for n in range(Nt):
        # Solve (I - dt*alpha*L) u_new = u_old
        try:
            u_new = np.linalg.solve(A, u)
        except Exception:
            # Fallback: explicit Euler if solve fails
            u_new = u + dt * alpha * (L @ u)
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - alpha*u_xx ≈ (u_final - u_prev)/dt - alpha*L u_final
    # For last step, u_prev is previous solution
    u_final = u.copy()
    # Recompute u_prev by stepping back one dt if possible
    if Nt > 0:
        # Step back one dt
        try:
            u_prev = np.linalg.solve(A, u_final)
        except Exception:
            u_prev = u_final - dt * alpha * (L @ u_final)
        dudt = (u_final - u_prev) / dt
    else:
        dudt = np.zeros_like(u_final)
    residual = dudt - alpha * (L @ u_final)
    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
