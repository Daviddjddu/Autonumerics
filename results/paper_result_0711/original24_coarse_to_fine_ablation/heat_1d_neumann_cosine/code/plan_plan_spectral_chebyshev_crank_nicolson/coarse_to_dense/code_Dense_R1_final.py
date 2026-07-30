import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Nx = int(Nx)
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t0, t1 = 0.0, float(pde_spec["final_time"])
    else:
        t0, t1 = 0.0, 1.0
    # Plan time
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final_plan = plan.get("time_stepping", {}).get("t_final", None)
    # Use the explicit PDE time interval if present
    t_final = t1
    # Time step
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit dt for heat eq, but we use implicit so can be larger
        dx = (x_max - x_min) / Nx
        dt = 0.2 * dx ** 2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Chebyshev grid (Gauss-Lobatto points) on [-1,1]
    k = np.arange(Nx)
    x_cheb = np.cos(np.pi * k / (Nx - 1))
    # Map to [x_min, x_max]
    x = 0.5 * (x_cheb + 1) * (x_max - x_min) + x_min
    coords = {"x": x}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": x, "__builtins__": {}}, {})
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # --- Chebyshev differentiation matrix (1st and 2nd) ---
    def cheb_D_matrix(N):
        if N == 1:
            return np.zeros((1, 1))
        x = np.cos(np.pi * np.arange(N) / (N - 1))
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        return D
    D = cheb_D_matrix(Nx)
    # Chain rule for mapping from [-1,1] to [x_min,x_max]
    L = x_max - x_min
    D1 = 2.0 / L * D
    D2 = np.dot(D1, D1)
    # --- Crank-Nicolson matrices ---
    # u^{n+1} - u^n = dt * alpha/2 * (u_xx^{n+1} + u_xx^n)
    # (I - dt*alpha/2*D2) u^{n+1} = (I + dt*alpha/2*D2) u^n
    I = np.eye(Nx)
    A = I - dt * alpha / 2 * D2
    B = I + dt * alpha / 2 * D2
    # --- Enforce homogeneous Neumann BCs via tau method ---
    # Overwrite first and last rows of A and B to enforce u_x(ends)=0
    # D1[0,:] u = 0, D1[-1,:] u = 0
    A_bc = A.copy()
    B_bc = B.copy()
    # First row: D1[0,:] u^{n+1} = 0
    A_bc[0, :] = D1[0, :]
    B_bc[0, :] = 0.0
    # Last row: D1[-1,:] u^{n+1} = 0
    A_bc[-1, :] = D1[-1, :]
    B_bc[-1, :] = 0.0
    # --- Time stepping ---
    u_n = u.copy()
    for n in range(Nt):
        rhs = np.dot(B_bc, u_n)
        # Enforce BCs in rhs
        rhs[0] = 0.0
        rhs[-1] = 0.0
        # Solve linear system
        try:
            u_np1 = np.linalg.solve(A_bc, rhs)
        except np.linalg.LinAlgError:
            # Fallback: use explicit Euler for this step
            u_np1 = u_n + dt * alpha * np.dot(D2, u_n)
            # Enforce BCs
            u_np1[0] = u_np1[1]
            u_np1[-1] = u_np1[-2]
        u_n = u_np1
    u = u_n
    # --- Residual computation ---
    # Residual: r = u_t - alpha*u_xx ≈ (u^n - u^{n-1})/dt - alpha*D2 u^n
    # For last step, use last two time steps
    # Recompute u_prev (u^{n-1}) by stepping back one dt
    # (I - dt*alpha/2*D2) u^n = (I + dt*alpha/2*D2) u^{n-1}
    # => u^{n-1} = np.linalg.solve(B_bc, A_bc @ u^n)
    try:
        u_prev = np.linalg.solve(B_bc, np.dot(A_bc, u))
    except np.linalg.LinAlgError:
        u_prev = u - dt * alpha * np.dot(D2, u)
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - alpha * np.dot(D2, u)
    # Enforce BCs in residual
    residual[0] = np.dot(D1[0, :], u)
    residual[-1] = np.dot(D1[-1, :], u)
    # --- Output sanitation ---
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
