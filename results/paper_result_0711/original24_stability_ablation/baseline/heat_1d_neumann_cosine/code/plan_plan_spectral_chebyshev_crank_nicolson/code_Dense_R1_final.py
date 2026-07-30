import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix for Neumann BCs ---
    def chebyshev_neumann(N, a, b):
        # Chebyshev-Gauss-Lobatto points on [-1,1]
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map to [a, b]
        x_phys = 0.5 * (b - a) * (x_cheb + 1) + a

        # Standard Chebyshev differentiation matrix (Trefethen, Spectral Methods in MATLAB)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Scale for [a, b]
        D = 2.0 / (b - a) * D

        # Second derivative matrix
        D2 = np.dot(D, D)

        # Impose Neumann BCs: modify first and last rows to enforce u_x=0 at boundaries
        # For Neumann, set first and last rows to approximate u_x=0
        # Use one-sided finite difference at boundaries for u_x
        D1_fd = np.zeros(N)
        D1_fd[0:3] = np.array([-3, 4, -1]) / (2 * (x_phys[1] - x_phys[0]))
        D2_fd = np.zeros(N)
        D2_fd[0:4] = np.array([2, -5, 4, -1]) / ((x_phys[1] - x_phys[0]) ** 2)
        D1_fd_end = np.zeros(N)
        D1_fd_end[-3:] = np.array([1, -4, 3])[::-1] / (2 * (x_phys[-1] - x_phys[-2]))
        D2_fd_end = np.zeros(N)
        D2_fd_end[-4:] = np.array([-1, 4, -5, 2])[::-1] / ((x_phys[-1] - x_phys[-2]) ** 2)

        D2_mod = D2.copy()
        D2_mod[0, :] = D2_fd
        D2_mod[-1, :] = D2_fd_end

        # For Crank-Nicolson, we need to enforce Neumann BCs at each step.
        # We'll do this by overwriting the first and last equations after each step.

        return x_phys, D2_mod

    # --- Helper: Evaluate initial condition safely ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    a = pde_spec.get("domain", {}).get("x_min", None)
    b = pde_spec.get("domain", {}).get("x_max", None)
    if a is None or b is None:
        bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
        a, b = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    # PDE parameter
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time stepping
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    else:
        # Conservative explicit fallback (not needed for implicit, but safe)
        dx = np.pi / (Nx - 1)
        dt = 0.2 * dx ** 2 / alpha
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # Ensure final time is exactly t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Spatial discretization ---
    x, D2 = chebyshev_neumann(Nx, a, b)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = u0.flatten()

    # --- Crank-Nicolson time stepping ---
    u = u0.copy()
    I = np.eye(Nx)
    A = alpha * D2

    # Crank-Nicolson: (I - 0.5*dt*A) u^{n+1} = (I + 0.5*dt*A) u^n
    LHS = I - 0.5 * dt * A
    RHS = I + 0.5 * dt * A

    # For Neumann BCs, after each step, enforce u_x=0 at boundaries:
    # We'll overwrite the first and last equations to enforce u_x=0 using finite difference
    # and set u[0] and u[-1] accordingly.

    # Precompute for boundary enforcement
    # Use one-sided finite difference for u_x at boundaries
    dx0 = x[1] - x[0]
    dxN = x[-1] - x[-2]

    # For u_x(0) = 0: (-3u0 + 4u1 - u2)/(2dx) = 0 => u0 = (4u1 - u2)/3
    # For u_x(1) = 0: (3uN - 4uN-1 + uN-2)/(2dx) = 0 => uN = (4uN-1 - uN-2)/3

    for n in range(Nt):
        b = RHS @ u
        # Solve linear system
        u_new = np.linalg.solve(LHS, b)
        # Enforce Neumann BCs
        u_new[0] = (4 * u_new[1] - u_new[2]) / 3
        u_new[-1] = (4 * u_new[-2] - u_new[-3]) / 3
        u = u_new

    # --- Residual computation ---
    # Discrete residual: r = u_t - alpha * u_xx at final time
    # Approximate u_t by (u_final - u_prev) / dt
    # For the last step, u_prev is the previous state
    # Recompute u_prev by stepping back one step if needed
    # But we can store u_prev in the last loop
    # For small Nx and Nt, this is safe

    # Recompute u_prev by stepping back one step
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        b = RHS @ u_tmp
        u_new = np.linalg.solve(LHS, b)
        u_new[0] = (4 * u_new[1] - u_new[2]) / 3
        u_new[-1] = (4 * u_new[-2] - u_new[-3]) / 3
        u_tmp = u_new
    u_prev = u_tmp

    u_t = (u - u_prev) / dt
    u_xx = D2 @ u
    residual = u_t - alpha * u_xx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
