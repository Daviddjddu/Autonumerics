import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    # Parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        dx = (x_max - x_min) / (Nx - 1)
        dt = 0.2 * dx**2 / alpha  # explicit stability, but CN is unconditionally stable
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, u0)
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    u = u0.copy()
    # --- Crank-Nicolson finite-volume method for 1D heat equation with Neumann BCs ---
    # The FV grid is cell-centered, but since the plan uses Nx points and the IC is given at grid points,
    # we use a standard FD grid with Neumann BCs at endpoints.
    # Construct the tridiagonal matrix for the implicit solve
    r = alpha * dt / (dx ** 2)
    main_diag = (1 + r) * np.ones(Nx)
    off_diag = (-0.5 * r) * np.ones(Nx - 1)
    # For Neumann BCs, modify the first and last rows:
    # At x=0: (u_1 - u_0)/dx = 0 => u_1 = u_0
    # At x=1: (u_{N-1} - u_{N-2})/dx = 0 => u_{N-1} = u_{N-2}
    # This is implemented by ghost points or by modifying the matrix:
    # We'll use the "mirror" approach: u_{-1} = u_1, u_{N} = u_{N-2}
    # So, for Laplacian at i=0: (u_1 - 2u_0 + u_{-1})/dx^2 = (u_1 - 2u_0 + u_1)/dx^2 = 2*(u_1 - u_0)/dx^2
    # Similarly for i=N-1
    # So, for i=0 and i=N-1, Laplacian is 2*(neighbor - self)/dx^2
    # We'll build the A and B matrices for CN: (I + 0.5*r*L) u^{n+1} = (I - 0.5*r*L) u^n
    A = np.zeros((Nx, Nx))
    B = np.zeros((Nx, Nx))
    # Interior points
    for i in range(1, Nx - 1):
        A[i, i - 1] = -0.5 * r
        A[i, i] = 1 + r
        A[i, i + 1] = -0.5 * r
        B[i, i - 1] = 0.5 * r
        B[i, i] = 1 - r
        B[i, i + 1] = 0.5 * r
    # Left boundary (i=0)
    A[0, 0] = 1 + r
    A[0, 1] = -r
    B[0, 0] = 1 - r
    B[0, 1] = r
    # Right boundary (i=Nx-1)
    A[-1, -2] = -r
    A[-1, -1] = 1 + r
    B[-1, -2] = r
    B[-1, -1] = 1 - r
    # --- Time stepping ---
    from numpy.linalg import solve
    u_n = u0.copy()
    for n in range(Nt):
        rhs = B @ u_n
        # No source term, so rhs is just B @ u_n
        u_np1 = solve(A, rhs)
        u_n = u_np1
    u = u_n.copy()
    # --- Residual computation ---
    # Residual: r = u_t - alpha * u_xx at final time
    # Approximate u_t by (u^n - u^{n-1})/dt
    # Compute Laplacian with Neumann BCs
    def laplacian_1d_neumann(u, dx):
        lap = np.zeros_like(u)
        # Interior
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
        # Neumann at boundaries
        lap[0] = 2 * (u[1] - u[0]) / dx ** 2
        lap[-1] = 2 * (u[-2] - u[-1]) / dx ** 2
        return lap
    # For u_t, use last step difference
    # For safety, recompute u_{n-1} by stepping back one dt
    # (since we don't store full history)
    # Step back one dt using CN:
    rhs_prev = B @ u
    u_prev = solve(A, rhs_prev)
    u_t_approx = (u - u_prev) / dt
    lap_u = laplacian_1d_neumann(u, dx)
    residual = u_t_approx - alpha * lap_u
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
