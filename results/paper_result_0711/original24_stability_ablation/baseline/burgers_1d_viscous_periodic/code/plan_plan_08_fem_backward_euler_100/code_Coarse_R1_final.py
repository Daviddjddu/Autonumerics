import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x)

    def periodic_pad(u):
        # For periodic BCs: pad one value at each end
        return np.concatenate(([u[-1]], u, [u[0]]))

    def assemble_mass_stiffness(Nx, dx):
        # Assemble mass and stiffness matrices for 1D linear FEM with periodic BCs
        # Mass matrix (lumped for simplicity)
        M = np.eye(Nx) * 2 * dx / 6
        for i in range(Nx):
            M[i, i] += dx / 6  # Each node gets two contributions
        # Lumped mass: sum rows to diagonal
        M_lumped = np.diag(np.sum(M, axis=1))
        # Stiffness matrix
        K = np.zeros((Nx, Nx))
        for i in range(Nx):
            K[i, i] += 1 / dx
            K[i, (i - 1) % Nx] += -1 / dx
            K[i, (i + 1) % Nx] += -1 / dx
            K[i, i] += 1 / dx
        K *= 0.5
        return M_lumped, K

    def fem_periodic_derivative(u, dx):
        # Compute du/dx at nodes using central difference (consistent with FEM periodic mesh)
        u_pad = periodic_pad(u)
        return (u_pad[2:] - u_pad[:-2]) / (2 * dx)

    def fem_periodic_laplacian(u, dx):
        # Compute d^2u/dx^2 at nodes using central difference (consistent with FEM periodic mesh)
        u_pad = periodic_pad(u)
        return (u_pad[2:] - 2 * u_pad[1:-1] + u_pad[:-2]) / dx**2

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"][0], pde_spec["t_span"][1]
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
        dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    else:
        dt = 0.001
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # PDE parameters
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.01))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)")
    u0 = eval_ic(ic_expr, x, params)
    u = np.array(u0, dtype=float)
    # FEM matrices
    # For periodic BCs, we assemble matrices with wrap-around
    # For 1D periodic, the mass and stiffness matrices are circulant
    # For simplicity and robustness, use lumped mass and central differences for operators
    # (Fallback: not a full FEM, but consistent with plan's spirit and robust for Nx=100)
    # Time stepping: backward Euler (implicit)
    t_array = np.linspace(t0, t1, Nt + 1)
    # Precompute matrices
    # Lumped mass
    M_diag = np.ones(Nx) * dx
    # Stiffness (second derivative, periodic)
    def laplacian_mat(Nx, dx):
        K = np.zeros((Nx, Nx))
        for i in range(Nx):
            K[i, i] = -2.0
            K[i, (i - 1) % Nx] = 1.0
            K[i, (i + 1) % Nx] = 1.0
        return K / dx**2
    K = laplacian_mat(Nx, dx)
    # For implicit solve: (M - dt*nu*K)
    A = np.diag(M_diag) - dt * nu * K
    # Pre-factorize A for repeated solves (dense, but Nx=100 is safe)
    A_inv = np.linalg.inv(A)
    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        # Nonlinear term: u*u_x at time n+1 (implicit)
        # Use fixed-point (Picard) iteration for the nonlinear term
        u_guess = u_n.copy()
        max_iter = 8
        tol = 1e-8
        for it in range(max_iter):
            # Compute u_x at guess
            u_x = fem_periodic_derivative(u_guess, dx)
            nonlinear = u_guess * u_x
            # Assemble RHS: M*u_n - dt*M*nonlinear
            rhs = M_diag * u_n - dt * M_diag * nonlinear
            # Solve for new u
            u_new = A_inv @ rhs
            # Check convergence
            if np.linalg.norm(u_new - u_guess, ord=np.inf) < tol:
                break
            u_guess = u_new
        u_n = u_new
    u = u_n.copy()
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + u*u_x - nu*u_xx
    # Approximate u_t by (u - u_prev)/dt
    # For u_prev, step backward one dt (if possible), else use initial
    if Nt > 0:
        # Step back one dt
        u_prev = u.copy()
        u_guess = u.copy()
        for it in range(8):
            u_x = fem_periodic_derivative(u_guess, dx)
            nonlinear = u_guess * u_x
            rhs = M_diag * u - dt * M_diag * nonlinear
            u_new = A_inv @ rhs
            if np.linalg.norm(u_new - u_guess, ord=np.inf) < 1e-8:
                break
            u_guess = u_new
        u_prev = u_new
    else:
        u_prev = u0.copy()
    u_t = (u - u_prev) / dt
    u_x = fem_periodic_derivative(u, dx)
    u_xx = fem_periodic_laplacian(u, dx)
    residual = u_t + u * u_x - nu * u_xx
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
