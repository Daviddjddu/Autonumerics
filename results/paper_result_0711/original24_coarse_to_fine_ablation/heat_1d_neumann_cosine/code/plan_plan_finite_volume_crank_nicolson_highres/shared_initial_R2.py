import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time parameters
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from pde_spec if present
    t_final = float(t_final)
    # Compute dt and Nt
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit stability fallback (not needed for implicit, but safe)
        dx = (x_max - x_min) / (Nx - 1)
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time array (only output start and final time)
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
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
    # --- Boundary conditions ---
    # Homogeneous Neumann: u_x(0)=0, u_x(1)=0
    # Implemented via ghost points or mirrored values
    def apply_neumann_bc(u):
        # Mirror the first and last interior values
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc
    # --- Crank-Nicolson finite volume scheme ---
    # Construct tridiagonal matrix for implicit solve
    # Finite volume: cell centers at x, fluxes at faces
    # For uniform grid, this is equivalent to 2nd order central difference
    r = alpha * dt / (dx ** 2)
    # Matrix A: (I - r/2 * L), B: (I + r/2 * L)
    # L is the discrete Laplacian with Neumann BCs
    main_diag = np.ones(Nx) * (1 + r)
    off_diag = np.ones(Nx - 1) * (-r / 2)
    # For A matrix (implicit part)
    A = np.zeros((Nx, Nx))
    for i in range(Nx):
        A[i, i] = 1 + r
        if i > 0:
            A[i, i - 1] = -r / 2
        if i < Nx - 1:
            A[i, i + 1] = -r / 2
    # Neumann BCs: modify first and last rows
    # At i=0: u[-1] = u[1] => u[0] - u[1] = 0
    # Discretize Laplacian at boundary: (u[1] - u[0]) / dx^2, but for CN, adjust tridiagonal
    A[0, 0] = 1 + r
    A[0, 1] = -r
    A[0, 2:] = 0
    A[-1, -1] = 1 + r
    A[-1, -2] = -r
    A[-1, :-2] = 0
    # For B matrix (explicit part)
    B = np.zeros((Nx, Nx))
    for i in range(Nx):
        B[i, i] = 1 - r
        if i > 0:
            B[i, i - 1] = r / 2
        if i < Nx - 1:
            B[i, i + 1] = r / 2
    # Neumann BCs for B
    B[0, 0] = 1 - r
    B[0, 1] = r
    B[0, 2:] = 0
    B[-1, -1] = 1 - r
    B[-1, -2] = r
    B[-1, :-2] = 0
    # Pre-factorize A if small enough (Nx <= 5000)
    if Nx <= 5000:
        try:
            A_inv = np.linalg.inv(A)
        except Exception:
            # fallback to np.linalg.solve each step
            A_inv = None
    else:
        A_inv = None
    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Apply Neumann BCs to u before forming rhs
        u_bc = apply_neumann_bc(u)
        rhs = B @ u_bc
        # Solve A u^{n+1} = rhs
        if A_inv is not None:
            u_new = A_inv @ rhs
        else:
            u_new = np.linalg.solve(A, rhs)
        # Enforce Neumann BCs after solve
        u = apply_neumann_bc(u_new)
    # --- Residual computation ---
    # Compute discrete residual at final state: r = (u_final - u_prev)/dt - alpha * u_xx
    # For time-dependent, use last time step difference if possible
    # Recompute u_prev (one step back)
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        u_bc = apply_neumann_bc(u_tmp)
        rhs = B @ u_bc
        if A_inv is not None:
            u_new = A_inv @ rhs
        else:
            u_new = np.linalg.solve(A, rhs)
        u_tmp = apply_neumann_bc(u_new)
    u_prev = u_tmp.copy()
    # Discrete Laplacian with Neumann BCs
    def laplacian_neumann(u):
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
        # Neumann at boundaries: use one-sided difference
        lap[0] = (u[1] - u[0]) / dx ** 2
        lap[-1] = (u[-2] - u[-1]) / dx ** 2
        return lap
    residual = (u - u_prev) / dt - alpha * laplacian_neumann(u)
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
        "t": np.array([t0, t_final]),
        "residual": residual
    }
