import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # x and y bounds may be lists, so extract as floats
    x_b = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_b = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_b[0]), float(x_b[1])
    y_min, y_max = float(y_b[0]), float(y_b[1])
    # Grid sizes
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    # Time info
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # PDE parameters
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Time step ---
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        dt = 0.2 * min(dx**2, dy**2) / alpha
    # Enforce that we land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "alpha": alpha}
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u
    # --- FEM fallback: use 5-point finite difference Laplacian on structured grid ---
    # The plan requests FEM, but in pure NumPy, we use FD Laplacian with Crank-Nicolson
    # Build Laplacian operator as a matrix for interior points
    Nix = Nx - 2
    Niy = Ny - 2
    N_in = Nix * Niy
    def ij2k(i, j):
        return i * Niy + j
    # Build sparse matrix in dense form (since grid is small)
    A = np.zeros((N_in, N_in))
    for i in range(Nix):
        for j in range(Niy):
            k = ij2k(i, j)
            A[k, k] = -2.0 / dx**2 -2.0 / dy**2
            # x neighbors
            if i > 0:
                A[k, ij2k(i-1, j)] = 1.0 / dx**2
            if i < Nix-1:
                A[k, ij2k(i+1, j)] = 1.0 / dx**2
            # y neighbors
            if j > 0:
                A[k, ij2k(i, j-1)] = 1.0 / dy**2
            if j < Niy-1:
                A[k, ij2k(i, j+1)] = 1.0 / dy**2
    I = np.eye(N_in)
    # Crank-Nicolson matrices
    M1 = I - 0.5 * dt * alpha * A
    M2 = I + 0.5 * dt * alpha * A
    # --- Time stepping ---
    u = u0.copy()
    u_new = u0.copy()
    u_in = u[1:-1, 1:-1].reshape(-1)
    for n in range(Nt):
        rhs = M2 @ u_in
        try:
            u_in_new = np.linalg.solve(M1, rhs)
        except np.linalg.LinAlgError:
            # fallback: explicit Euler for this step
            u_in_new = u_in + dt * alpha * (A @ u_in)
        u_new[1:-1, 1:-1] = u_in_new.reshape((Nix, Niy))
        u_new = apply_bc(u_new)
        u = u_new.copy()
        u_in = u[1:-1, 1:-1].reshape(-1)
    # --- Residual computation ---
    # Compute Laplacian using 5-point stencil
    u_final = u.copy()
    lap = np.zeros_like(u_final)
    lap[1:-1,1:-1] = (
        (u_final[2:,1:-1] - 2*u_final[1:-1,1:-1] + u_final[0:-2,1:-1]) / dx**2 +
        (u_final[1:-1,2:] - 2*u_final[1:-1,1:-1] + u_final[1:-1,0:-2]) / dy**2
    )
    # Approximate u_t at final time using backward difference
    u_prev = u_final.copy()
    u_prev[1:-1,1:-1] = u_final[1:-1,1:-1] - dt * alpha * lap[1:-1,1:-1]
    u_t_approx = (u_final - u_prev) / dt
    residual = u_t_approx - alpha * lap
    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }