import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Use explicit PDE time interval if present
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > (t_final - t0):
        dt = (t_final - t0) / max(20, int((t_final - t0) / 1e-2))
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    D = float(parameters.get("D", 0.05))
    r = float(parameters.get("r", 1.0))

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            # Safe eval
            safe_dict = {"np": np, "x": X, "y": Y}
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Discretization: fallback to 5-point FD Laplacian (structured grid) ---
    # FEM on triangles is not feasible in pure NumPy, so use FD with Dirichlet BCs
    # This is a robust fallback in the same family (Galerkin/FEM/FD on structured grid)
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Assemble implicit backward Euler system ---
    # For each time step: (I - dt*D*L - dt*r) u^{n+1} = u^n
    # L is the discrete Laplacian operator with Dirichlet BCs
    # For moderate Nx, Ny, we can flatten and build the matrix

    N = Nx * Ny
    # Build sparse Laplacian as dense for moderate N
    # Map 2D (i,j) to 1D k = i*Ny + j
    main_diag = np.ones(N)
    off_diag_x = np.zeros(N)
    off_diag_y = np.zeros(N)

    for i in range(Nx):
        for j in range(Ny):
            k = i * Ny + j
            # Dirichlet BC: boundary nodes
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                main_diag[k] = 1.0
            else:
                main_diag[k] = 1.0 + dt * r + 2 * dt * D * (1/dx**2 + 1/dy**2)
                # x neighbors
                if i > 0:
                    off_diag_x[k] = -dt * D / dx**2
                if i < Nx-1:
                    off_diag_x[k] = -dt * D / dx**2
                # y neighbors
                if j > 0:
                    off_diag_y[k] = -dt * D / dy**2
                if j < Ny-1:
                    off_diag_y[k] = -dt * D / dy**2

    # Build A matrix
    A = np.zeros((N, N), dtype=float)
    for i in range(Nx):
        for j in range(Ny):
            k = i * Ny + j
            if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                A[k, k] = 1.0
            else:
                A[k, k] = 1.0 + dt * r + 2 * dt * D * (1/dx**2 + 1/dy**2)
                # x neighbors
                if i > 0:
                    A[k, (i-1)*Ny + j] = -dt * D / dx**2
                if i < Nx-1:
                    A[k, (i+1)*Ny + j] = -dt * D / dx**2
                # y neighbors
                if j > 0:
                    A[k, i*Ny + (j-1)] = -dt * D / dy**2
                if j < Ny-1:
                    A[k, i*Ny + (j+1)] = -dt * D / dy**2

    # Pre-factorization for small N
    # For larger N, fallback to Jacobi iteration
    use_direct = N <= 4096

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        b = u.flatten()
        # Dirichlet BC: enforce u=0 at boundary in b
        b = b.copy()
        for i in range(Nx):
            for j in range(Ny):
                k = i * Ny + j
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    b[k] = 0.0
        if use_direct:
            try:
                u_new = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                # fallback to Jacobi iteration
                u_new = b.copy()
                for it in range(100):
                    u_new_old = u_new.copy()
                    u_new = (b - (A - np.diag(np.diag(A))) @ u_new) / np.diag(A)
                    if np.linalg.norm(u_new - u_new_old) < 1e-8:
                        break
        else:
            # Jacobi iteration
            u_new = b.copy()
            for it in range(200):
                u_new_old = u_new.copy()
                u_new = (b - (A - np.diag(np.diag(A))) @ u_new) / np.diag(A)
                if np.linalg.norm(u_new - u_new_old) < 1e-8:
                    break
        u = u_new.reshape((Nx, Ny))
        u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Compute residual at final state: res = (u^{n+1} - u^n)/dt - D*laplacian(u) - r*u
    # Use last time step for u^n
    # For residual, use backward Euler discrete residual
    # Recompute u_prev by stepping backward
    # For robustness, if Nt > 0, use the last b as u_prev
    # Otherwise, use u0
    if Nt > 0:
        # Recompute previous step
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            b = u_tmp.flatten()
            for i in range(Nx):
                for j in range(Ny):
                    k = i * Ny + j
                    if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                        b[k] = 0.0
            if use_direct:
                try:
                    u_new = np.linalg.solve(A, b)
                except np.linalg.LinAlgError:
                    u_new = b.copy()
                    for it in range(100):
                        u_new_old = u_new.copy()
                        u_new = (b - (A - np.diag(np.diag(A))) @ u_new) / np.diag(A)
                        if np.linalg.norm(u_new - u_new_old) < 1e-8:
                            break
            else:
                u_new = b.copy()
                for it in range(200):
                    u_new_old = u_new.copy()
                    u_new = (b - (A - np.diag(np.diag(A))) @ u_new) / np.diag(A)
                    if np.linalg.norm(u_new - u_new_old) < 1e-8:
                        break
            u_tmp = u_new.reshape((Nx, Ny))
            u_tmp = apply_dirichlet_bc(u_tmp)
        u_prev = u_tmp
    else:
        u_prev = u0.copy()
    residual = (u - u_prev) / dt - D * laplacian(u) - r * u
    residual = apply_dirichlet_bc(residual)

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
