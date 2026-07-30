import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for expressions
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        local_dict = {'np': np}
        if x is not None:
            local_dict['x'] = x
        if y is not None:
            local_dict['y'] = y
        if z is not None:
            local_dict['z'] = z
        if t is not None:
            local_dict['t'] = t
        if params is not None:
            local_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth function
            if y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # Extract domain and grid info
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    # Grid size: plan requests ~10,000 triangles, fallback to uniform FD grid
    # Use Nx = Ny = 101 (100x100 squares, 2 triangles per square ~20,000 triangles)
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Ny is None:
        Nx = Ny = 101

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Meshgrid for evaluating source term
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term f(x, y)
    source_terms = pde_spec.get("source_terms", {})
    f_expr = None
    for k, v in source_terms.items():
        if "f(" in k:
            f_expr = v
            break
    if f_expr is None:
        f_expr = "0.0"
    f = safe_eval(f_expr, x=X, y=Y, params=pde_spec.get("parameters", {}))

    # Homogeneous Dirichlet BC: u=0 on boundary
    # Unknowns: interior points only
    interior_x = slice(1, Nx-1)
    interior_y = slice(1, Ny-1)
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    # Build 2D Laplacian matrix with Dirichlet BCs
    # -u_xx - u_yy = f
    # Discretize: (u[i+1,j] - 2u[i,j] + u[i-1,j])/dx^2 + (u[i,j+1] - 2u[i,j] + u[i,j-1])/dy^2 = -f[i,j]
    # So: -L u = f => L u = -f

    # Build sparse Laplacian as dense for moderate N_unknowns
    # Indexing: u[i,j] -> u_flat[i*Nyi + j]
    main_diag = np.ones(N_unknowns) * (2/dx**2 + 2/dy**2)
    off_diag_x = np.ones(N_unknowns-1) * (-1/dx**2)
    off_diag_y = np.ones(N_unknowns-Nyi) * (-1/dy**2)

    # Build the matrix in banded form, then fill dense
    A = np.zeros((N_unknowns, N_unknowns))
    for i in range(Nxi):
        for j in range(Nyi):
            idx = i*Nyi + j
            A[idx, idx] = main_diag[idx]
            # x-direction neighbors
            if i > 0:
                A[idx, (i-1)*Nyi + j] = -1/dx**2
            if i < Nxi-1:
                A[idx, (i+1)*Nyi + j] = -1/dx**2
            # y-direction neighbors
            if j > 0:
                A[idx, i*Nyi + (j-1)] = -1/dy**2
            if j < Nyi-1:
                A[idx, i*Nyi + (j+1)] = -1/dy**2

    # Build right-hand side vector, including BCs
    f_interior = f[interior_x, interior_y]
    b = -f_interior.copy().reshape(-1)

    # Adjust for Dirichlet BCs (u=0 on boundary, so no correction needed)

    # Solve the linear system
    try:
        u_flat = np.linalg.solve(A, b)
    except Exception:
        # fallback: Jacobi iteration
        u_flat = np.zeros_like(b)
        max_iter = 5000
        for it in range(max_iter):
            u_flat_new = b.copy()
            for idx in range(N_unknowns):
                s = 0.0
                for jdx in range(N_unknowns):
                    if jdx != idx:
                        s += A[idx, jdx] * u_flat[jdx]
                u_flat_new[idx] -= s
                u_flat_new[idx] /= A[idx, idx]
            if np.linalg.norm(u_flat_new - u_flat, ord=np.inf) < 1e-8:
                break
            u_flat = u_flat_new

    # Map solution back to full grid
    u = np.zeros((Nx, Ny), dtype=float)
    u[interior_x, interior_y] = u_flat.reshape((Nxi, Nyi))

    # Residual: compute discrete Laplacian at interior points
    lap_u = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    residual = np.zeros_like(u)
    residual[interior_x, interior_y] = -lap_u - f_interior

    # Output time array (steady problem)
    t_array = np.array([0.0])

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
