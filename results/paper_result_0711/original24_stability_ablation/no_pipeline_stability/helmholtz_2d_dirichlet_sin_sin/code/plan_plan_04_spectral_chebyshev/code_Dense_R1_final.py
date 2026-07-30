import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def chebyshev_points_and_D(N, a, b):
        # Chebyshev points on [-1,1]
        x_cheb = np.cos(np.pi * np.arange(N) / (N - 1))
        # Map to [a,b]
        x_phys = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        # Chebyshev differentiation matrix (Trefethen, Spectral Methods in MATLAB)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Scale for [a,b]
        D = 2.0 / (b - a) * D
        return x_phys, D

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64
    # Parameters
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)
    # Source term expression
    f_expr = None
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0.0"
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # --- Chebyshev grid and differentiation matrices ---
    x, Dx = chebyshev_points_and_D(Nx, x_min, x_max)
    y, Dy = chebyshev_points_and_D(Ny, y_min, y_max)
    # 2D meshgrid (x: shape (Nx,), y: shape (Ny,))
    X, Y = np.meshgrid(x, y, indexing='ij')  # X[i,j], Y[i,j]
    # --- Build Laplacian operator ---
    # 2D Laplacian: L = - (D2x kron I + I kron D2y)
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    # Kronecker sum for Laplacian
    L = -np.kron(D2x, Iy) - np.kron(Ix, D2y)
    # Add k^2 * I
    L += (k ** 2) * np.eye(Nx * Ny)
    # --- Dirichlet BCs: enforce u=0 at boundary nodes ---
    # Find boundary indices (i=0,Nx-1 or j=0,Ny-1)
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    boundary_idx = np.where(boundary_mask.ravel())[0]
    interior_mask = ~boundary_mask
    interior_idx = np.where(interior_mask.ravel())[0]
    # --- Assemble RHS (source term) ---
    # Evaluate f(x,y) at grid points
    safe_dict = {"np": np, "x": X, "y": Y, "k": k}
    try:
        f_grid = eval(f_expr, {"np": np, "x": X, "y": Y, "k": k})
        f_grid = np.asarray(f_grid, dtype=float)
    except Exception:
        # Fallback: zero source
        f_grid = np.zeros_like(X)
    # Flatten for linear system
    f_vec = f_grid.ravel()
    # --- Apply Dirichlet BCs strongly ---
    # For boundary nodes: u=0, so set corresponding rows in L to identity, RHS to 0
    L_bc = L.copy()
    f_bc = f_vec.copy()
    for idx in boundary_idx:
        L_bc[idx, :] = 0.0
        L_bc[idx, idx] = 1.0
        f_bc[idx] = 0.0
    # --- Solve linear system ---
    try:
        u_vec = np.linalg.solve(L_bc, f_bc)
    except Exception:
        # Fallback: use least-squares if singular
        u_vec = np.linalg.lstsq(L_bc, f_bc, rcond=None)[0]
    u = u_vec.reshape((Nx, Ny))
    # --- Residual computation ---
    # Compute discrete residual: r = -Δu + k^2 u - f
    # Δu = D2x u + u D2y^T
    # D2x: (Nx,Nx), D2y: (Ny,Ny), u: (Nx,Ny)
    lap_u = np.dot(D2x, u) + np.dot(u, D2y.T)
    residual = -lap_u + (k ** 2) * u - f_grid
    # --- Output arrays and coordinates ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    # --- Sanitize output ---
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
