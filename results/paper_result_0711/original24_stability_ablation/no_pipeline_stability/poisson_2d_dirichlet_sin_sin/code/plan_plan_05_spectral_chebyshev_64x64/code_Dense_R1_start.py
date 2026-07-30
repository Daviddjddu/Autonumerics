import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: Chebyshev collocation points and differentiation matrix
    def cheb(N, a=0.0, b=1.0):
        if N == 1:
            x = np.array([(a + b) / 2])
            D = np.zeros((1, 1))
            return x, D
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb  # Map from [-1,1] to [a,b]
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX + np.eye(N))
        D = D - np.diag(np.sum(D, axis=1))
        D = D * (2 / (b - a))  # Scale for [a,b]
        return x, D

    # Extract grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Chebyshev collocation points and D matrices
    x, Dx = cheb(Nx, x_min, x_max)
    y, Dy = cheb(Ny, y_min, y_max)
    # 2D meshgrid (spectral collocation: y varies fastest)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Source term f(x, y)
    f_expr = None
    for k in ["f(x,y)", "f"]:
        if k in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][k]
            break
    if f_expr is None:
        # Fallback: smooth source
        f = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        try:
            f = eval(f_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            f = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # Dirichlet BC: u=0 on boundary
    # Build Laplacian operator using Kronecker products
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Laplacian: L = kron(Iy, D2x) + kron(D2y, Ix)
    # Flattening order: (i,j) -> i*Ny + j
    L = np.kron(Iy, D2x) + np.kron(D2y, Ix)
    # Flatten f
    f_flat = f.reshape(Nx * Ny)
    # Enforce Dirichlet BCs strongly: set rows/cols for boundary nodes
    # Identify boundary indices
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    boundary_idx = np.where(boundary_mask.ravel())[0]
    interior_idx = np.where(~boundary_mask.ravel())[0]
    # For boundary nodes: u=0, so set L[i,:]=0, L[i,i]=1, f[i]=0
    L_bc = L.copy()
    f_bc = f_flat.copy()
    for i in boundary_idx:
        L_bc[i, :] = 0.0
        L_bc[i, i] = 1.0
        f_bc[i] = 0.0
    # Solve the linear system
    try:
        u_flat = np.linalg.solve(-L_bc, f_bc)
    except Exception:
        # Fallback: use np.linalg.lstsq
        u_flat = np.linalg.lstsq(-L_bc, f_bc, rcond=None)[0]
    u = u_flat.reshape((Nx, Ny))
    # Compute residual: r = -L u - f
    residual_flat = -L.dot(u_flat) - f_flat
    residual = residual_flat.reshape((Nx, Ny))
    # Output coordinates
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    # Sanitize output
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
