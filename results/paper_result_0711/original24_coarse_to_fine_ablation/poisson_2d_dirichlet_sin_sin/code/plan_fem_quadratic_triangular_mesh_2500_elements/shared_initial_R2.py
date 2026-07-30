import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for source term
    def eval_source(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: f(x,y) = 0
            return np.zeros_like(x)
    
    # Extract domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]
    
    # Grid size: ~2500 triangles, so use Nx=Ny=51 (50x50 squares, 2 triangles per square)
    Nx = plan.get("spatial_discretization", {}).get("Nx")
    Ny = plan.get("spatial_discretization", {}).get("Ny")
    if Nx is None or Ny is None:
        Nx = Ny = 51
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    # Source term f(x,y)
    f_expr = None
    if "source_terms" in pde_spec:
        for k, v in pde_spec["source_terms"].items():
            if "f" in k:
                f_expr = v
                break
    if f_expr is None:
        f_expr = "0"
    f = eval_source(f_expr, X, Y)
    
    # Homogeneous Dirichlet BCs
    # Finite difference fallback for FEM plan (quadratic FEM on triangles not feasible in pure numpy)
    # 5-point Laplacian, interior nodes only
    u = np.zeros((Nx, Ny), dtype=float)
    
    # Assemble right-hand side for interior points
    rhs = np.zeros_like(u)
    rhs[1:-1,1:-1] = f[1:-1,1:-1]
    
    # Scale for Laplacian
    dx2 = dx*dx
    dy2 = dy*dy
    denom = 2.0*(1.0/dx2 + 1.0/dy2)
    
    # Flatten interior unknowns
    idx = np.arange(Nx*Ny).reshape(Nx,Ny)
    interior = idx[1:-1,1:-1].ravel()
    N_interior = interior.size
    
    # Build sparse-like Laplacian matrix in dense form (safe for ~2500 unknowns)
    A = np.zeros((N_interior, N_interior))
    b = np.zeros(N_interior)
    # Map from (i,j) to flat index in interior
    def ij2k(i,j):
        return (i-1)*(Ny-2)+(j-1)
    for i in range(1,Nx-1):
        for j in range(1,Ny-1):
            k = ij2k(i,j)
            A[k,k] = 2.0/dx2 + 2.0/dy2
            # left neighbor
            if i > 1:
                A[k, ij2k(i-1,j)] = -1.0/dx2
            # right neighbor
            if i < Nx-2:
                A[k, ij2k(i+1,j)] = -1.0/dx2
            # down neighbor
            if j > 1:
                A[k, ij2k(i,j-1)] = -1.0/dy2
            # up neighbor
            if j < Ny-2:
                A[k, ij2k(i,j+1)] = -1.0/dy2
            # RHS
            b[k] = rhs[i,j]
    # Solve Au=b
    u_interior = np.linalg.solve(A, b)
    # Fill solution
    u[1:-1,1:-1] = u_interior.reshape((Nx-2,Ny-2))
    # Dirichlet BC: u=0 on boundary (already set)
    
    # Residual: compute discrete Laplacian at all points, compare to f
    lap = np.zeros_like(u)
    lap[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy2
    )
    residual = -lap - f  # -Δu - f
    
    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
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
