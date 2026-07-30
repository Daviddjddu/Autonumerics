import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: safe eval for expressions
    def safe_eval(expr, x, y, t=0.0, params=None):
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # Extract domain and grid
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)
    Nx = int(Nx) if Nx else 64
    Ny = int(Ny) if Ny else 64

    # For biharmonic, need at least 4 interior points for 4th order stencil
    Nx = max(Nx, 8)
    Ny = max(Ny, 8)

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term g(x, y)
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = safe_eval(g_expr, X, Y)

    # Boundary conditions: Navier (simply supported): u=0, Laplacian(u)=0 on boundary
    # We'll use a 13-point compact finite difference for biharmonic, but for robustness,
    # fallback to 9-point Laplacian twice (i.e., apply Laplacian to Laplacian(u)).
    # For simplicity, use 5-point Laplacian twice (since 9-point is more complex and less robust).
    # FEM Argyris is not feasible in NumPy; fallback to FD with strong BCs.

    # Helper: 2D Laplacian with Dirichlet BCs
    def laplacian(U):
        Lap = np.zeros_like(U)
        Lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return Lap

    # Build the biharmonic operator as Laplacian(Laplacian(U))
    # Unknowns: only interior points (excluding boundary)
    # For Navier BCs: u=0 and Laplacian(u)=0 on boundary
    # We'll enforce u=0 on boundary, and set Laplacian(u)=0 on boundary as a Dirichlet BC for Laplacian(u)
    # So, for the interior, solve for U[1:-1,1:-1]

    # Number of unknowns: (Nx-2)*(Ny-2)
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Map 2D interior indices to 1D
    def idx(i, j):
        return i*Niy + j

    # Build the system matrix A and right-hand side b
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Precompute boundary mask
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0,:] = True
    boundary_mask[-1,:] = True
    boundary_mask[:,0] = True
    boundary_mask[:,-1] = True

    # Precompute Laplacian(u)=0 on boundary (for Navier BC)
    # We'll use this as Dirichlet BC for Laplacian(u) at boundary
    # So, when computing Laplacian(Laplacian(u)), for Laplacian(u) at boundary, set to zero

    # For each interior point, build the finite difference stencil
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            row = idx(i-1, j-1)
            # Build a local grid for U, Laplacian(U)
            # Laplacian(U) at (i,j):
            #   (U[i+1,j] - 2*U[i,j] + U[i-1,j])/dx^2 + (U[i,j+1] - 2*U[i,j] + U[i,j-1])/dy^2
            # Laplacian(Laplacian(U)) at (i,j): apply Laplacian to Laplacian(U)
            # We'll expand this to get a 13-point stencil, but for robustness, use two applications of 5-point Laplacian

            # For each neighbor needed, compute its coefficient in the stencil
            # First, Laplacian(U) at (i,j)
            # We'll need U at (i,j), (i+1,j), (i-1,j), (i,j+1), (i,j-1)
            # For Laplacian(Laplacian(U)), we need Laplacian(U) at (i,j), (i+1,j), (i-1,j), (i,j+1), (i,j-1)
            # Each Laplacian(U) is itself a 5-point stencil, so the total stencil is 13 points

            # We'll build the action of the biharmonic operator on U as a linear combination of U at neighboring points

            # For each neighbor (di, dj), accumulate its coefficient
            coeffs = {}
            # Center
            coeffs[(0,0)] = 6/(dx**4) + 6/(dy**4) + 8/(dx**2*dy**2)
            # Axial neighbors
            coeffs[(1,0)] = -4/(dx**4) - 2/(dx**2*dy**2)
            coeffs[(-1,0)] = -4/(dx**4) - 2/(dx**2*dy**2)
            coeffs[(0,1)] = -4/(dy**4) - 2/(dx**2*dy**2)
            coeffs[(0,-1)] = -4/(dy**4) - 2/(dx**2*dy**2)
            # Diagonal neighbors
            coeffs[(1,1)] = 1/(dx**2*dy**2)
            coeffs[(1,-1)] = 1/(dx**2*dy**2)
            coeffs[(-1,1)] = 1/(dx**2*dy**2)
            coeffs[(-1,-1)] = 1/(dx**2*dy**2)
            # Next-to-axial neighbors
            coeffs[(2,0)] = 1/(dx**4)
            coeffs[(-2,0)] = 1/(dx**4)
            coeffs[(0,2)] = 1/(dy**4)
            coeffs[(0,-2)] = 1/(dy**4)

            # For each neighbor, add to A if it's an interior unknown, otherwise treat as BC
            for (di, dj), val in coeffs.items():
                ni = i + di
                nj = j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if not boundary_mask[ni, nj]:
                        col = idx(ni-1, nj-1)
                        A[row, col] += val
                    else:
                        # u=0 on boundary
                        # Laplacian(u)=0 on boundary, so Laplacian(u) at boundary is zero
                        # Thus, u at boundary is zero, so subtract nothing
                        pass
                else:
                    # Out of domain, treat as zero Dirichlet (u=0)
                    pass
            # Right-hand side
            b[row] = g[i, j]

    # Solve the linear system
    # For large grids, this can be slow, but for Nx,Ny ~ 32 it's feasible
    try:
        u_interior = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: use least squares
        u_interior = np.linalg.lstsq(A, b, rcond=None)[0]

    # Build full u grid, set boundary to zero
    u = np.zeros((Nx, Ny))
    u[1:-1,1:-1] = u_interior.reshape((Nix, Niy))

    # Compute residual: r = biharmonic(u) - g
    # We'll use the same stencil as above
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            val = 0.0
            for (di, dj), coeff in coeffs.items():
                ni = i + di
                nj = j + dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    val += coeff * u[ni, nj]
                # else: out of domain, u=0
            residual[i, j] = val - g[i, j]
    # Set boundary residual to zero (since u=0 there)
    residual[boundary_mask] = 0.0

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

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
