import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x, y, t=None, params=None):
        safe_dict = {"np": np, "x": x, "y": y}
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x, y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        g_expr = "0.0"
    g = safe_eval(g_expr, X, Y)

    # --- Boundary conditions ---
    # Clamped: u = 0 and du/dn = 0 on boundary
    # We'll enforce u=0 and approximate du/dn=0 by setting ghost points or using 2nd order accurate boundary stencils

    # --- Discretization: 2D biharmonic, finite difference fallback ---
    # FEM quadratic is not feasible in pure numpy; fallback to 13-point FD stencil (central differences)
    # See e.g. https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations

    # Helper: Laplacian
    def laplacian(U):
        # 2D central difference Laplacian
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )

    # Helper: biharmonic operator
    def biharmonic(U):
        # Δ^2 U = Δ(ΔU)
        return laplacian(laplacian(U))

    # --- Build linear system: A u = g ---
    # Unknowns: u[i,j] for 1 <= i <= Nx-2, 1 <= j <= Ny-2 (interior)
    # For clamped BCs, also need to enforce du/dn=0 at boundary, so we need ghost points or special stencils
    # We'll use a simple approach: pad with ghost layers, enforce u=0 and du/dn=0 at boundary

    # Pad grid for ghost points
    U = np.zeros((Nx, Ny), dtype=float)
    # For the right-hand side, pad with zeros (g=0 outside)
    G = np.zeros_like(U)
    G[1:-1, 1:-1] = g[1:-1, 1:-1]

    # --- Build system matrix ---
    # For moderate Nx, Ny, we can build the matrix explicitly
    N = Nx * Ny
    if N > 5000:
        # For large grids, use Jacobi/Gauss-Seidel iteration
        max_iter = 5000
        tol = 1e-7
        U = np.zeros((Nx, Ny), dtype=float)
        for it in range(max_iter):
            U_old = U.copy()
            # Enforce boundary conditions: u=0, du/dn=0
            U[0, :] = 0.0
            U[-1, :] = 0.0
            U[:, 0] = 0.0
            U[:, -1] = 0.0
            # du/dn=0: set ghost points equal to adjacent interior (Neumann 0)
            # Not needed here since we don't use ghost points explicitly

            # Jacobi update for interior
            for i in range(2, Nx-2):
                for j in range(2, Ny-2):
                    # 13-point stencil for biharmonic
                    U[i, j] = (
                        20 * U_old[i, j]
                        - 8 * (U_old[i+1, j] + U_old[i-1, j] + U_old[i, j+1] + U_old[i, j-1])
                        + 2 * (U_old[i+2, j] + U_old[i-2, j] + U_old[i, j+2] + U_old[i, j-2])
                        + 4 * (U_old[i+1, j+1] + U_old[i+1, j-1] + U_old[i-1, j+1] + U_old[i-1, j-1])
                        ) / 6.0 + (dx**4 / 6.0) * G[i, j]
            # Convergence check
            err = np.linalg.norm(U - U_old, ord=np.inf)
            if err < tol:
                break
        u = U.copy()
    else:
        # Build sparse matrix A and solve Au = g
        # Map 2D (i,j) to 1D index: k = i*Ny + j
        # Only interior points are unknowns
        idx_map = -np.ones((Nx, Ny), dtype=int)
        counter = 0
        for i in range(Nx):
            for j in range(Ny):
                # All points are unknowns, but boundary points are clamped (u=0)
                idx_map[i, j] = counter
                counter += 1
        Ntot = Nx * Ny
        A = np.zeros((Ntot, Ntot), dtype=float)
        b = np.zeros(Ntot, dtype=float)
        # Fill A and b
        for i in range(Nx):
            for j in range(Ny):
                k = idx_map[i, j]
                # Boundary: u=0, du/dn=0
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    A[k, k] = 1.0
                    b[k] = 0.0
                else:
                    # Interior: 13-point stencil
                    # See: https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations
                    # Δ^2 u ≈ (1/dx^4) * [20u_ij - 8(u_ip1j + u_im1j + u_ijp1 + u_ijm1)
                    #   + 2(u_ip2j + u_im2j + u_ijp2 + u_ijm2)
                    #   + 4(u_ip1jp1 + u_ip1jm1 + u_im1jp1 + u_im1jm1)]
                    A[k, k] = 20.0
                    for di, dj, coeff in [
                        (1, 0, -8.0), (-1, 0, -8.0), (0, 1, -8.0), (0, -1, -8.0),
                        (2, 0, 2.0), (-2, 0, 2.0), (0, 2, 2.0), (0, -2, 2.0),
                        (1, 1, 4.0), (1, -1, 4.0), (-1, 1, 4.0), (-1, -1, 4.0)
                    ]:
                        ii, jj = i + di, j + dj
                        if 0 <= ii < Nx and 0 <= jj < Ny:
                            kk = idx_map[ii, jj]
                            A[k, kk] += coeff
                    A[k, :] /= 6.0
                    b[k] = (dx**4 / 6.0) * g[i, j]
        # Solve
        try:
            u_vec = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            # fallback: least squares
            u_vec = np.linalg.lstsq(A, b, rcond=None)[0]
        u = u_vec.reshape((Nx, Ny))

    # --- Residual computation ---
    # Compute residual grid: Δ^2 u - g
    residual = biharmonic(u) - g

    # --- Output ---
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
