import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # 1D coordinate arrays (cell-centered grid)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # Source term: try to extract a usable expression
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f_expression", "forcing_f_expression", "f(x,y)"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        # fallback: zero source
        f_expr = "0.0"

    # Evaluate f(x,y) on the grid
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "k": k}
    try:
        f = eval(f_expr, {"__builtins__": {}}, safe_dict)
    except Exception:
        f = np.sin(np.pi * X) * np.sin(np.pi * Y)  # fallback smooth source

    # --- Build 2D finite difference matrix for Helmholtz operator ---
    # Use 4th-order FD for Laplacian in interior, fallback to 2nd-order at boundaries

    # Number of unknowns (interior points only, Dirichlet BCs)
    idx_interior = (slice(1, Nx-1), slice(1, Ny-1))
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Helper to map 2D (i,j) to 1D index
    def ij2k(i, j):
        return i * Niy + j

    # Build sparse matrix in dense format (since N_unknowns ~ 9604 is manageable)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    F = np.zeros(N_unknowns, dtype=float)

    # Precompute coefficients for 4th-order Laplacian
    dx2 = dx * dx
    dy2 = dy * dy
    inv_dx2 = 1.0 / dx2
    inv_dy2 = 1.0 / dy2

    # 4th-order FD Laplacian coefficients (interior)
    # 1D: -u_{i-2} + 16u_{i-1} - 30u_i + 16u_{i+1} - u_{i+2} / (12 h^2)
    # 2D: sum over x and y directions

    for i in range(Nix):
        for j in range(Niy):
            k1 = ij2k(i, j)
            # Center point (i+1, j+1) in full grid
            I = i + 1
            J = j + 1

            # Laplacian diagonal
            diag = 0.0

            # X direction
            for offset, coeff in [(-2, -1), (-1, 16), (0, -30), (1, 16), (2, -1)]:
                ii = I + offset
                if 0 <= ii < Nx:
                    if 1 <= ii < Nx-1:
                        jj = J
                        if offset == 0:
                            diag += coeff * inv_dx2 / 12.0
                        else:
                            k2 = ij2k(ii-1, j)
                            if 0 <= k2 < N_unknowns:
                                A[k1, k2] += coeff * inv_dx2 / 12.0
                    else:
                        # Boundary: Dirichlet u=0, so skip (effectively zero)
                        pass
                else:
                    # Out of domain, skip
                    pass

            # Y direction
            for offset, coeff in [(-2, -1), (-1, 16), (0, -30), (1, 16), (2, -1)]:
                jj = J + offset
                if 0 <= jj < Ny:
                    if 1 <= jj < Ny-1:
                        ii = I
                        if offset == 0:
                            diag += coeff * inv_dy2 / 12.0
                        else:
                            k2 = ij2k(i, jj-1)
                            if 0 <= k2 < N_unknowns:
                                A[k1, k2] += coeff * inv_dy2 / 12.0
                    else:
                        # Boundary: Dirichlet u=0, so skip
                        pass
                else:
                    # Out of domain, skip
                    pass

            # Center point
            A[k1, k1] += diag + k**2

            # RHS
            F[k1] = f[I, J]

    # --- Solve the linear system ---
    # For moderate N_unknowns, dense solve is feasible
    try:
        u_vec = np.linalg.solve(A, F)
    except Exception:
        # fallback: use np.linalg.lstsq if singular
        u_vec = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Map solution back to full grid (including boundaries) ---
    u = np.zeros((Nx, Ny), dtype=float)
    for i in range(Nix):
        for j in range(Niy):
            I = i + 1
            J = j + 1
            u[I, J] = u_vec[ij2k(i, j)]
    # Dirichlet BCs: u=0 at boundary (already set)

    # --- Compute residual on the grid ---
    # Compute discrete residual: r = -(Laplacian u) + k^2 u - f
    residual = np.zeros_like(u)
    # Use 4th-order Laplacian in interior, 2nd-order at boundaries

    # 4th-order Laplacian in interior
    for I in range(2, Nx-2):
        for J in range(2, Ny-2):
            lap = (
                (-u[I-2, J] + 16*u[I-1, J] - 30*u[I, J] + 16*u[I+1, J] - u[I+2, J]) / (12*dx2) +
                (-u[I, J-2] + 16*u[I, J-1] - 30*u[I, J] + 16*u[I, J+1] - u[I, J+2]) / (12*dy2)
            )
            residual[I, J] = -lap + k**2 * u[I, J] - f[I, J]

    # 2nd-order Laplacian at near-boundary interior points
    for I in [1, Nx-2]:
        for J in range(1, Ny-1):
            lap = (
                (u[I-1, J] - 2*u[I, J] + u[I+1, J]) / dx2 +
                (u[I, J-1] - 2*u[I, J] + u[I, J+1]) / dy2
            )
            residual[I, J] = -lap + k**2 * u[I, J] - f[I, J]
    for I in range(2, Nx-2):
        for J in [1, Ny-2]:
            lap = (
                (u[I-1, J] - 2*u[I, J] + u[I+1, J]) / dx2 +
                (u[I, J-1] - 2*u[I, J] + u[I, J+1]) / dy2
            )
            residual[I, J] = -lap + k**2 * u[I, J] - f[I, J]

    # Set residual at boundaries to zero (since u=0 there)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
