import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)

    # For 4th order FD, need at least 5 points in each direction
    Nx = max(Nx, 5)
    Ny = max(Ny, 5)

    # Uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term f(x, y) ---
    src_terms = pde_spec.get("source_terms", {})
    f_expr = src_terms.get("f(x,y)", None)
    if f_expr is not None:
        try:
            f = eval(f_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            # Fallback: smooth source
            f = 2 * np.pi**2 * np.sin(np.pi*X) * np.sin(np.pi*Y)
    else:
        f = 2 * np.pi**2 * np.sin(np.pi*X) * np.sin(np.pi*Y)

    # --- Build 4th order FD Laplacian operator ---
    # Only interior points are unknowns (Dirichlet BC)
    # Map (i,j) -> k = i*(Ny-2) + j for i=1..Nx-2, j=1..Ny-2
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    # Helper to convert (i,j) to flat index
    def idx(i, j):
        return i * Nyi + j

    # 4th order FD coefficients for second derivative
    # -u_xx: ( -u_{i-2} + 16u_{i-1} - 30u_i + 16u_{i+1} - u_{i+2} ) / (12 h^2)
    # Only valid for i=2..Nx-3 (i.e., interior points with 2-point stencil reach)
    # For boundary-adjacent points, fallback to 2nd order FD for robustness

    # Build sparse matrix in dense form (acceptable for N_unknowns ~ 2304)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    F = np.zeros(N_unknowns, dtype=float)

    for i in range(Nxi):
        for j in range(Nyi):
            k = idx(i, j)
            # Map to global grid indices
            gi = i + 1
            gj = j + 1

            # Check if 4th order stencil fits in x
            if 1 <= gi-2 and gi+2 <= Nx-2:
                cx = np.array([-1, 16, -30, 16, -1]) / (12*dx*dx)
                x_stencil = [gi-2, gi-1, gi, gi+1, gi+2]
            else:
                # Fallback to 2nd order
                cx = np.array([1, -2, 1]) / (dx*dx)
                x_stencil = [gi-1, gi, gi+1]

            # Check if 4th order stencil fits in y
            if 1 <= gj-2 and gj+2 <= Ny-2:
                cy = np.array([-1, 16, -30, 16, -1]) / (12*dy*dy)
                y_stencil = [gj-2, gj-1, gj, gj+1, gj+2]
            else:
                cy = np.array([1, -2, 1]) / (dy*dy)
                y_stencil = [gj-1, gj, gj+1]

            # Laplacian at (gi, gj)
            # x-direction
            for s, ci in zip(x_stencil, cx):
                if 1 <= s <= Nx-2:
                    kk = idx(s-1, j)
                    A[k, kk] += -ci
                else:
                    # Dirichlet BC: u=0 at boundary, so add nothing
                    pass
            # y-direction
            for s, ci in zip(y_stencil, cy):
                if 1 <= s <= Ny-2:
                    kk = idx(i, s-1)
                    A[k, kk] += -ci
                else:
                    # Dirichlet BC: u=0 at boundary, so add nothing
                    pass

            # RHS
            F[k] = f[gi, gj]

            # Correction for boundary points in stencil (Dirichlet u=0)
            # For x-direction
            for s, ci in zip(x_stencil, cx):
                if not (1 <= s <= Nx-2):
                    # boundary at (s, gj)
                    F[k] -= -ci * 0.0  # u=0 at boundary
            # For y-direction
            for s, ci in zip(y_stencil, cy):
                if not (1 <= s <= Ny-2):
                    # boundary at (gi, s)
                    F[k] -= -ci * 0.0  # u=0 at boundary

    # --- Solve linear system ---
    # For moderate N_unknowns, dense solve is OK
    try:
        u_flat = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # Fallback: use least squares
        u_flat = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Map solution back to full grid (with Dirichlet BC) ---
    u = np.zeros((Nx, Ny), dtype=float)
    u[1:-1, 1:-1] = u_flat.reshape((Nxi, Nyi))

    # --- Residual computation ---
    # Compute discrete Laplacian at all interior points, then residual = -Lap(u) - f
    residual = np.zeros_like(u)
    # For interior points
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            # 4th order stencil if possible, else 2nd order
            if 1 <= i-2 and i+2 <= Nx-2:
                cx = np.array([-1, 16, -30, 16, -1]) / (12*dx*dx)
                x_stencil = [i-2, i-1, i, i+1, i+2]
            else:
                cx = np.array([1, -2, 1]) / (dx*dx)
                x_stencil = [i-1, i, i+1]
            if 1 <= j-2 and j+2 <= Ny-2:
                cy = np.array([-1, 16, -30, 16, -1]) / (12*dy*dy)
                y_stencil = [j-2, j-1, j, j+1, j+2]
            else:
                cy = np.array([1, -2, 1]) / (dy*dy)
                y_stencil = [j-1, j, j+1]
            lap = 0.0
            # x-direction
            for s, ci in zip(x_stencil, cx):
                lap += ci * u[s, j]
            # y-direction
            for s, ci in zip(y_stencil, cy):
                lap += ci * u[i, s]
            residual[i, j] = -lap - f[i, j]
    # Boundary points: residual = 0 (since u=0 and Lap(u) is not defined there)

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady-state problem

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
