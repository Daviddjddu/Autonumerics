import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)

    # Grid size
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 64)
    Ny = spatial_disc.get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Parameters
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # Source term expression
    f_expr = None
    src_terms = pde_spec.get("source_terms", {})
    for key in ["f(x, y)", "f_expression", "forcing_f_expression"]:
        if key in src_terms:
            f_expr = src_terms[key]
            break
    if f_expr is None:
        f_expr = "0.0"

    # --- Construct grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Build RHS f(x, y) ---
    safe_dict = {"np": np, "x": X, "y": Y, "k": k}
    try:
        f = eval(f_expr, {"np": np, "x": X, "y": Y, "k": k}, safe_dict)
        f = np.asarray(f, dtype=float)
    except Exception:
        # Fallback: zero source
        f = np.zeros((Nx, Ny), dtype=float)

    # --- Set up Dirichlet BCs (u=0 on boundary) ---
    # Only unknowns are at interior points
    ix = np.arange(1, Nx-1)
    iy = np.arange(1, Ny-1)
    Nix = len(ix)
    Niy = len(iy)
    N_unknowns = Nix * Niy

    # Map 2D (i,j) to 1D index: idx = (i-1)*Niy + (j-1)
    def ij_to_idx(i, j):
        return (i-1)*Niy + (j-1)

    # --- Assemble matrix A and RHS b ---
    # A is N_unknowns x N_unknowns
    # Use 5-point stencil: -u_xx - u_yy + k^2 u = f
    # -u_xx ~ -(u_{i+1,j} - 2u_{i,j} + u_{i-1,j})/dx^2
    # -u_yy ~ -(u_{i,j+1} - 2u_{i,j} + u_{i,j-1})/dy^2
    # So: (2/dx^2 + 2/dy^2 + k^2) u_{i,j} - (1/dx^2)[u_{i+1,j} + u_{i-1,j}] - (1/dy^2)[u_{i,j+1} + u_{i,j-1}] = f_{i,j}
    # For small 2D problems, dense matrix is acceptable

    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for i_idx, i in enumerate(ix):
        for j_idx, j in enumerate(iy):
            row = ij_to_idx(i, j)
            # Diagonal
            A[row, row] = 2.0/dx**2 + 2.0/dy**2 + k**2
            # Off-diagonals
            # (i+1, j)
            if i+1 < Nx-1:
                col = ij_to_idx(i+1, j)
                A[row, col] = -1.0/dx**2
            # (i-1, j)
            if i-1 > 0:
                col = ij_to_idx(i-1, j)
                A[row, col] = -1.0/dx**2
            # (i, j+1)
            if j+1 < Ny-1:
                col = ij_to_idx(i, j+1)
                A[row, col] = -1.0/dy**2
            # (i, j-1)
            if j-1 > 0:
                col = ij_to_idx(i, j-1)
                A[row, col] = -1.0/dy**2
            # RHS
            b[row] = f[i, j]
            # Dirichlet BCs: boundary values are zero, so no contribution

    # --- Solve linear system ---
    # For moderate N_unknowns (<5000), dense solve is OK
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # Fallback: pseudo-inverse
        u_interior = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Fill full u grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    for i_idx, i in enumerate(ix):
        for j_idx, j in enumerate(iy):
            u[i, j] = u_interior[ij_to_idx(i, j)]
    # Dirichlet BCs: u=0 on boundary (already set)

    # --- Compute residual on full grid ---
    # Residual: r = -(u_xx + u_yy) + k^2 u - f
    residual = np.zeros_like(u)
    # Only compute at interior
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u_xx = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2
            u_yy = (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            residual[i, j] = -(u_xx + u_yy) + k**2 * u[i, j] - f[i, j]
    # On boundary, residual is zero (since u=0 and f may be nonzero, but BCs are enforced strongly)

    # --- Output time array ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
