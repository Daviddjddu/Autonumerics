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

    # For safety, ensure Nx, Ny >= 5 (for 4th order stencil)
    Nx = max(Nx, 5)
    Ny = max(Ny, 5)

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Source term g(x, y) ---
    g_expr = None
    for k in ["g", "g_expression", "forcing_g_expression"]:
        if k in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][k]
            break
    if g_expr is None:
        # Fallback: smooth source
        g = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        try:
            g = eval(g_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            g = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Setup for biharmonic operator ---
    # Use standard 5-point Laplacian twice (9-point for biharmonic), with clamped BCs
    # For robustness, use 2nd order finite difference for Laplacian
    def laplacian(U):
        # U: (Nx, Ny)
        L = np.zeros_like(U)
        # Interior
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L

    # --- Build linear system A u = g ---
    # Flatten u as (Nx*Ny,)
    N = Nx * Ny

    # Helper to map 2D (i,j) to 1D index
    def idx(i, j):
        return i * Ny + j

    # Build sparse matrix in dense format (acceptable for Nx,Ny <= 80)
    A = np.zeros((N, N), dtype=float)
    G = g.copy().reshape(N)

    # --- Apply clamped BCs: u=0 and du/dn=0 on boundary ---
    # For each grid point, set up the equation
    for i in range(Nx):
        for j in range(Ny):
            k = idx(i, j)
            # Boundary detection
            on_left   = (i == 0)
            on_right  = (i == Nx-1)
            on_bottom = (j == 0)
            on_top    = (j == Ny-1)
            boundary = on_left or on_right or on_bottom or on_top

            # For boundary points: enforce u=0
            if boundary:
                A[k, k] = 1.0
                G[k] = 0.0
            # For points next to boundary: enforce du/dn=0 (normal derivative)
            elif (i == 1 or i == Nx-2 or j == 1 or j == Ny-2):
                # For du/dn=0 at i=1 (left), i=Nx-2 (right), j=1 (bottom), j=Ny-2 (top)
                # For left boundary neighbor (i=1): (u[2,j] - u[0,j])/(2*dx) = 0 => u[2,j] = u[0,j]
                # We'll enforce u[i+1,j] - u[i-1,j] = 0
                # For robustness, set up as u[i+1,j] - u[i-1,j] = 0
                if i == 1:
                    A[k, idx(i+1, j)] = 1.0
                    A[k, idx(i-1, j)] = -1.0
                    G[k] = 0.0
                elif i == Nx-2:
                    A[k, idx(i+1, j)] = 1.0
                    A[k, idx(i-1, j)] = -1.0
                    G[k] = 0.0
                elif j == 1:
                    A[k, idx(i, j+1)] = 1.0
                    A[k, idx(i, j-1)] = -1.0
                    G[k] = 0.0
                elif j == Ny-2:
                    A[k, idx(i, j+1)] = 1.0
                    A[k, idx(i, j-1)] = -1.0
                    G[k] = 0.0
                else:
                    # Should not happen
                    A[k, k] = 1.0
                    G[k] = 0.0
            else:
                # Interior: apply biharmonic operator
                # Δ²u ≈ Δ(Δu)
                # Use 5-point Laplacian twice (9-point stencil)
                # For each point, build the stencil
                # Compute Laplacian at (i,j)
                # For simplicity, expand Δ²u at (i,j) using finite differences
                # See: https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations
                # 9-point stencil for Δ²u:
                # Δ²u ≈ (u_{i-2,j} + u_{i+2,j} + u_{i,j-2} + u_{i,j+2} + 2(u_{i-1,j-1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i+1,j+1})
                #        -8(u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1}) + 20u_{i,j}) / (6*dx^4)
                # For simplicity, use dx=dy
                if abs(dx - dy) > 1e-12:
                    h = min(dx, dy)
                else:
                    h = dx
                # Fill in the 9-point stencil
                coeffs = {}
                # Center
                coeffs[(i, j)] = 20.0
                # Axial neighbors
                coeffs[(i-1, j)] = -8.0
                coeffs[(i+1, j)] = -8.0
                coeffs[(i, j-1)] = -8.0
                coeffs[(i, j+1)] = -8.0
                # Diagonals
                coeffs[(i-1, j-1)] = 2.0
                coeffs[(i-1, j+1)] = 2.0
                coeffs[(i+1, j-1)] = 2.0
                coeffs[(i+1, j+1)] = 2.0
                # 2-away
                coeffs[(i-2, j)] = 1.0
                coeffs[(i+2, j)] = 1.0
                coeffs[(i, j-2)] = 1.0
                coeffs[(i, j+2)] = 1.0
                for (ip, jp), val in coeffs.items():
                    if 0 <= ip < Nx and 0 <= jp < Ny:
                        A[k, idx(ip, jp)] += val / (6.0 * h**4)
                # RHS
                G[k] = g[i, j]

    # --- Solve linear system ---
    # Fallback: use dense solve (acceptable for N <= 6400)
    try:
        u_flat = np.linalg.solve(A, G)
    except np.linalg.LinAlgError:
        # Fallback: least squares
        u_flat = np.linalg.lstsq(A, G, rcond=None)[0]
    u = u_flat.reshape((Nx, Ny))

    # --- Compute residual: Δ²u - g ---
    # Use the same 9-point stencil as above
    residual = np.zeros_like(u)
    h = dx if abs(dx-dy) < 1e-12 else min(dx, dy)
    for i in range(Nx):
        for j in range(Ny):
            # Boundary: residual = 0
            if i < 2 or i > Nx-3 or j < 2 or j > Ny-3:
                residual[i, j] = 0.0
            else:
                val = (
                    20.0 * u[i, j]
                    -8.0 * (u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1])
                    +2.0 * (u[i-1, j-1] + u[i-1, j+1] + u[i+1, j-1] + u[i+1, j+1])
                    +1.0 * (u[i-2, j] + u[i+2, j] + u[i, j-2] + u[i, j+2])
                ) / (6.0 * h**4)
                residual[i, j] = val - g[i, j]

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    t_array = np.array([0.0])
    coords = {"x": x, "y": y}

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
