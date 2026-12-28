import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid sizes from plan
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 101)
    Ny = spatial_disc.get("Ny", 101)
    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # --- Initialize solution array ---
    u = np.zeros((Nx, Ny), dtype=float)
    # --- Apply Dirichlet boundary conditions ---
    # u(x,0) = 0
    u[:, 0] = 0.0
    # u(0,y) = 0
    u[0, :] = 0.0
    # u(1,y) = 0
    u[-1, :] = 0.0
    # u(x,1) = sin(pi*x)
    u[:, -1] = np.sin(np.pi * x)
    # --- Setup for 9-point Laplacian (higher-order FD) ---
    # 9-point Laplacian stencil coefficients (Strikwerda, eqn 2.2.7)
    # For uniform grid, the 9-point Laplacian at (i,j) is:
    # (1/6) * [4*(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) +
    #          (u_{i+1,j+1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i-1,j-1}) -
    #          20*u_{i,j}] / h^2
    # For square grid, h = dx = dy
    h = dx
    # --- Build coefficient matrix and right-hand side ---
    # Only for interior points (excluding boundaries)
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi
    # Map 2D (i,j) to 1D index: idx = (i-1)*Nyi + (j-1)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)
    # Precompute boundary values for b
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx = (i-1)*Nyi + (j-1)
            # Center
            A[idx, idx] = -20.0
            # Direct neighbors
            for di, dj, coeff in [(-1,0,4.0), (1,0,4.0), (0,-1,4.0), (0,1,4.0)]:
                ni, nj = i+di, j+dj
                if 1 <= ni < Nx-1 and 1 <= nj < Ny-1:
                    nidx = (ni-1)*Nyi + (nj-1)
                    A[idx, nidx] += coeff
                else:
                    # Boundary: add to b
                    bval = 0.0
                    if ni == 0 or ni == Nx-1:
                        bval = 0.0
                    elif nj == 0:
                        bval = 0.0
                    elif nj == Ny-1:
                        bval = np.sin(np.pi * x[ni])
                    b[idx] -= coeff * bval
            # Diagonal neighbors
            for di, dj, coeff in [(-1,-1,1.0), (-1,1,1.0), (1,-1,1.0), (1,1,1.0)]:
                ni, nj = i+di, j+dj
                if 1 <= ni < Nx-1 and 1 <= nj < Ny-1:
                    nidx = (ni-1)*Nyi + (nj-1)
                    A[idx, nidx] += coeff
                else:
                    # Boundary: add to b
                    bval = 0.0
                    if ni == 0 or ni == Nx-1:
                        bval = 0.0
                    elif nj == 0:
                        bval = 0.0
                    elif nj == Ny-1:
                        bval = np.sin(np.pi * x[ni])
                    b[idx] -= coeff * bval
    # Scale matrix and rhs
    A /= (6.0 * h**2)
    b /= (6.0 * h**2)
    # --- Solve linear system ---
    # For large N, this can be slow, but Nx=101 -> 99*99=9801 unknowns is feasible
    u_interior = np.linalg.solve(A, b)
    # --- Fill solution array ---
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx = (i-1)*Nyi + (j-1)
            u[i, j] = u_interior[idx]
    # --- Compute residual on full grid ---
    # Use the same 9-point Laplacian stencil
    residual = np.zeros_like(u)
    # Only compute at interior points
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (
                4.0*(u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1]) +
                (u[i+1,j+1] + u[i-1,j+1] + u[i+1,j-1] + u[i-1,j-1]) -
                20.0*u[i,j]
            ) / (6.0 * h**2)
            residual[i, j] = lap
    # Set residual to zero at boundaries (Dirichlet)
    residual[0, :] = 0.0
    residual[-1, :] = 0.0
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0
    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }