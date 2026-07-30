import numpy as np

def solve_pde(pde_spec, plan):
    # Domain and grid
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    Nx = 41  # grid points in x
    Ny = 41  # grid points in y
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term
    g = (2 * np.pi ** 2) ** 2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

    # Unknowns: only interior points
    idx = np.arange(1, Nx-1)
    idy = np.arange(1, Ny-1)
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    # Helper to map 2D (i,j) to 1D index
    def ij2k(i, j):
        return (i-1)*Niy + (j-1)

    # Build the sparse matrix A and right-hand side b
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Finite difference coefficients for 2D biharmonic operator
    # Central 13-point stencil for biharmonic operator
    # We'll use standard 5-point Laplacian twice (Δ^2 u = Δ(Δu))
    # For boundary, enforce u=0 and Δu=0 (Navier BCs)

    # Precompute Laplacian stencil
    lap_stencil = np.zeros((3,3))
    lap_stencil[1,1] = -2/(dx*dx) -2/(dy*dy)
    lap_stencil[0,1] = lap_stencil[2,1] = 1/(dx*dx)
    lap_stencil[1,0] = lap_stencil[1,2] = 1/(dy*dy)

    # For each interior point
    for i in idx:
        for j in idy:
            k = ij2k(i, j)
            # Build Δ^2 u at (i,j) using 13-point stencil
            # We'll apply Laplacian to Laplacian
            # First, build a 5-point Laplacian at (i,j)
            lap_u = {}
            for di in [-1,0,1]:
                for dj in [-1,0,1]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        lap_u[(di,dj)] = lap_stencil[di+1,dj+1]
            # Now, apply Laplacian again to lap_u
            # This results in a 13-point stencil for Δ^2 u
            # We'll fill the matrix row for k
            for di in [-2,-1,0,1,2]:
                for dj in [-2,-1,0,1,2]:
                    ni, nj = i+di, j+dj
                    if 1 <= ni < Nx-1 and 1 <= nj < Ny-1:
                        # Compute coefficient for u[ni,nj]
                        coeff = 0.0
                        # Sum over Laplacian stencil
                        for si in [-1,0,1]:
                            for sj in [-1,0,1]:
                                mi, mj = ni-si, nj-sj
                                if (si,sj) in lap_u and (1 <= mi < Nx-1) and (1 <= mj < Ny-1):
                                    coeff += lap_u[(si,sj)] * lap_stencil[si+1,sj+1]
                        if abs(coeff) > 1e-14:
                            kk = ij2k(ni, nj)
                            A[k, kk] += coeff
            # Right-hand side
            b[k] = g[i,j]

    # Apply boundary conditions
    # For all boundary points, enforce u=0 and Δu=0
    # This is done by modifying the right-hand side for points adjacent to boundary
    # For points adjacent to boundary, the stencil reaches outside, so we need to account for boundary values (which are zero)
    # So, nothing to add for Dirichlet (u=0), but for Laplacian, the stencil includes boundary points (which are zero)
    # So, nothing to add to b

    # Solve the linear system
    u_interior = np.linalg.solve(A, b)

    # Reconstruct full solution
    u = np.zeros((Nx, Ny))
    for i in idx:
        for j in idy:
            k = ij2k(i, j)
            u[i,j] = u_interior[k]

    # Compute residual at all points (including boundaries)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            # Compute Δ^2 u at (i,j)
            # First Laplacian
            lap = (
                (u[i+1,j] - 2*u[i,j] + u[i-1,j]) / dx**2 +
                (u[i,j+1] - 2*u[i,j] + u[i,j-1]) / dy**2
            )
            # Second Laplacian
            lap2 = (
                (lap + 
                 ( (u[i+1,j] - 2*u[i,j] + u[i-1,j]) / dx**2 +
                   (u[i,j+1] - 2*u[i,j] + u[i,j-1]) / dy**2 )
                ) / 2
            )
            # Actually, for biharmonic, apply Laplacian twice:
            lap1 = (
                (u[i+1,j] - 2*u[i,j] + u[i-1,j]) / dx**2 +
                (u[i,j+1] - 2*u[i,j] + u[i,j-1]) / dy**2
            )
            lap2 = (
                (lap1[i+1,j] - 2*lap1[i,j] + lap1[i-1,j]) / dx**2 +
                (lap1[i,j+1] - 2*lap1[i,j] + lap1[i,j-1]) / dy**2
            ) if False else 0  # Not available, so use 13-point stencil below

            # 13-point stencil for biharmonic operator
            bih = (
                (u[i-2,j] + u[i+2,j] + u[i,j-2] + u[i,j+2]) / (dx**4)
                + 2*(u[i-1,j-1] + u[i-1,j+1] + u[i+1,j-1] + u[i+1,j+1]) / (dx**2*dy**2)
                - 4*(u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1]) * (1/dx**4 + 1/dy**4)
                + 6*u[i,j] * (1/dx**4 + 1/dy**4)
            )
            residual[i,j] = bih - g[i,j]

    coords = {'x': x, 'y': y}
    return {'u': u, 'coords': coords, 'residual': residual}
