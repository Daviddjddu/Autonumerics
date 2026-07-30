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

    # Unknowns: u[i,j] for 1 <= i <= Nx-2, 1 <= j <= Ny-2 (interior)
    Nix = Nx - 2
    Niy = Ny - 2
    N = Nix * Niy

    # Helper to map (i,j) to 1D index
    def idx(i, j):
        return i * Niy + j

    # Build sparse matrix A and right-hand side b
    A = np.zeros((N, N))
    b = np.zeros(N)

    # Finite difference coefficients for biharmonic operator
    # Using central differences, 5-point Laplacian, then Laplacian again
    # For interior points
    for i in range(Nix):
        for j in range(Niy):
            I = idx(i, j)
            xi = i + 1
            yj = j + 1

            # Center
            A[I, I] = 6 / dx ** 4 + 8 / (dx ** 2 * dy ** 2) + 6 / dy ** 4

            # x neighbors
            if i > 0:
                A[I, idx(i - 1, j)] = -4 / dx ** 4 - 4 / (dx ** 2 * dy ** 2)
            if i < Nix - 1:
                A[I, idx(i + 1, j)] = -4 / dx ** 4 - 4 / (dx ** 2 * dy ** 2)
            if i > 1:
                A[I, idx(i - 2, j)] = 1 / dx ** 4
            if i < Nix - 2:
                A[I, idx(i + 2, j)] = 1 / dx ** 4

            # y neighbors
            if j > 0:
                A[I, idx(i, j - 1)] = -4 / dy ** 4 - 4 / (dx ** 2 * dy ** 2)
            if j < Niy - 1:
                A[I, idx(i, j + 1)] = -4 / dy ** 4 - 4 / (dx ** 2 * dy ** 2)
            if j > 1:
                A[I, idx(i, j - 2)] = 1 / dy ** 4
            if j < Niy - 2:
                A[I, idx(i, j + 2)] = 1 / dy ** 4

            # cross neighbors
            if i > 0 and j > 0:
                A[I, idx(i - 1, j - 1)] = 2 / (dx ** 2 * dy ** 2)
            if i > 0 and j < Niy - 1:
                A[I, idx(i - 1, j + 1)] = 2 / (dx ** 2 * dy ** 2)
            if i < Nix - 1 and j > 0:
                A[I, idx(i + 1, j - 1)] = 2 / (dx ** 2 * dy ** 2)
            if i < Nix - 1 and j < Niy - 1:
                A[I, idx(i + 1, j + 1)] = 2 / (dx ** 2 * dy ** 2)

            # Right-hand side
            b[I] = g[xi, yj]

            # Boundary conditions: u=0 and Laplacian(u)=0 on boundary
            # For points adjacent to boundary, need to include ghost points
            # For Dirichlet: u=0 at boundary, so ghost points are 0
            # For Laplacian(u)=0: use 5-point Laplacian at boundary = 0
            # Here, we enforce both by substituting ghost values as 0

            # If neighbor is outside, nothing to add (ghost = 0)

    # Solve linear system
    u_interior = np.linalg.solve(A, b)

    # Assemble full solution
    u = np.zeros((Nx, Ny))
    for i in range(Nix):
        for j in range(Niy):
            u[i + 1, j + 1] = u_interior[idx(i, j)]

    # Compute residual: L[u] - g at all grid points
    residual = np.zeros_like(u)
    for i in range(2, Nx - 2):
        for j in range(2, Ny - 2):
            u_xxxx = (-u[i - 2, j] + 4 * u[i - 1, j] - 6 * u[i, j] + 4 * u[i + 1, j] - u[i + 2, j]) / dx ** 4
            u_yyyy = (-u[i, j - 2] + 4 * u[i, j - 1] - 6 * u[i, j] + 4 * u[i, j + 1] - u[i, j + 2]) / dy ** 4
            u_xxyy = (
                u[i - 1, j - 1] - 2 * u[i - 1, j] + u[i - 1, j + 1]
                - 2 * u[i, j - 1] + 4 * u[i, j] - 2 * u[i, j + 1]
                + u[i + 1, j - 1] - 2 * u[i + 1, j] + u[i + 1, j + 1]
            ) / (dx ** 2 * dy ** 2)
            residual[i, j] = u_xxxx + 2 * u_xxyy + u_yyyy - g[i, j]

    coords = {'x': x, 'y': y}
    return {'u': u, 'coords': coords, 'residual': residual}
