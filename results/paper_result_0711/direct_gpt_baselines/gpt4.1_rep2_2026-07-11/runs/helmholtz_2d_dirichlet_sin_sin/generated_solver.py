import numpy as np

def solve_pde(pde_spec, plan):
    # Extract domain and parameters
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    k = float(pde_spec["parameters"]["k"])
    # Grid size (choose a reasonable default)
    Nx = 64
    Ny = 64
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    x = np.linspace(x0, x1, Nx+1)
    y = np.linspace(y0, y1, Ny+1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Interior points
    ix = np.arange(1, Nx)
    iy = np.arange(1, Ny)
    Xint, Yint = np.meshgrid(x[ix], y[iy], indexing='ij')
    # Source term
    f = (2*np.pi**2 + k**2) * np.sin(np.pi*Xint) * np.sin(np.pi*Yint)
    # Build the matrix A for the 2D Helmholtz equation
    N = (Nx-1)*(Ny-1)
    main_diag = (2/dx**2 + 2/dy**2 + k**2) * np.ones(N)
    off_diag_x = (-1/dx**2) * np.ones(N-1)
    off_diag_y = (-1/dy**2) * np.ones(N-(Ny-1))
    # Adjust for block structure (no coupling between rows at boundaries)
    for i in range(1, Nx-1):
        off_diag_x[i* (Ny-1) -1] = 0
    # Assemble sparse matrix in dense format (since N is moderate)
    A = np.zeros((N, N))
    idx = lambda i, j: i*(Ny-1) + j
    for i in range(Nx-1):
        for j in range(Ny-1):
            p = idx(i, j)
            A[p, p] = main_diag[p]
            if i > 0:
                A[p, idx(i-1, j)] = -1/dx**2
            if i < Nx-2:
                A[p, idx(i+1, j)] = -1/dx**2
            if j > 0:
                A[p, idx(i, j-1)] = -1/dy**2
            if j < Ny-2:
                A[p, idx(i, j+1)] = -1/dy**2
    # Flatten f
    f_flat = f.ravel()
    # Solve the linear system
    u_int = np.linalg.solve(A, f_flat)
    # Reconstruct full solution with Dirichlet BCs
    u = np.zeros((Nx+1, Ny+1))
    u[1:Nx,1:Ny] = u_int.reshape((Nx-1, Ny-1))
    # Compute residual at all grid points
    residual = np.zeros_like(u)
    # Compute Laplacian and residual at interior points
    u_xx = (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2
    u_yy = (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    f_full = (2*np.pi**2 + k**2) * np.sin(np.pi*X[1:-1,1:-1]) * np.sin(np.pi*Y[1:-1,1:-1])
    residual[1:-1,1:-1] = -(u_xx + u_yy) + k**2 * u[1:-1,1:-1] - f_full
    # Prepare output
    coords = {'x': x, 'y': y}
    return {'u': u, 'coords': coords, 'residual': residual}
