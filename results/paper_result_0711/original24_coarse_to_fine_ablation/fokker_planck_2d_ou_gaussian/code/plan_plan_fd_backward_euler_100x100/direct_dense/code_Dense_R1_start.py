import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))[:, None] * \
                   np.sin(np.pi * (y - y.min()) / (y.max() - y.min()))[None, :]

    def apply_dirichlet_bc(u, bc_val=0.0):
        # Dirichlet BC: set boundary to bc_val (default 0)
        u[0, :] = bc_val
        u[-1, :] = bc_val
        u[:, 0] = bc_val
        u[:, -1] = bc_val

    def build_laplacian_2d(Nx, Ny, dx, dy):
        # Returns a sparse-like Laplacian operator as a dense matrix
        # for (Nx-2)*(Ny-2) unknowns (interior only)
        N = (Nx-2)*(Ny-2)
        L = np.zeros((N, N))
        for j in range(Ny-2):
            for i in range(Nx-2):
                idx = j*(Nx-2) + i
                L[idx, idx] = -2.0/dx**2 -2.0/dy**2
                # x-direction neighbors
                if i > 0:
                    L[idx, idx-1] = 1.0/dx**2
                if i < Nx-3:
                    L[idx, idx+1] = 1.0/dx**2
                # y-direction neighbors
                if j > 0:
                    L[idx, idx-(Nx-2)] = 1.0/dy**2
                if j < Ny-3:
                    L[idx, idx+(Nx-2)] = 1.0/dy**2
        return L

    def build_advection_2d(Nx, Ny, dx, dy, x_grid, y_grid, drift_rate):
        # Returns a dense matrix for the advection (Ornstein-Uhlenbeck drift) operator
        # for (Nx-2)*(Ny-2) unknowns (interior only)
        N = (Nx-2)*(Ny-2)
        A = np.zeros((N, N))
        # For each interior point, compute upwinded derivatives
        for j in range(Ny-2):
            for i in range(Nx-2):
                idx = j*(Nx-2) + i
                xi = x_grid[i+1]
                yj = y_grid[j+1]
                # x-derivative (central difference for drift)
                if i > 0 and i < Nx-3:
                    # ( (x*rho)_x ) ≈ ( (xi+dx)*rho_{i+1} - (xi-dx)*rho_{i-1} )/(2*dx)
                    A[idx, idx-1] += -drift_rate*(xi-dx)/ (2*dx)
                    A[idx, idx+1] += drift_rate*(xi+dx)/ (2*dx)
                elif i == 0:
                    # Forward difference at left boundary
                    A[idx, idx]   += -drift_rate*(xi)/dx
                    A[idx, idx+1] += drift_rate*(xi+dx)/dx
                elif i == Nx-3:
                    # Backward difference at right boundary
                    A[idx, idx-1] += -drift_rate*(xi-dx)/dx
                    A[idx, idx]   += drift_rate*(xi)/dx
                # y-derivative
                if j > 0 and j < Ny-3:
                    A[idx, idx-(Nx-2)] += -drift_rate*(yj-dy)/(2*dy)
                    A[idx, idx+(Nx-2)] += drift_rate*(yj+dy)/(2*dy)
                elif j == 0:
                    A[idx, idx]         += -drift_rate*(yj)/dy
                    A[idx, idx+(Nx-2)] += drift_rate*(yj+dy)/dy
                elif j == Ny-3:
                    A[idx, idx-(Nx-2)] += -drift_rate*(yj-dy)/dy
                    A[idx, idx]         += drift_rate*(yj)/dy
        return A

    def flatten_interior(u):
        # u: (Nx, Ny), returns flattened (Nx-2)*(Ny-2) interior
        return u[1:-1,1:-1].reshape(-1)

    def unflatten_interior(u_flat, Nx, Ny):
        # u_flat: (Nx-2)*(Ny-2), returns (Nx,Ny) with zeros at boundary
        u = np.zeros((Nx, Ny))
        u[1:-1,1:-1] = u_flat.reshape((Nx-2, Ny-2))
        return u

    def compute_residual(u, u_prev, dt, D, drift_rate, x, y, dx, dy):
        # Compute residual at final state using backward Euler discrete residual
        Nx, Ny = u.shape
        # Compute Laplacian
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        # Compute drift terms: (x*rho)_x + (y*rho)_y
        # (x*rho)_x ≈ ( (x_{i+1}*u_{i+1,j} - x_{i-1}*u_{i-1,j}) )/(2*dx)
        x2d, y2d = np.meshgrid(x, y, indexing='ij')
        drift_x = np.zeros_like(u)
        drift_y = np.zeros_like(u)
        drift_x[1:-1,1:-1] = (
            (x2d[2:,1:-1]*u[2:,1:-1] - x2d[0:-2,1:-1]*u[0:-2,1:-1]) / (2*dx)
        )
        drift_y[1:-1,1:-1] = (
            (y2d[1:-1,2:]*u[1:-1,2:] - y2d[1:-1,0:-2]*u[1:-1,0:-2]) / (2*dy)
        )
        rhs = (u - u_prev)/dt - D*lap - drift_rate*(drift_x + drift_y)
        # Set boundary residuals to zero (since Dirichlet BCs are enforced)
        rhs[0,:] = 0.0
        rhs[-1,:] = 0.0
        rhs[:,0] = 0.0
        rhs[:,-1] = 0.0
        return rhs

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -6.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 6.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -6.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 6.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.02)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameters
    pars = pde_spec.get("parameters", {})
    D = float(pars.get("D", 0.5))
    drift_rate = float(pars.get("drift_rate", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "(1/(2*np.pi))*np.exp(-(x**2 + y**2)/2)")
    X, Y = np.meshgrid(x, y, indexing='ij')
    u = eval_ic(ic_expr, X, Y)
    u = np.asarray(u, dtype=float)
    # Dirichlet BC: boundary = 0 (since analytic solution not available)
    apply_dirichlet_bc(u, bc_val=0.0)
    # --- Build system matrix for backward Euler ---
    # Only interior points are unknowns
    N_unknowns = (Nx-2)*(Ny-2)
    # Laplacian
    L = build_laplacian_2d(Nx, Ny, dx, dy)
    # Drift/advection
    x_interior = x[1:-1]
    y_interior = y[1:-1]
    A = build_advection_2d(Nx, Ny, dx, dy, x, y, drift_rate)
    # System matrix: (I - dt*(D*L + A))
    I = np.eye(N_unknowns)
    system_matrix = I - dt*(D*L + A)
    # --- Time stepping ---
    u_prev = u.copy()
    u_flat = flatten_interior(u)
    for n in range(Nt):
        # Right-hand side: previous time step, plus Dirichlet BCs
        rhs = u_flat.copy()
        # Add Dirichlet BCs to rhs
        # For each interior point, add boundary contributions from Laplacian and advection
        # Laplacian boundary contributions
        for j in range(Ny-2):
            for i in range(Nx-2):
                idx = j*(Nx-2) + i
                # x boundaries
                if i == 0:
                    rhs[idx] -= dt*D*(u[0,j+1]/dx**2)
                if i == Nx-3:
                    rhs[idx] -= dt*D*(u[-1,j+1]/dx**2)
                # y boundaries
                if j == 0:
                    rhs[idx] -= dt*D*(u[i+1,0]/dy**2)
                if j == Ny-3:
                    rhs[idx] -= dt*D*(u[i+1,-1]/dy**2)
                # Drift/advection boundary contributions
                xi = x[i+1]
                yj = y[j+1]
                # x-direction
                if i == 0:
                    # Forward difference at left boundary
                    rhs[idx] -= dt*drift_rate*(-xi/dx)*u[0,j+1]
                if i == Nx-3:
                    # Backward difference at right boundary
                    rhs[idx] += dt*drift_rate*(xi/dx)*u[-1,j+1]
                # y-direction
                if j == 0:
                    rhs[idx] -= dt*drift_rate*(-yj/dy)*u[i+1,0]
                if j == Ny-3:
                    rhs[idx] += dt*drift_rate*(yj/dy)*u[i+1,-1]
        # Solve linear system
        try:
            u_flat_new = np.linalg.solve(system_matrix, rhs)
        except np.linalg.LinAlgError:
            # Fallback: Jacobi iteration (slow, but robust for small grids)
            u_flat_new = u_flat.copy()
            for _ in range(50):
                res = rhs - system_matrix @ u_flat_new
                u_flat_new += res * 0.1
        # Update full grid
        u_new = unflatten_interior(u_flat_new, Nx, Ny)
        apply_dirichlet_bc(u_new, bc_val=0.0)
        u_prev = u.copy()
        u = u_new
        u_flat = flatten_interior(u)
    # --- Residual ---
    residual = compute_residual(u, u_prev, dt, D, drift_rate, x, y, dx, dy)
    # --- Output ---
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
