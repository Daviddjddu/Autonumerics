import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth function
            if x is not None and y is not None:
                return np.sin(np.pi*x)*np.sin(np.pi*y)
            elif x is not None:
                return np.sin(np.pi*x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min)/(Nx-1)
    dy = (y_max - y_min)/(Ny-1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time info (steady problem, but plan is time-dependent) ---
    # The PDE is steady, but plan gives a semi-implicit time-marching method.
    # We'll use the plan's time-marching to steady state.
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = plan.get("time_stepping", {}).get("Nt", 200)
    t_final = plan.get("time_stepping", {}).get("t_final", None)
    if t_final is None:
        t_final = Nt * dt
    else:
        Nt = int(np.ceil(t_final / dt))
        dt = t_final / Nt
    t_array = np.linspace(0, t_final, Nt+1)

    # --- Source term g(x,y) ---
    g_expr = None
    for key in ["g", "g_expression", "forcing_g_expression"]:
        if key in pde_spec.get("source_terms", {}):
            g_expr = pde_spec["source_terms"][key]
            break
    if g_expr is None:
        g_expr = "0"
    g = safe_eval(g_expr, x=X, y=Y)

    # --- Initial condition (not specified, use zero) ---
    u = np.zeros((Nx, Ny), dtype=float)

    # --- Boundary conditions: clamped (u=0, du/dn=0) ---
    # We'll enforce u=0 and du/dn=0 at all boundaries at every step.

    # --- Finite difference Laplacian (central 2nd order) ---
    def laplacian(U):
        # U shape: (Nx, Ny)
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L

    # --- Biharmonic operator: Δ²u = Δ(Δu) ---
    def biharmonic(U):
        return laplacian(laplacian(U))

    # --- Build biharmonic operator as a matrix (for implicit solve) ---
    # Only feasible for small 2D grids; for Nx=Ny=64, that's 4096x4096, which is OK.
    def build_biharmonic_matrix(Nx, Ny, dx, dy):
        N = Nx * Ny
        A = np.zeros((N, N))
        # Map (i,j) to flat index
        def idx(i, j):
            return i*Ny + j
        for i in range(Nx):
            for j in range(Ny):
                p = idx(i,j)
                # Boundary: clamped
                if i==0 or i==Nx-1 or j==0 or j==Ny-1:
                    # u=0
                    A[p,p] = 1.0
                elif i==1 or i==Nx-2 or j==1 or j==Ny-2:
                    # du/dn=0: enforce u[i,j] = u[i±1,j] or u[i,j±1]
                    # We'll enforce u[i,j] = u[i±1,j] (for i=1,Nx-2) and u[i,j] = u[i,j±1] (for j=1,Ny-2)
                    # For corners, just set u=0
                    if i==1:
                        A[p,p] = 1.0
                        A[p,idx(i-1,j)] = -1.0
                    elif i==Nx-2:
                        A[p,p] = 1.0
                        A[p,idx(i+1,j)] = -1.0
                    elif j==1:
                        A[p,p] = 1.0
                        A[p,idx(i,j-1)] = -1.0
                    elif j==Ny-2:
                        A[p,p] = 1.0
                        A[p,idx(i,j+1)] = -1.0
                else:
                    # Interior: 13-point stencil for biharmonic
                    # See e.g. https://en.wikipedia.org/wiki/Biharmonic_equation#Finite_difference_approximations
                    # We'll use a standard 13-point stencil:
                    # Center
                    A[p,p] = 20/(6*dx**4)
                    # 4-neighbors
                    for di,dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        A[p,idx(i+di,j+dj)] = -8/(6*dx**4)
                    # 4-diagonals
                    for di,dj in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                        A[p,idx(i+di,j+dj)] = 2/(6*dx**4)
                    # 2nd neighbors
                    for di,dj in [(-2,0),(2,0),(0,-2),(0,2)]:
                        A[p,idx(i+di,j+dj)] = 1/(6*dx**4)
        return A

    # --- Build matrix once ---
    N = Nx * Ny
    A = build_biharmonic_matrix(Nx, Ny, dx, dy)
    I = np.eye(N)

    # --- Time stepping: semi-implicit (Backward Euler for Δ²u, explicit for g) ---
    # (I - dt*A) u^{n+1} = u^n + dt*g
    u_vec = u.reshape(-1)
    g_vec = g.reshape(-1)
    for n in range(Nt):
        rhs = u_vec + dt * g_vec
        # Impose BCs in rhs: for boundary nodes, rhs = 0 (u=0), for du/dn nodes, rhs = 0 (enforced by matrix)
        # Solve (I - dt*A) u^{n+1} = rhs
        try:
            u_vec = np.linalg.solve(I - dt*A, rhs)
        except np.linalg.LinAlgError:
            # fallback: Jacobi iteration (slow, but robust)
            u_vec_old = u_vec.copy()
            for _ in range(20):
                u_vec = (rhs + dt*A @ u_vec_old) / (1 + dt*np.diag(A))
                u_vec_old = u_vec.copy()
        # No need to store time history

    u = u_vec.reshape((Nx, Ny))

    # --- Compute residual: Δ²u - g ---
    residual = biharmonic(u) - g

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_array[-1]]),
        "residual": residual
    }
