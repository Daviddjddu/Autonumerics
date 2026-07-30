import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameter
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # BCs
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # 1D grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Discretize operator ---
    # -eps*u_xx + u_x = 0
    # Central difference for u_xx and u_x
    # For interior nodes i=1..Nx-2
    main_diag = np.zeros(Nx)
    upper_diag = np.zeros(Nx-1)
    lower_diag = np.zeros(Nx-1)
    # Fill diagonals
    for i in range(1, Nx-1):
        # u_xx: (u[i-1] - 2u[i] + u[i+1])/dx^2
        # u_x: (u[i+1] - u[i-1])/(2*dx)
        main_diag[i] = 2*eps/dx**2
        upper_diag[i] = -eps/dx**2 + 1/(2*dx)
        lower_diag[i-1] = -eps/dx**2 - 1/(2*dx)
    # Boundary nodes
    main_diag[0] = 1.0
    main_diag[-1] = 1.0
    # --- Assemble matrix A and rhs b ---
    A = np.zeros((Nx, Nx))
    b = np.zeros(Nx)
    # Interior
    for i in range(1, Nx-1):
        A[i, i-1] = lower_diag[i-1]
        A[i, i]   = main_diag[i]
        A[i, i+1] = upper_diag[i]
        b[i] = 0.0
    # Dirichlet BCs
    A[0, 0] = 1.0
    b[0] = u0
    A[-1, -1] = 1.0
    b[-1] = u1
    # --- Solve linear system ---
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use np.linalg.lstsq if singular
        u = np.linalg.lstsq(A, b, rcond=None)[0]
    # --- Compute residual ---
    # Residual: r = -eps*u_xx + u_x (should be zero at all points)
    residual = np.zeros_like(u)
    # Interior points
    for i in range(1, Nx-1):
        u_xx = (u[i-1] - 2*u[i] + u[i+1]) / dx**2
        u_x = (u[i+1] - u[i-1]) / (2*dx)
        residual[i] = -eps * u_xx + u_x
    # Boundary points: residual is zero (since Dirichlet BCs are enforced)
    residual[0] = 0.0
    residual[-1] = 0.0
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    t_array = np.array([0.0])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
