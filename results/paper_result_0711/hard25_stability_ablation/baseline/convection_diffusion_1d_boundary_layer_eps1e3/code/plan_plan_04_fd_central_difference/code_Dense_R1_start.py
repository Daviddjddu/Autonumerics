import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    # For Dirichlet BCs, include both endpoints
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 1e-3)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)

    # --- Build finite difference matrix for -eps*u_xx + u_x = 0 ---
    # Central difference for both u_xx and u_x
    # For interior nodes: -eps*(u_{i+1} - 2u_i + u_{i-1})/dx^2 + (u_{i+1} - u_{i-1})/(2*dx) = 0
    # This leads to a tridiagonal system: a*u_{i-1} + b*u_i + c*u_{i+1} = 0

    a = -eps / dx**2 - 1/(2*dx)
    b = 2*eps / dx**2
    c = -eps / dx**2 + 1/(2*dx)

    # Assemble the tridiagonal matrix
    main_diag = np.full(Nx, b)
    lower_diag = np.full(Nx-1, a)
    upper_diag = np.full(Nx-1, c)

    # Dirichlet BCs: first and last rows set u[0]=u0, u[-1]=u1
    A = np.zeros((Nx, Nx))
    rhs = np.zeros(Nx)

    # Interior points
    for i in range(1, Nx-1):
        A[i, i-1] = a
        A[i, i]   = b
        A[i, i+1] = c
        rhs[i] = 0.0

    # Left Dirichlet BC
    A[0, 0] = 1.0
    rhs[0] = u0
    # Right Dirichlet BC
    A[-1, -1] = 1.0
    rhs[-1] = u1

    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        # Fallback: use np.linalg.lstsq in case of singularity
        u = np.linalg.lstsq(A, rhs, rcond=None)[0]

    # --- Compute residual at each grid point ---
    # For interior points, use the discrete PDE operator
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        u_xx = (u[i+1] - 2*u[i] + u[i-1]) / dx**2
        u_x = (u[i+1] - u[i-1]) / (2*dx)
        residual[i] = -eps * u_xx + u_x
    # For Dirichlet BCs, residual is difference from BC value
    residual[0] = u[0] - u0
    residual[-1] = u[-1] - u1

    # --- Output formatting ---
    coords = {"x": x}
    t_array = np.array([0.0])  # Steady problem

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
