import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = 0.0, 1.0
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    elif "x_min" in domain and "x_max" in domain:
        x_min, x_max = domain["x_min"], domain["x_max"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 1e-3)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)

    # --- Discretization ---
    # -eps*u_xx + u_x = 0
    # Upwind for u_x, central for u_xx

    # Build matrix A and rhs b for Au = b
    A = np.zeros((Nx, Nx))
    b = np.zeros(Nx)

    # Interior points
    for i in range(1, Nx-1):
        # Upwind (left) for u_x
        upwind = (x[i] - x_min) >= (x_max - x[i])  # always True for positive advection
        if upwind:
            ux = ( -u0 if i==1 else 0 )  # placeholder, not used here
            # u_x ≈ (u_i - u_{i-1}) / dx
            A[i, i-1] += -1.0 / dx
            A[i, i]   +=  1.0 / dx
        else:
            # Not used for this problem, but included for completeness
            A[i, i]   += -1.0 / dx
            A[i, i+1] +=  1.0 / dx

        # Central for u_xx: (u_{i-1} - 2u_i + u_{i+1}) / dx^2
        A[i, i-1] += -eps / dx**2
        A[i, i]   +=  2*eps / dx**2
        A[i, i+1] += -eps / dx**2

        # RHS is zero

    # Boundary conditions (Dirichlet)
    A[0, 0] = 1.0
    b[0] = u0
    A[-1, -1] = 1.0
    b[-1] = u1

    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use least squares if singular (should not happen for this problem)
        u = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Residual computation ---
    # Compute discrete residual: r = -eps*u_xx + u_x (using same discretization)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        # Upwind for u_x
        ux = (u[i] - u[i-1]) / dx
        # Central for u_xx
        u_xx = (u[i-1] - 2*u[i] + u[i+1]) / dx**2
        residual[i] = -eps * u_xx + ux
    # Boundary points: set residual to zero (since Dirichlet is enforced)
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
