import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    Nx = int(Nx)
    # For steady problems, use Nx grid points, which means Nx-2 interior points
    # We'll use Dirichlet BCs at both ends

    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)

    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Discretization ---
    # -eps*u_xx + u_x = 0
    # Central difference for u_xx, central difference for u_x (as plan requests)
    # For small eps, central difference for u_x can be oscillatory, but we follow the plan

    # Build matrix A and rhs b for Au = b
    # u[0] = u0, u[-1] = u1 (Dirichlet)
    # Unknowns: u[1] ... u[Nx-2] (interior points)
    N = Nx - 2  # number of unknowns

    A = np.zeros((N, N))
    b = np.zeros(N)

    for i in range(N):
        # Map local i to global grid index j = i+1
        j = i + 1
        # Coefficients for u_{j-1}, u_j, u_{j+1}
        # Central difference:
        # u_xx ≈ (u_{j-1} - 2u_j + u_{j+1}) / dx^2
        # u_x  ≈ (u_{j+1} - u_{j-1}) / (2*dx)
        a_left  = -eps / dx**2 - 1.0 / (2*dx)
        a_diag  = 2*eps / dx**2
        a_right = -eps / dx**2 + 1.0 / (2*dx)

        # Left boundary
        if i == 0:
            A[i, i] = a_diag
            if N > 1:
                A[i, i+1] = a_right
            # u_{j-1} = u[0] = u0
            b[i] = -a_left * u0
        # Right boundary
        elif i == N-1:
            A[i, i] = a_diag
            A[i, i-1] = a_left
            # u_{j+1} = u[-1] = u1
            b[i] = -a_right * u1
        # Interior
        else:
            A[i, i-1] = a_left
            A[i, i]   = a_diag
            A[i, i+1] = a_right
            # No boundary contribution

    # --- Solve linear system ---
    try:
        u_interior = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use np.linalg.lstsq
        u_interior = np.linalg.lstsq(A, b, rcond=None)[0]

    # Compose full solution
    u = np.zeros(Nx)
    u[0] = u0
    u[-1] = u1
    u[1:-1] = u_interior

    # --- Compute residual ---
    # Compute discrete residual at all grid points
    residual = np.zeros_like(u)
    # For Dirichlet BCs, residual at boundaries is zero (since u matches BC)
    # For interior points, compute -eps*u_xx + u_x
    for j in range(1, Nx-1):
        u_xx = (u[j-1] - 2*u[j] + u[j+1]) / dx**2
        u_x  = (u[j+1] - u[j-1]) / (2*dx)
        residual[j] = -eps * u_xx + u_x
    # At boundaries, set residual to zero (since BCs are enforced)
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
