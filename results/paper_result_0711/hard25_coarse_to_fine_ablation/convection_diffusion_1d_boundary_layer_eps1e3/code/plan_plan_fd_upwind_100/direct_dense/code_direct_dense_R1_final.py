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
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # 1D grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Discretization ---
    # -eps*u_xx + u_x = 0
    # Upwind for u_x, central for u_xx
    # Build the matrix A and rhs b for Au = b
    A = np.zeros((Nx, Nx))
    b = np.zeros(Nx)
    # Dirichlet BCs
    A[0, 0] = 1.0
    b[0] = u0
    A[-1, -1] = 1.0
    b[-1] = u1
    # Interior points
    for i in range(1, Nx - 1):
        # Upwind for u_x (since convection is +1, upwind is backward)
        # u_x ≈ (u_i - u_{i-1})/dx
        # u_xx ≈ (u_{i+1} - 2u_i + u_{i-1})/dx^2
        A[i, i - 1] = -eps / dx**2 - 1.0 / dx
        A[i, i]     = 2 * eps / dx**2 + 1.0 / dx
        A[i, i + 1] = -eps / dx**2
        b[i] = 0.0
    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use np.linalg.lstsq if singular
        u = np.linalg.lstsq(A, b, rcond=None)[0]
    # --- Residual computation ---
    # Compute residual r = -eps*u_xx + u_x at each grid point
    residual = np.zeros_like(u)
    for i in range(1, Nx - 1):
        u_xx = (u[i + 1] - 2 * u[i] + u[i - 1]) / dx**2
        u_x = (u[i] - u[i - 1]) / dx  # upwind
        residual[i] = -eps * u_xx + u_x
    # Dirichlet BCs: residual is difference from BC value
    residual[0] = u[0] - u0
    residual[-1] = u[-1] - u1
    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    # For steady problems, t = [0.0]
    t_array = np.array([0.0])
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
