import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # BCs
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # 1D mesh
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- FEM assembly ---
    # Linear Lagrange elements, uniform mesh
    # Number of elements
    Ne = Nx - 1
    # Local element matrices
    # Reference element: [0,1]
    # Basis: phi0(xi) = 1-xi, phi1(xi) = xi
    # Derivatives: dphi0/dxi = -1, dphi1/dxi = 1
    # Jacobian: dx/dxi = h
    # Local stiffness (diffusion): Ke = eps/h * [[1, -1], [-1, 1]]
    # Local convection: Ce = 0.5 * [[-1, 1], [-1, 1]]
    # (from int_0^1 dphi_i/dx * phi_j dx and phi_i * dphi_j/dx dx)
    # For upwind stabilization, but here use standard Galerkin as plan says
    Ke = eps / dx * np.array([[1, -1], [-1, 1]])
    Ce = 0.5 * np.array([[-1, 1], [-1, 1]])  # from int phi_i * dphi_j/dx dx
    # Assemble global matrix
    A = np.zeros((Nx, Nx))
    F = np.zeros(Nx)
    for e in range(Ne):
        nodes = [e, e+1]
        # Local convection: int_{x_e}^{x_{e+1}} phi_i * dphi_j/dx dx
        # dphi0/dx = -1/dx, dphi1/dx = 1/dx
        # int phi0 * dphi0/dx dx = -1/2, int phi0 * dphi1/dx dx = 1/2, etc.
        # So Ce as above
        # Local matrix
        Ae = Ke + Ce
        for i in range(2):
            for j in range(2):
                A[nodes[i], nodes[j]] += Ae[i, j]
        # No source term
    # Apply Dirichlet BCs
    # u(0) = u0, u(1) = u1
    # Modify A and F
    A[0, :] = 0.0
    A[0, 0] = 1.0
    F[0] = u0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    F[-1] = u1
    # Solve
    try:
        u = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # fallback: use pseudo-inverse
        u = np.dot(np.linalg.pinv(A), F)
    # --- Residual computation ---
    # Compute strong form residual at nodes: r = -eps*u_xx + u_x
    # Use central differences for interior, one-sided at boundaries
    residual = np.zeros_like(u)
    # Interior nodes
    for i in range(1, Nx-1):
        u_x = (u[i+1] - u[i-1]) / (2*dx)
        u_xx = (u[i+1] - 2*u[i] + u[i-1]) / (dx*dx)
        residual[i] = -eps * u_xx + u_x
    # Left boundary (forward difference)
    u_x = (u[1] - u[0]) / dx
    u_xx = (u[2] - 2*u[1] + u[0]) / (dx*dx)
    residual[0] = -eps * u_xx + u_x
    # Right boundary (backward difference)
    u_x = (u[-1] - u[-2]) / dx
    u_xx = (u[-1] - 2*u[-2] + u[-3]) / (dx*dx)
    residual[-1] = -eps * u_xx + u_x
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.array([0.0])
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
