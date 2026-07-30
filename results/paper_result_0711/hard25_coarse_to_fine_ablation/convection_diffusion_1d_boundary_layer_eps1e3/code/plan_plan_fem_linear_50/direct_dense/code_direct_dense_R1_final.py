import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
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
    # FEM mesh: nodes at x, elements between nodes
    # Linear elements: Nx nodes, Nx-1 elements

    # --- Assemble FEM matrices ---
    # For -eps*u_xx + u_x = 0
    # Weak form: find u in V s.t.
    #   ∫ (eps*u_x*v_x + u_x*v) dx = 0  for all v in V_0
    # Standard Galerkin, linear elements

    # Local element matrices (reference element [0,1])
    # For linear elements, two nodes per element
    # Basis: phi0(xi) = 1-xi, phi1(xi) = xi, xi in [0,1]
    # dphi0/dxi = -1, dphi1/dxi = 1
    # On physical element [x0,x1], dx = x1-x0
    # dphi/dx = dphi/dxi * dxi/dx = dphi/dxi / dx

    # Precompute local matrices
    # Stiffness (diffusion): eps * ∫ phi_i'(x) * phi_j'(x) dx
    # Convection: ∫ phi_i'(x) * phi_j(x) dx

    # Local element matrices (2x2)
    # Diffusion
    K_loc = eps * np.array([[1, -1], [-1, 1]]) / dx
    # Convection
    # ∫ phi_i'(x) * phi_j(x) dx over [x0,x1]
    # For uniform mesh, this is:
    #   ∫_{x0}^{x1} dphi_i/dx * phi_j(x) dx
    #   dphi0/dx = -1/dx, dphi1/dx = 1/dx
    #   phi0(x) = (x1-x)/dx, phi1(x) = (x-x0)/dx
    # Compute analytically:
    #   ∫_{x0}^{x1} dphi0/dx * phi0(x) dx = -1/dx * ∫_{x0}^{x1} (x1-x)/dx dx
    #   = -1/dx^2 * [ (x1*x - 0.5*x^2) ]_{x0}^{x1}
    #   At x1: x1*x1 - 0.5*x1^2 = 0.5*x1^2
    #   At x0: x1*x0 - 0.5*x0^2
    #   But easier: use standard FEM tables for uniform mesh:
    #   C_loc = np.array([[-0.5, 0.5], [-0.5, 0.5]])
    #   But for upwind stabilization, can add artificial diffusion if needed.
    # For now, standard Galerkin:
    C_loc = np.array([[-0.5, 0.5], [-0.5, 0.5]])
    # Multiply by 1 (convection coefficient) and element length dx
    C_loc = C_loc

    # Global matrices
    A = np.zeros((Nx, Nx))
    # Assemble
    for e in range(Nx - 1):
        nodes = [e, e + 1]
        # Diffusion
        A[np.ix_(nodes, nodes)] += K_loc
        # Convection
        A[np.ix_(nodes, nodes)] += C_loc

    # --- Apply Dirichlet BCs ---
    F = np.zeros(Nx)
    # u(0) = u0, u(1) = u1
    # Modify system: set rows 0 and Nx-1 to identity, rhs to bc value
    A[0, :] = 0.0
    A[0, 0] = 1.0
    F[0] = u0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    F[-1] = u1

    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # Fallback: use pseudo-inverse if singular
        u = np.dot(np.linalg.pinv(A), F)

    # --- Residual computation ---
    # Compute discrete residual at each node: r = -eps*u_xx + u_x
    # Use central differences for interior, one-sided for boundaries
    residual = np.zeros_like(u)
    # u_xx
    u_xx = np.zeros_like(u)
    u_x = np.zeros_like(u)
    # Interior nodes
    for i in range(1, Nx - 1):
        u_xx[i] = (u[i - 1] - 2 * u[i] + u[i + 1]) / dx ** 2
        u_x[i] = (u[i + 1] - u[i - 1]) / (2 * dx)
    # Left boundary (forward difference)
    u_xx[0] = (u[2] - 2 * u[1] + u[0]) / dx ** 2
    u_x[0] = (-3 * u[0] + 4 * u[1] - u[2]) / (2 * dx)
    # Right boundary (backward difference)
    u_xx[-1] = (u[-3] - 2 * u[-2] + u[-1]) / dx ** 2
    u_x[-1] = (3 * u[-1] - 4 * u[-2] + u[-3]) / (2 * dx)
    residual = -eps * u_xx + u_x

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
