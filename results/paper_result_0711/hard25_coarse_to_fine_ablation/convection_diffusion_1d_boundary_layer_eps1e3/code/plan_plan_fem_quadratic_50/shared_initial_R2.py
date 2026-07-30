import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0]
    x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # FEM order
    order = plan.get("spatial_discretization", {}).get("order", 2)
    if order is None:
        order = 2
    # PDE parameter
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # 1D steady problem, so t is just [0.0]
    t = np.array([0.0])

    # --- Mesh generation ---
    # For quadratic FEM: number of elements = Nx, number of nodes = 2*Nx + 1
    num_elem = Nx
    num_nodes = 2 * num_elem + 1
    x = np.linspace(x_min, x_max, num_nodes)
    coords = {"x": x}

    # --- Assembly of global matrices ---
    # Local element matrices for quadratic Lagrange elements on reference [-1,1]
    # Reference element: nodes at xi = [-1, 0, 1]
    # Shape functions: phi0(xi), phi1(xi), phi2(xi)
    # dphi/dxi at quadrature points
    # Use 3-point Gauss quadrature for accuracy

    # Quadrature points and weights on [-1,1]
    quad_pts = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
    quad_wts = np.array([5/9, 8/9, 5/9])

    # Shape functions and derivatives at quadrature points
    def shape_funcs(xi):
        # xi: array of points
        phi0 = 0.5 * xi * (xi - 1)
        phi1 = (1 - xi**2)
        phi2 = 0.5 * xi * (xi + 1)
        return np.vstack([phi0, phi1, phi2])

    def shape_func_derivs(xi):
        # dphi/dxi
        dphi0 = xi - 0.5
        dphi1 = -2 * xi
        dphi2 = xi + 0.5
        return np.vstack([dphi0, dphi1, dphi2])

    # Global stiffness and convection matrices
    K = np.zeros((num_nodes, num_nodes))
    C = np.zeros((num_nodes, num_nodes))
    F = np.zeros(num_nodes)

    # Loop over elements
    for e in range(num_elem):
        # Local node indices
        n0 = 2 * e
        n1 = 2 * e + 1
        n2 = 2 * e + 2
        nodes = [n0, n1, n2]
        # Local coordinates
        x_e = x[nodes]
        # Element length
        h_e = x_e[2] - x_e[0]
        # Map quadrature points to physical element
        xi = quad_pts
        w = quad_wts
        # Compute shape functions and derivatives at quad points
        phi = shape_funcs(xi)  # shape: (3, nq)
        dphi_dxi = shape_func_derivs(xi)  # shape: (3, nq)
        # dx/dxi = h_e/2
        dx_dxi = h_e / 2
        dphi_dx = dphi_dxi / dx_dxi  # shape: (3, nq)
        # Loop over quadrature points
        for q in range(len(xi)):
            wq = w[q]
            # Jacobian
            J = dx_dxi
            # Local stiffness and convection contributions
            # Stiffness: eps * dphi_i/dx * dphi_j/dx
            # Convection: phi_i * dphi_j/dx
            for i in range(3):
                for j in range(3):
                    K[nodes[i], nodes[j]] += eps * dphi_dx[i, q] * dphi_dx[j, q] * J * wq
                    C[nodes[i], nodes[j]] += phi[i, q] * dphi_dx[j, q] * J * wq
            # No source term

    # Assemble global system: -eps*K + C
    A = -K + C

    # --- Apply Dirichlet boundary conditions ---
    # u(0) = u0 at node 0, u(1) = u1 at node -1
    u_bc = np.zeros(num_nodes)
    u_bc[0] = u0
    u_bc[-1] = u1

    # Modify system: enforce Dirichlet BCs strongly
    # Zero out rows/cols, set diagonal to 1, rhs to value
    for idx, val in zip([0, num_nodes-1], [u0, u1]):
        A[idx, :] = 0.0
        A[:, idx] = 0.0
        A[idx, idx] = 1.0
        F[idx] = val

    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # Fallback: use least squares if singular
        u = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Residual computation ---
    # Compute residual r = -eps*u_xx + u_x at nodes (discrete)
    # Use central finite differences for interior, one-sided at boundaries
    residual = np.zeros_like(u)
    dx = x[1] - x[0]
    # Interior nodes
    for i in range(1, num_nodes-1):
        u_xx = (u[i-1] - 2*u[i] + u[i+1]) / dx**2
        u_x = (u[i+1] - u[i-1]) / (2*dx)
        residual[i] = -eps * u_xx + u_x
    # Boundaries: use one-sided differences
    # Left boundary (i=0)
    u_xx_0 = (2*u[0] - 5*u[1] + 4*u[2] - u[3]) / dx**2  # 4th order one-sided
    u_x_0 = (-3*u[0] + 4*u[1] - u[2]) / (2*dx)
    residual[0] = -eps * u_xx_0 + u_x_0
    # Right boundary (i=-1)
    u_xx_N = (2*u[-1] - 5*u[-2] + 4*u[-3] - u[-4]) / dx**2
    u_x_N = (3*u[-1] - 4*u[-2] + u[-3]) / (2*dx)
    residual[-1] = -eps * u_xx_N + u_x_N

    # --- Sanitize output ---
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
        "t": t,
        "residual": residual
    }
