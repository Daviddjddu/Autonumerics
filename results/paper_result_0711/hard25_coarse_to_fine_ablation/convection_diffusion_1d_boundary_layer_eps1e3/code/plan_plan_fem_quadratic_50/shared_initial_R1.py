import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 1e-3))
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    order = plan.get("spatial_discretization", {}).get("order", 2)
    # For quadratic FEM, number of nodes = 2*N_elem + 1
    N_elem = Nx
    N_nodes = 2 * N_elem + 1
    # Mesh
    x = np.linspace(x_min, x_max, N_nodes)
    dx = (x_max - x_min) / N_elem
    coords = {"x": x}
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # No time
    t = np.array([0.0])

    # --- FEM assembly for -eps*u_xx + u_x = 0 ---
    # Quadratic Lagrange elements on uniform mesh
    # Local node positions in reference element [0,1]: xi = [0, 0.5, 1]
    # Basis functions: phi0(xi), phi1(xi), phi2(xi)
    # Precompute reference element matrices
    def reference_matrices():
        # Quadrature points and weights (3-point Gauss-Legendre)
        q_pts = np.array([0.1127016654, 0.5, 0.8872983346])
        q_wts = np.array([5/18, 8/18, 5/18])
        # Basis functions and derivatives at quadrature points
        phi = np.array([
            (1 - 2*q_pts)*(1 - q_pts),         # phi0
            4*q_pts*(1 - q_pts),               # phi1
            q_pts*(2*q_pts - 1)                # phi2
        ])
        dphi = np.array([
            -3 + 4*q_pts,                      # dphi0/dxi
            4 - 8*q_pts,                       # dphi1/dxi
            -1 + 4*q_pts                       # dphi2/dxi
        ])
        # Local matrices
        M_loc = np.zeros((3,3))
        K_loc = np.zeros((3,3))
        C_loc = np.zeros((3,3))
        for i in range(3):
            for j in range(3):
                # Mass matrix (not used here, but for completeness)
                M_loc[i,j] = np.sum(q_wts * phi[i] * phi[j])
                # Stiffness matrix (second derivative)
                K_loc[i,j] = np.sum(q_wts * dphi[i] * dphi[j])
                # Convection matrix (first derivative)
                C_loc[i,j] = np.sum(q_wts * phi[i] * dphi[j])
        return M_loc, K_loc, C_loc

    M_ref, K_ref, C_ref = reference_matrices()
    # Map from reference [0,1] to physical [x_e, x_e+1]
    # dx/dxi = h, so d/dx = (1/h) d/dxi
    # Integrals scale by h
    h = dx
    K_loc = (1/h) * K_ref * h  # (1/h) from d/dx, h from dx
    C_loc = C_ref              # d/dxi, but phi(x) is mapped, so d/dx = (1/h)d/dxi, but convection is u_x, so (1/h) * C_ref * h = C_ref
    # Actually, for convection, the correct scaling is:
    # int_{x_e}^{x_{e+1}} phi_i(x) d/dx phi_j(x) dx = int_0^1 phi_i(xi) d/dxi phi_j(xi) dxi
    # So C_loc is fine as is.

    # Assemble global matrix
    A = np.zeros((N_nodes, N_nodes))
    F = np.zeros(N_nodes)
    for e in range(N_elem):
        # Local to global mapping
        nodes = [2*e, 2*e+1, 2*e+2]
        # Local stiffness
        A_e = eps * K_loc + C_loc
        # Add to global
        for i in range(3):
            for j in range(3):
                A[nodes[i], nodes[j]] += A_e[i,j]
        # No source term

    # Apply Dirichlet BCs
    # u(0) = u0, u(1) = u1
    A[0,:] = 0.0
    A[0,0] = 1.0
    F[0] = u0
    A[-1,:] = 0.0
    A[-1,-1] = 1.0
    F[-1] = u1

    # Solve
    try:
        u = np.linalg.solve(A, F)
    except np.linalg.LinAlgError:
        # Fallback: use np.linalg.lstsq
        u = np.linalg.lstsq(A, F, rcond=None)[0]

    # --- Residual computation ---
    # Compute pointwise residual at nodes: r = -eps*u_xx + u_x
    # Use central finite differences for interior, one-sided at boundaries
    residual = np.zeros_like(u)
    # Interior nodes
    for i in range(1, N_nodes-1):
        u_x = (u[i+1] - u[i-1]) / (x[i+1] - x[i-1])
        u_xx = (u[i+1] - 2*u[i] + u[i-1]) / ((x[i+1] - x[i])*(x[i] - x[i-1]))
        residual[i] = -eps * u_xx + u_x
    # Left boundary (one-sided)
    u_x = (u[1] - u[0]) / (x[1] - x[0])
    u_xx = (u[2] - 2*u[1] + u[0]) / ((x[2] - x[1])*(x[1] - x[0]))
    residual[0] = -eps * u_xx + u_x
    # Right boundary (one-sided)
    u_x = (u[-1] - u[-2]) / (x[-1] - x[-2])
    u_xx = (u[-1] - 2*u[-2] + u[-3]) / ((x[-1] - x[-2])*(x[-2] - x[-3]))
    residual[-1] = -eps * u_xx + u_x

    # --- Output sanitation ---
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
