import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    # FEM order
    fem_order = plan.get("spatial_discretization", {}).get("order", 2)
    fem_order = int(fem_order) if fem_order is not None else 2
    # PDE parameter
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # Dirichlet BCs
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # 1D mesh for quadratic FEM: nodes at element vertices and midpoints
    N_elem = Nx - 1
    # Uniform mesh of Nx vertices
    x_nodes = np.linspace(x_min, x_max, Nx)
    # For quadratic elements, add midpoints
    x_mid = (x_nodes[:-1] + x_nodes[1:]) / 2
    x_fem = np.empty(N_elem * 2 + 1)
    x_fem[0::2] = x_nodes
    x_fem[1::2] = x_mid
    # Remove duplicate at the end if present
    if x_fem[-1] > x_max:
        x_fem = x_fem[:-1]
    x = x_fem
    Np = len(x)
    # Map: for each element, indices of its 3 local nodes in global node array
    elem_conn = np.zeros((N_elem, 3), dtype=int)
    for e in range(N_elem):
        elem_conn[e, 0] = 2 * e
        elem_conn[e, 1] = 2 * e + 2
        elem_conn[e, 2] = 2 * e + 1
    # --- Assemble global stiffness matrix and load vector ---
    A = np.zeros((Np, Np))
    b = np.zeros(Np)
    # Reference element: xi in [-1,1]
    # Quadrature points and weights for 3-point Gauss-Legendre
    xi_q = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
    w_q = np.array([5/9, 8/9, 5/9])
    # Basis functions and derivatives at quadrature points
    def phi(i, xi):
        if i == 0:
            return 0.5 * xi * (xi - 1)
        elif i == 1:
            return 0.5 * xi * (xi + 1)
        elif i == 2:
            return 1 - xi**2
    def dphi(i, xi):
        if i == 0:
            return xi - 0.5
        elif i == 1:
            return xi + 0.5
        elif i == 2:
            return -2 * xi
    # Loop over elements
    for e in range(N_elem):
        # Local-to-global map
        nodes = elem_conn[e]
        x_e = x[nodes]
        # Element size
        h_e = x_e[1] - x_e[0]
        # Local stiffness matrix
        A_e = np.zeros((3, 3))
        b_e = np.zeros(3)
        # Loop over quadrature points
        for q in range(3):
            xi = xi_q[q]
            w = w_q[q]
            # Mapping: x = 0.5*(x1-x0)*xi + 0.5*(x1+x0)
            dx_dxi = (x_e[1] - x_e[0]) / 2
            jac = dx_dxi
            # Evaluate basis and derivatives at xi
            phi_vals = np.array([phi(i, xi) for i in range(3)])
            dphi_vals = np.array([dphi(i, xi) for i in range(3)])
            # Chain rule: dphi/dx = dphi/dxi * dxi/dx
            dphi_dx = dphi_vals / jac
            # Convection-diffusion bilinear form
            for i in range(3):
                for j in range(3):
                    # -eps * dphi_i/dx * dphi_j/dx + phi_i * dphi_j/dx
                    A_e[i, j] += (
                        (-eps * dphi_dx[i] * dphi_dx[j] + phi_vals[i] * dphi_dx[j])
                        * jac * w
                    )
        # Assemble into global matrix
        for i_local, i_global in enumerate(nodes):
            for j_local, j_global in enumerate(nodes):
                A[i_global, j_global] += A_e[i_local, j_local]
    # --- Apply Dirichlet boundary conditions ---
    # Find indices for x=0 and x=1
    tol = 1e-12
    left_idx = np.argmin(np.abs(x - x_min))
    right_idx = np.argmin(np.abs(x - x_max))
    # Dirichlet BCs: u(left_idx)=u0, u(right_idx)=u1
    for idx, val in [(left_idx, u0), (right_idx, u1)]:
        A[idx, :] = 0.0
        A[idx, idx] = 1.0
        b[idx] = val
    # --- Solve linear system ---
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: regularize diagonal if singular
        A[np.diag_indices_from(A)] += 1e-12
        u = np.linalg.solve(A, b)
    # --- Residual computation ---
    # Compute discrete residual: r = A u - b
    residual = A @ u - b
    # --- Output formatting ---
    coords = {"x": x}
    t_array = np.array([0.0])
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
