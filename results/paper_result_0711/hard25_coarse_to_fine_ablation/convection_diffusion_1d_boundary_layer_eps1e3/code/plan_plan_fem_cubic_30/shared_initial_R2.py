import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # FEM order
    order = plan.get("spatial_discretization", {}).get("order", 3)
    if order is None:
        order = 3
    # PDE parameter
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # BCs
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # No time dependence
    t = np.array([0.0])
    # --- Mesh generation ---
    # Uniform mesh with Nx elements, order+1 nodes per element, but shared nodes
    num_elem = Nx
    degree = order
    num_nodes = num_elem * degree + 1
    x = np.linspace(x_min, x_max, num_nodes)
    coords = {"x": x}
    # --- Element connectivity ---
    # Each element has (degree+1) nodes, with overlap
    elem_conn = []
    for e in range(num_elem):
        elem_conn.append(np.arange(e*degree, e*degree+degree+1))
    elem_conn = np.array(elem_conn)
    # --- Reference element quadrature and basis ---
    # Use Gauss-Legendre quadrature of order (degree+1)
    def gauss_legendre(n):
        return np.polynomial.legendre.leggauss(n)
    quad_n = degree+1
    q_pts, q_wts = gauss_legendre(quad_n)
    # Lagrange basis and derivatives at quadrature points
    def lagrange_basis_and_derivs(xi, degree):
        # xi: array of points to evaluate at
        # Returns shape (n_pts, degree+1) for basis and derivs
        nodes = np.linspace(-1, 1, degree+1)
        n_pts = len(xi)
        lvals = np.ones((n_pts, degree+1))
        dvals = np.zeros((n_pts, degree+1))
        for j in range(degree+1):
            for k in range(degree+1):
                if k != j:
                    lvals[:,j] *= (xi - nodes[k])/(nodes[j]-nodes[k])
            for i in range(n_pts):
                s = 0.0
                for k in range(degree+1):
                    if k != j:
                        prod = 1.0/(nodes[j]-nodes[k])
                        for m in range(degree+1):
                            if m != j and m != k:
                                prod *= (xi[i]-nodes[m])/(nodes[j]-nodes[m])
                        s += prod
                dvals[i,j] = s
        return lvals, dvals
    phi, dphi = lagrange_basis_and_derivs(q_pts, degree)
    # --- Assembly ---
    K = np.zeros((num_nodes, num_nodes))
    F = np.zeros(num_nodes)
    for e in range(num_elem):
        # Element node indices and coordinates
        nodes = elem_conn[e]
        xe = x[nodes]
        # Map from ref [-1,1] to physical [x0,x1]
        x0, x1 = xe[0], xe[-1]
        h = x1 - x0
        # Jacobian
        J = h/2
        # Evaluate basis and derivatives at quadrature points
        # dphi/dx = dphi/dxi * dxi/dx = dphi/dxi * 2/h
        dphi_dx = dphi * (2/h)
        # Element stiffness and convection matrices
        Ke = np.zeros((degree+1, degree+1))
        Ce = np.zeros((degree+1, degree+1))
        for i in range(degree+1):
            for j in range(degree+1):
                # Integrate: eps * dphi_i/dx * dphi_j/dx - phi_i * dphi_j/dx
                # Note: convection term is -eps*u_xx + u_x = 0
                # Weak form: integrate [eps u_x v_x + u_x v] dx
                # The convection term is u_x v, which is non-symmetric
                # So Ce[i,j] = \int phi_j'(x) * phi_i(x) dx
                # Use quadrature
                Ke[i,j] = eps * np.sum(q_wts * dphi_dx[:,j] * dphi_dx[:,i]) * J
                Ce[i,j] = np.sum(q_wts * dphi_dx[:,j] * phi[:,i]) * J
        # Local matrix: A = Ke + Ce
        Ae = Ke + Ce
        # No source term
        # Assemble into global matrix
        for i_local, i_global in enumerate(nodes):
            for j_local, j_global in enumerate(nodes):
                K[i_global, j_global] += Ae[i_local, j_local]
    # --- Apply Dirichlet BCs ---
    # u(0) = u0, u(1) = u1
    bc_nodes = [0, num_nodes-1]
    bc_vals_list = [u0, u1]
    for node, val in zip(bc_nodes, bc_vals_list):
        K[node,:] = 0.0
        K[node,node] = 1.0
        F[node] = val
    # --- Solve linear system ---
    try:
        u = np.linalg.solve(K, F)
    except np.linalg.LinAlgError:
        # Fallback: regularize
        K += 1e-12*np.eye(K.shape[0])
        u = np.linalg.solve(K, F)
    # --- Residual computation ---
    # Compute residual r = -eps*u_xx + u_x at nodes (finite difference approx)
    # Use central difference for interior, one-sided for boundaries
    residual = np.zeros_like(u)
    dx = np.diff(x)
    # For interior nodes
    for i in range(1, num_nodes-1):
        dxm = x[i] - x[i-1]
        dxp = x[i+1] - x[i]
        u_xx = 2*((u[i+1]-u[i])/dxp - (u[i]-u[i-1])/dxm)/(dxp+dxm)
        u_x = (u[i+1]-u[i-1])/(dxp+dxm)
        residual[i] = -eps*u_xx + u_x
    # Left boundary (one-sided)
    i = 0
    dxp = x[1]-x[0]
    dxpp = x[2]-x[1]
    u_xx = 2*((u[2]-u[1])/dxpp - (u[1]-u[0])/dxp)/(dxpp+dxp)
    u_x = (u[1]-u[0])/dxp
    residual[0] = -eps*u_xx + u_x
    # Right boundary (one-sided)
    i = num_nodes-1
    dxm = x[i]-x[i-1]
    dxmm = x[i-1]-x[i-2]
    u_xx = 2*((u[i]-u[i-1])/dxm - (u[i-1]-u[i-2])/dxmm)/(dxm+dxmm)
    u_x = (u[i]-u[i-1])/dxm
    residual[i] = -eps*u_xx + u_x
    # --- Output ---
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
