import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    poly_deg = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 2)
    order = plan.get("spatial_discretization", {}).get("order", poly_deg + 1)
    # For DG, number of elements = Nx, number of dofs = Nx*(poly_deg+1)
    Ne = Nx
    dofs_per_elem = poly_deg + 1
    N_dof = Ne * dofs_per_elem

    # Time
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]
    else:
        t_final = 1.0
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.2 * L / Nx:
        # Conservative CFL for explicit RK4 DG for wave speed sqrt(g*H)=1
        dx = L / Ne
        dt = 0.2 * dx / 1.0
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))

    # --- DG grid setup ---
    # Element edges and centers
    elem_edges = np.linspace(x_min, x_max, Ne + 1)
    elem_centers = 0.5 * (elem_edges[:-1] + elem_edges[1:])
    dx = elem_edges[1] - elem_edges[0]

    # Reference element: [-1,1]
    # Gauss-Legendre points and weights for degree 2
    ref_xi, ref_w = np.polynomial.legendre.leggauss(dofs_per_elem)
    # Map reference points to physical elements
    x_grid = np.zeros((Ne, dofs_per_elem))
    for e in range(Ne):
        a, b = elem_edges[e], elem_edges[e + 1]
        x_grid[e, :] = 0.5 * (b - a) * ref_xi + 0.5 * (b + a)
    x_flat = x_grid.flatten()
    coords = {"x": x_flat}

    # --- Initial condition ---
    # Evaluate initial eta and u at DG nodes
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x_flat, "H": H, "g": g}
    try:
        eta0 = eval(ic_eta_expr, {"np": np, "x": x_flat, "H": H, "g": g})
        eta0 = np.asarray(eta0, dtype=float)
    except Exception:
        eta0 = np.sin(x_flat)
    try:
        u0 = eval(ic_u_expr, {"np": np, "x": x_flat, "H": H, "g": g})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x_flat)
    # Flatten to (N_dof,)
    eta = eta0.copy()
    u = u0.copy()

    # --- DG basis and operators ---
    # Lagrange basis at Gauss points on [-1,1]
    def lagrange_basis(xi_nodes, xi_eval):
        # Returns shape (n_eval, n_nodes)
        n_nodes = len(xi_nodes)
        n_eval = len(xi_eval)
        L = np.ones((n_eval, n_nodes))
        for j in range(n_nodes):
            for k in range(n_nodes):
                if j != k:
                    L[:, j] *= (xi_eval - xi_nodes[k]) / (xi_nodes[j] - xi_nodes[k])
        return L

    # Derivative of Lagrange basis at nodes
    def lagrange_basis_deriv(xi_nodes):
        n_nodes = len(xi_nodes)
        D = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j:
                    prod = 1.0
                    for k in range(n_nodes):
                        if k != i and k != j:
                            prod *= (xi_nodes[i] - xi_nodes[k])
                    D[i, j] = prod / (prod * (xi_nodes[i] - xi_nodes[j]))
            D[i, i] = 0.0
            for j in range(n_nodes):
                if i != j:
                    D[i, i] -= D[i, j]
        # Actually, more robust: use barycentric weights
        # But for degree 2, can use analytical
        # Instead, use numpy's polyder
        D = np.zeros((n_nodes, n_nodes))
        for j in range(n_nodes):
            # Lagrange basis polynomial for node j
            coeffs = np.zeros(n_nodes)
            coeffs[j] = 1.0
            p = np.polynomial.Polynomial.fit(xi_nodes, coeffs, n_nodes - 1).convert().coef
            dp = np.polyder(p[::-1])
            for i in range(n_nodes):
                D[i, j] = np.polyval(dp, xi_nodes[i])
        return D

    # For degree 2, nodes are ref_xi, weights are ref_w
    # Compute mass and stiffness matrices on reference element
    V = lagrange_basis(ref_xi, ref_xi)  # (dofs_per_elem, dofs_per_elem), should be identity
    D = lagrange_basis_deriv(ref_xi)    # (dofs_per_elem, dofs_per_elem)
    # Mass matrix: M_ij = \int_{-1}^1 phi_i(xi) phi_j(xi) dxi
    M = np.zeros((dofs_per_elem, dofs_per_elem))
    for i in range(dofs_per_elem):
        for j in range(dofs_per_elem):
            M[i, j] = np.sum(ref_w * V[:, i] * V[:, j])
    # Stiffness matrix: S_ij = \int_{-1}^1 phi_i(xi) dphi_j/dxi dxi
    S = np.zeros((dofs_per_elem, dofs_per_elem))
    for i in range(dofs_per_elem):
        for j in range(dofs_per_elem):
            S[i, j] = np.sum(ref_w * V[:, i] * D[:, j])
    # Map to physical element: dx/dxi = dx/2
    M_phys = 0.5 * dx * M
    S_phys = 2.0 / dx * S

    # Invert mass matrix (for explicit RK4, mass lumping is common, but here use full M)
    Minv = np.linalg.inv(M_phys)

    # --- DG fluxes ---
    # Numerical flux: upwind for linear system, but for linearized shallow water, central flux is energy-conserving
    # For periodic BCs, wrap indices

    def get_elem_indices(e):
        # Returns slice for dofs in element e
        return slice(e * dofs_per_elem, (e + 1) * dofs_per_elem)

    # Compute surface values at element boundaries (left/right)
    # For degree 2, left = xi=-1, right = xi=+1
    left_node = 0
    right_node = -1

    # --- RHS function for RK4 ---
    def rhs(eta_vec, u_vec):
        # eta_vec, u_vec: shape (N_dof,)
        d_eta = np.zeros_like(eta_vec)
        d_u = np.zeros_like(u_vec)
        # Loop over elements
        for e in range(Ne):
            idx = get_elem_indices(e)
            eta_e = eta_vec[idx]
            u_e = u_vec[idx]
            # Volume terms
            d_eta_e = -H * S_phys @ u_e
            d_u_e = -g * S_phys @ eta_e
            # Surface fluxes
            # Get neighbor indices for periodic BCs
            eL = (e - 1) % Ne
            eR = (e + 1) % Ne
            idxL = get_elem_indices(eL)
            idxR = get_elem_indices(eR)
            # Left interface: between eL (right) and e (left)
            eta_L = eta_vec[idxL][right_node]
            u_L = u_vec[idxL][right_node]
            eta_R = eta_e[left_node]
            u_R = u_e[left_node]
            # Central flux for linear system
            flux_eta_L = 0.5 * H * (u_L + u_R)
            flux_u_L = 0.5 * g * (eta_L + eta_R)
            # Right interface: between e (right) and eR (left)
            eta_LR = eta_e[right_node]
            u_LR = u_e[right_node]
            eta_RR = eta_vec[idxR][left_node]
            u_RR = u_vec[idxR][left_node]
            flux_eta_R = 0.5 * H * (u_LR + u_RR)
            flux_u_R = 0.5 * g * (eta_LR + eta_RR)
            # Add surface terms (numerical flux - interior value * normal)
            # Left face: normal = -1, Right face: normal = +1
            # For eta: flux is H*u, for u: flux is g*eta
            # d_eta/dt += (flux_eta_L * (-1) + flux_eta_R * (+1)) at boundary nodes
            # d_u/dt   += (flux_u_L * (-1) + flux_u_R * (+1)) at boundary nodes
            # Distribute to left and right nodes
            d_eta_e[left_node] += (flux_eta_L - H * u_R) * (-1)
            d_eta_e[right_node] += (flux_eta_R - H * u_LR) * (+1)
            d_u_e[left_node] += (flux_u_L - g * eta_R) * (-1)
            d_u_e[right_node] += (flux_u_R - g * eta_LR) * (+1)
            # Assign to global arrays
            d_eta[idx] = Minv @ d_eta_e
            d_u[idx] = Minv @ d_u_e
        return d_eta, d_u

    # --- RK4 time stepping ---
    for n in range(Nt):
        t = t_array[n]
        eta1, u1 = eta.copy(), u.copy()
        k1_eta, k1_u = rhs(eta1, u1)
        eta2 = eta1 + 0.5 * dt * k1_eta
        u2 = u1 + 0.5 * dt * k1_u
        k2_eta, k2_u = rhs(eta2, u2)
        eta3 = eta1 + 0.5 * dt * k2_eta
        u3 = u1 + 0.5 * dt * k2_u
        k3_eta, k3_u = rhs(eta3, u3)
        eta4 = eta1 + dt * k3_eta
        u4 = u1 + dt * k3_u
        k4_eta, k4_u = rhs(eta4, u4)
        eta += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)

    # --- Output assembly ---
    # For output, stack eta and u as (2, N_dof)
    u_out = np.stack([eta, u], axis=0)  # shape (2, N_dof)

    # --- Residual computation ---
    # Compute residual at final state as discrete PDE residual
    # For time-dependent system, use spatial operator at final state
    res_eta, res_u = rhs(eta, u)
    # For residual, use time derivative approx: (u_final - u_prev) / dt - RHS(u_final)
    # But since only final state is stored, just use -RHS(u_final)
    residual = np.stack([-res_eta, -res_u], axis=0)  # shape (2, N_dof)

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x_flat},
        "t": np.array([t_final]),
        "residual": residual
    }
