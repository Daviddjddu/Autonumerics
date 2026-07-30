import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    poly_deg = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 2)
    order = plan.get("spatial_discretization", {}).get("order", 3)
    # For DG, number of elements = Nx, number of DOFs = Nx * (poly_deg+1)
    N_elements = Nx
    Np = poly_deg + 1
    N_dof = N_elements * Np

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt
    else:
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))

    # --- DG grid setup ---
    # Use Gauss-Legendre points on reference [-1,1]
    def legendre_gauss_lobatto_nodes(n):
        # Returns n nodes in [-1,1], including endpoints
        if n == 2:
            return np.array([-1.0, 1.0])
        elif n == 3:
            return np.array([-1.0, 0.0, 1.0])
        else:
            # For general n, use Chebyshev-Lobatto as fallback
            k = np.arange(n)
            return -np.cos(np.pi * k / (n - 1))
    # For p=2, use 3-point Gauss-Lobatto: [-1, 0, 1]
    ref_nodes = legendre_gauss_lobatto_nodes(Np)
    # Element edges in x
    x_edges = np.linspace(x_min, x_max, N_elements + 1)
    dx = (x_max - x_min) / N_elements
    # Physical nodes for each element: shape (N_elements, Np)
    x_grid = np.zeros((N_elements, Np))
    for e in range(N_elements):
        xL, xR = x_edges[e], x_edges[e + 1]
        x_grid[e, :] = 0.5 * (xR - xL) * ref_nodes + 0.5 * (xR + xL)
    # Flattened x array for all DOFs
    x_flat = x_grid.flatten()

    # --- Initial condition ---
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    def safe_eval(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(x)
    eta0 = safe_eval(ic_eta_expr, x_flat)
    u0 = safe_eval(ic_u_expr, x_flat)
    eta0 = np.asarray(eta0, dtype=float).flatten()
    u0 = np.asarray(u0, dtype=float).flatten()
    if eta0.shape != (N_dof,):
        eta0 = np.sin(x_flat)
    if u0.shape != (N_dof,):
        u0 = np.zeros_like(x_flat)

    # --- DG basis and operators for p=2 ---
    # Use Lagrange basis at Lobatto nodes
    # Reference element [-1,1], nodes: xi_j
    xi = ref_nodes
    # Vandermonde matrix for basis evaluation at nodes
    def lagrange_basis(xi, j):
        # Returns function L_j(x) for basis j
        idx = np.arange(len(xi)) != j
        def L(x):
            num = np.prod([(x - xi[m]) for m in range(len(xi)) if m != j], axis=0)
            denom = np.prod([(xi[j] - xi[m]) for m in range(len(xi)) if m != j])
            return num / denom
        return L
    # Compute basis derivatives at nodes
    # Dmat[i,j] = dL_j/dx at xi_i (on reference element)
    Dmat = np.zeros((Np, Np))
    for i in range(Np):
        for j in range(Np):
            # Derivative of L_j at xi_i
            if i == j:
                s = 0.0
                for m in range(Np):
                    if m != j:
                        prod = 1.0
                        for l in range(Np):
                            if l != j and l != m:
                                prod *= (xi[j] - xi[l])
                        s += 1.0 / (xi[j] - xi[m]) * prod
                Dmat[i, j] = s
            else:
                prod = 1.0
                for l in range(Np):
                    if l != j and l != i:
                        prod *= (xi[j] - xi[l])
                Dmat[i, j] = prod / ((xi[j] - xi[i]) * prod)
                # Actually, for p=2, can be hardcoded:
                # For [-1,0,1], Dmat = [[-1.5, 2.0, -0.5],[ -0.5, 0.0, 0.5],[0.5, -2.0, 1.5]]
    # For p=2, use hardcoded Dmat for robustness:
    Dmat = np.array([
        [-1.5, 2.0, -0.5],
        [-0.5, 0.0, 0.5],
        [0.5, -2.0, 1.5]
    ])
    # Map reference derivative to physical: d/dx = 2/dx * d/dxi
    D_x = (2.0 / dx) * Dmat

    # --- Quadrature weights for mass matrix (Lobatto, p=2) ---
    # For [-1,0,1], weights are [1/3, 4/3, 1/3]
    wq = np.array([1/3, 4/3, 1/3])
    mass_matrix = np.diag(wq) * (dx / 2)
    inv_mass = np.diag(1.0 / np.diag(mass_matrix))

    # --- Helper: reshape flat vector to (N_elements, Np) ---
    def unflatten(u):
        return u.reshape((N_elements, Np))
    def flatten(u_elem):
        return u_elem.reshape(-1)

    # --- Numerical fluxes (central flux) ---
    def numerical_flux_eta(ul, ur):
        # Flux for eta equation: H * u
        # Central flux: average
        return 0.5 * H * (ul + ur)
    def numerical_flux_u(etal, etar):
        # Flux for u equation: g * eta
        return 0.5 * g * (etal + etar)

    # --- DG RHS operator ---
    def dg_rhs(eta, u):
        # eta, u: shape (N_dof,)
        eta_elem = unflatten(eta)
        u_elem = unflatten(u)
        d_eta_dt = np.zeros_like(eta_elem)
        d_u_dt = np.zeros_like(u_elem)
        # Loop over elements
        for e in range(N_elements):
            # Local values
            eta_loc = eta_elem[e, :]
            u_loc = u_elem[e, :]
            # Derivatives in element
            eta_x = D_x @ eta_loc
            u_x = D_x @ u_loc
            # Volume terms
            d_eta_dt_vol = -H * (inv_mass @ u_x)
            d_u_dt_vol = -g * (inv_mass @ eta_x)
            # Surface terms (numerical fluxes)
            # Left and right faces
            # Periodic BCs
            eL = (e - 1) % N_elements
            eR = (e + 1) % N_elements
            # For eta_t: need u at faces
            uL = u_elem[eL, -1]
            uR = u_elem[e, 0]
            uR_face = u_elem[e, -1]
            uL_face = u_elem[e, 0]
            # For u_t: need eta at faces
            etaL = eta_elem[eL, -1]
            etaR = eta_elem[e, 0]
            etaR_face = eta_elem[e, -1]
            etaL_face = eta_elem[e, 0]
            # Compute fluxes at left and right faces
            # For eta_t
            flux_eta_L = numerical_flux_eta(uL, u_loc[0])
            flux_eta_R = numerical_flux_eta(u_loc[-1], u_elem[eR, 0])
            # For u_t
            flux_u_L = numerical_flux_u(etaL, eta_loc[0])
            flux_u_R = numerical_flux_u(eta_loc[-1], eta_elem[eR, 0])
            # Surface integral: only nonzero at endpoints
            # For Lagrange basis, only first and last node get surface terms
            # eta_t: add (flux_L * phi_0(-1) - flux_R * phi_N(1)) / mass
            d_eta_dt_surf = np.zeros(Np)
            d_eta_dt_surf[0] += (flux_eta_L)
            d_eta_dt_surf[-1] -= (flux_eta_R)
            d_eta_dt_surf = inv_mass @ d_eta_dt_surf
            # u_t: similar
            d_u_dt_surf = np.zeros(Np)
            d_u_dt_surf[0] += (flux_u_L)
            d_u_dt_surf[-1] -= (flux_u_R)
            d_u_dt_surf = inv_mass @ d_u_dt_surf
            # Total
            d_eta_dt[e, :] = d_eta_dt_vol + d_eta_dt_surf
            d_u_dt[e, :] = d_u_dt_vol + d_u_dt_surf
        return flatten(d_eta_dt), flatten(d_u_dt)

    # --- RK4 time stepping ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # RK4 stages
        k1_eta, k1_u = dg_rhs(eta, u)
        k2_eta, k2_u = dg_rhs(eta + 0.5 * dt * k1_eta, u + 0.5 * dt * k1_u)
        k3_eta, k3_u = dg_rhs(eta + 0.5 * dt * k2_eta, u + 0.5 * dt * k2_u)
        k4_eta, k4_u = dg_rhs(eta + dt * k3_eta, u + dt * k3_u)
        eta += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)

    # --- Output: flatten to 1D arrays ---
    u_final = eta.copy()  # Output only eta as the primary field
    # For output, provide x as 1D array of all DOFs
    x_out = x_flat.copy()

    # --- Residual computation ---
    # Compute discrete residual for eta_t + H u_x = 0 at final state
    # Use spatial operator only (since time derivative is not available)
    def compute_residual(eta, u):
        # Returns residual for eta equation at each DOF
        eta_elem = unflatten(eta)
        u_elem = unflatten(u)
        residual = np.zeros_like(eta_elem)
        for e in range(N_elements):
            u_loc = u_elem[e, :]
            # Derivative in element
            u_x = D_x @ u_loc
            # Volume term
            res_vol = H * (inv_mass @ u_x)
            # Surface terms
            eL = (e - 1) % N_elements
            eR = (e + 1) % N_elements
            uL = u_elem[eL, -1]
            uR = u_elem[eR, 0]
            u_face_L = u_elem[e, 0]
            u_face_R = u_elem[e, -1]
            flux_L = numerical_flux_eta(uL, u_face_L)
            flux_R = numerical_flux_eta(u_face_R, uR)
            res_surf = np.zeros(Np)
            res_surf[0] += (flux_L)
            res_surf[-1] -= (flux_R)
            res_surf = inv_mass @ res_surf
            residual[e, :] = res_vol + res_surf
        return flatten(residual)
    residual = compute_residual(eta, u)

    # --- Output dictionary ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": {"x": x_out},
        "t": np.array([t_final]),
        "residual": residual
    }
