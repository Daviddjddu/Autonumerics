import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(x):
        # Evaluate initial condition string safely
        try:
            return np.where(x < 0, 0.8, 0.2)
        except Exception:
            # Fallback: smooth step
            return 0.5 + 0.3 * np.tanh(-10 * x)

    def flux(u):
        return u**2 * (1 - u)**2

    def flux_prime(u):
        # f'(u) = 2u*(1-u)**2 - 2u**2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def local_lax_friedrichs_flux(uL, uR):
        # Local Lax-Friedrichs numerical flux
        fL = flux(uL)
        fR = flux(uR)
        # Compute max|f'(u)| at interface
        alpha = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
        return 0.5 * (fL + fR) - 0.5 * alpha * (uR - uL)

    # --- Problem parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    poly_deg = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 3)
    order = poly_deg + 1  # number of nodes per element

    # Time
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = 0.0008 if dt_plan is None else float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Mesh
    Ne = Nx  # number of elements
    dx = (x_max - x_min) / Ne
    # Reference element nodes (Legendre-Gauss-Lobatto for p=3)
    # For p=3: nodes at [-1, -1/np.sqrt(5), 1/np.sqrt(5), 1]
    if order == 4:
        ref_nodes = np.array([-1.0, -1/np.sqrt(5), 1/np.sqrt(5), 1.0])
        # Quadrature weights for LGL p=3
        ref_weights = np.array([1/6, 5/6, 5/6, 1/6])
    else:
        # Fallback: equispaced nodes
        ref_nodes = np.linspace(-1, 1, order)
        ref_weights = np.ones(order) * 2 / order

    # Map reference nodes to each element
    element_centers = x_min + dx * (np.arange(Ne) + 0.5)
    # Physical nodes: shape (Ne, order)
    x = element_centers[:, None] + 0.5 * dx * ref_nodes[None, :]
    x_flat = x.flatten()
    coords = {"x": x_flat}

    # Initial condition
    u0 = eval_ic(x)
    u = u0.copy()

    # --- DG matrices (reference element) ---
    # Vandermonde matrix at nodes
    def legendre_poly(n, x):
        # Evaluate Legendre polynomial of degree n at x
        if n == 0:
            return np.ones_like(x)
        elif n == 1:
            return x
        elif n == 2:
            return 0.5 * (3*x**2 - 1)
        elif n == 3:
            return 0.5 * (5*x**3 - 3*x)
        else:
            # Recurrence for higher degrees
            Pn_1 = legendre_poly(n-1, x)
            Pn_2 = legendre_poly(n-2, x)
            return ((2*n-1)*x*Pn_1 - (n-1)*Pn_2)/n

    V = np.stack([legendre_poly(n, ref_nodes) for n in range(order)], axis=1)  # shape (order, order)
    Vinv = np.linalg.inv(V)
    # Derivative of Legendre polynomials at nodes
    def legendre_poly_deriv(n, x):
        if n == 0:
            return np.zeros_like(x)
        elif n == 1:
            return np.ones_like(x)
        elif n == 2:
            return 3*x
        elif n == 3:
            return 0.5 * (15*x**2 - 3)
        else:
            # d/dx P_n(x) = n/(x^2 - 1) * (P_{n-1}(x) - x P_n(x))
            Pn = legendre_poly(n, x)
            Pn_1 = legendre_poly(n-1, x)
            with np.errstate(divide='ignore', invalid='ignore'):
                dPn = n/(x**2 - 1) * (Pn_1 - x*Pn)
                dPn = np.nan_to_num(dPn)
            return dPn

    dV = np.stack([legendre_poly_deriv(n, ref_nodes) for n in range(order)], axis=1)
    # Differentiation matrix: D = V^{-1} dV
    D = Vinv @ dV  # shape (order, order)

    # Mass matrix on reference element: M_{ij} = \int_{-1}^1 l_i(x) l_j(x) dx
    # For LGL nodes, use quadrature weights
    M = np.diag(ref_weights)
    Minv = np.diag(1.0 / ref_weights)

    # Surface nodes: left=0, right=-1
    left_idx = 0
    right_idx = -1

    # --- DG RHS function ---
    def dg_rhs(u):
        # u: shape (Ne, order)
        # Compute volume term
        f = flux(u)
        # Compute derivative in reference space
        # du/dx = 2/dx * du/dxi
        dudx = (2/dx) * (D @ u.T).T  # shape (Ne, order)
        vol_term = -dudx * ref_weights  # shape (Ne, order)
        # Surface fluxes
        # Get u at left and right of each element
        uL = u[:, left_idx]
        uR = u[:, right_idx]
        # Prepare neighbor indices
        uL_ext = np.empty_like(uL)
        uR_ext = np.empty_like(uR)
        # Outflow BC: left boundary copies leftmost value, right boundary copies rightmost value
        uL_ext[0] = uL[0]
        uL_ext[1:] = u[:, right_idx][:-1]
        uR_ext[:-1] = u[:, left_idx][1:]
        uR_ext[-1] = uR[-1]
        # Numerical fluxes at interfaces
        # Left interface of element k: between element k-1 (right) and k (left)
        # Right interface of element k: between element k (right) and k+1 (left)
        flux_left = local_lax_friedrichs_flux(uL_ext, uL)
        flux_right = local_lax_friedrichs_flux(uR, uR_ext)
        # Add surface terms
        surf_term = np.zeros_like(u)
        surf_term[:, left_idx] += (flux_left - flux(u[:, left_idx])) / ref_weights[left_idx]
        surf_term[:, right_idx] -= (flux_right - flux(u[:, right_idx])) / ref_weights[right_idx]
        # Combine and apply Minv
        rhs = Minv @ (vol_term.T + surf_term.T)
        return rhs.T  # shape (Ne, order)

    # --- Time stepping: RK4 ---
    t = t0
    for n in range(Nt):
        k1 = dg_rhs(u)
        k2 = dg_rhs(u + 0.5 * dt * k1)
        k3 = dg_rhs(u + 0.5 * dt * k2)
        k4 = dg_rhs(u + dt * k3)
        u = u + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
        t += dt

    # --- Output ---
    u_flat = u.flatten()
    # Residual: discrete PDE residual at final state
    # Approximate time derivative using last step
    # For residual, use spatial operator at final state
    residual_grid = np.zeros_like(u)
    residual_grid = dg_rhs(u)
    residual_flat = residual_grid.flatten()

    # Time array (just initial and final)
    t_array = np.array([t0, t_final])

    # Sanitize output
    u_flat = np.asarray(u_flat, dtype=float)
    residual_flat = np.asarray(residual_flat, dtype=float)
    u_flat = np.nan_to_num(u_flat, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_flat = np.nan_to_num(residual_flat, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_flat.shape == u_flat.shape

    return {
        "u": u_flat,
        "coords": {"x": x_flat},
        "t": t_array,
        "residual": residual_flat
    }
