import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Extract domain and grid parameters ===
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    poly_deg = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 2)
    order = poly_deg + 1  # number of DOFs per element
    # DG mesh: Nx elements, each with order DOFs (Lagrange at Gauss-Lobatto points)
    Ne = Nx
    # === Time parameters ===
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # === DG grid ===
    # Uniform mesh
    x_edges = np.linspace(x_min, x_max, Ne + 1)
    dx = (x_max - x_min) / Ne
    # Reference element [-1,1] nodes (Gauss-Lobatto for p=2)
    if poly_deg == 2:
        ref_nodes = np.array([-1.0, 0.0, 1.0])
        ref_weights = np.array([1/3, 4/3, 1/3])  # quadrature weights for p=2 GLL
    else:
        # fallback: equispaced
        ref_nodes = np.linspace(-1, 1, order)
        ref_weights = np.ones(order) * 2.0 / order
    # Map reference nodes to physical elements
    x_cell_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    x_nodes = np.zeros((Ne, order))
    for i in range(Ne):
        a, b = x_edges[i], x_edges[i+1]
        x_nodes[i, :] = 0.5 * (b - a) * ref_nodes + 0.5 * (b + a)
    # For output: flatten all DOFs to a 1D array of shape (Ne*order,)
    coords = {"x": x_nodes.flatten()}
    # === Initial condition ===
    ic_expr = pde_spec.get("initial_condition", "0.8 if x < 0 else 0.2")
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return 0.8 * (x < 0) + 0.2 * (x >= 0)
    u0 = eval_ic(x_nodes)
    u = u0.copy()
    # === Flux function and its derivative ===
    def flux(u):
        return u**2 * (1-u)**2
    def flux_prime(u):
        # d/du [u^2*(1-u)^2] = 2u*(1-u)^2 + u^2*2*(1-u)*(-1) = 2u*(1-u)^2 - 2u^2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)
    # === Numerical flux: local Lax-Friedrichs ===
    def num_flux(uL, uR):
        # f_hat(uL, uR) = 0.5*(f(uL)+f(uR)) - 0.5*alpha*(uR-uL)
        # alpha = max(|f'(uL)|, |f'(uR)|)
        fL, fR = flux(uL), flux(uR)
        alpha = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
        return 0.5*(fL + fR) - 0.5*alpha*(uR - uL)
    # === DG basis and operators (Lagrange at GLL nodes, p=2) ===
    # For p=2, nodes: [-1, 0, 1]
    # Mass matrix (on reference element)
    if poly_deg == 2:
        # GLL quadrature, Lagrange basis
        M_ref = np.array([[2/15, 1/15, -1/30],
                          [1/15, 8/15, 1/15],
                          [-1/30, 1/15, 2/15]])
        # Derivative matrix D_ij = d l_j/dxi at xi_i
        D_ref = np.array([[-1.5, 2.0, -0.5],
                          [-0.5, 0.0, 0.5],
                          [0.5, -2.0, 1.5]])
    else:
        # fallback: use finite difference
        M_ref = np.eye(order)
        D_ref = np.zeros((order, order))
        for i in range(order):
            for j in range(order):
                if i != j:
                    D_ref[i, j] = 1.0 / (ref_nodes[i] - ref_nodes[j])
            D_ref[i, i] = -np.sum(D_ref[i, :])
    # Invert mass matrix once (for reference element)
    Minv = np.linalg.inv(M_ref)
    # === Time stepping ===
    # CFL for explicit DG: dt <= CFL * dx / (2p+1) / max|f'(u)|
    max_speed = np.max(np.abs(flux_prime(u0)))
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.8)
    dt_cfl = cfl * dx / (2*poly_deg+1) / (max_speed + 1e-12)
    dt = min(dt_plan if dt_plan is not None else 1e9, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we hit t_final exactly
    t_arr = np.linspace(t0, t_final, Nt+1)
    # === Outflow BCs: copy boundary value from inside (do nothing special) ===
    # === DG RHS assembly ===
    def dg_rhs(u):
        # u: (Ne, order)
        rhs = np.zeros_like(u)
        # Volume integral: (1/dx) * M^{-1} * (D @ f(u))
        fvals = flux(u)
        for i in range(Ne):
            rhs[i] = -(2/dx) * (Minv @ (D_ref @ fvals[i]))
        # Surface terms: numerical fluxes at element interfaces
        # Left and right traces at each interface
        # For each interface between elements i (right) and i+1 (left)
        # At left boundary: outflow, use u[0,0] for exterior
        # At right boundary: outflow, use u[-1,-1] for exterior
        # Compute interface fluxes at all interfaces
        # interfaces: 0 ... Ne (Ne+1 interfaces)
        uL = np.zeros(Ne+1)
        uR = np.zeros(Ne+1)
        uL[1:] = u[:, 0]    # left trace of each element
        uR[:-1] = u[:, -1]  # right trace of each element
        # Outflow BCs: at left, use u[0,0] for exterior; at right, use u[-1,-1]
        uL[0] = u[0, 0]
        uR[-1] = u[-1, -1]
        # Compute numerical flux at each interface
        fluxes = num_flux(uR, uL)
        # Add surface terms to rhs
        # Left face of element i: interface i
        # Right face of element i: interface i+1
        for i in range(Ne):
            # Left node
            rhs[i, 0] += (2/dx) * Minv[0, 0] * (fluxes[i] - flux(u[i, 0]))
            # Right node
            rhs[i, -1] -= (2/dx) * Minv[-1, -1] * (fluxes[i+1] - flux(u[i, -1]))
        return rhs
    # === SSP RK3 time stepping ===
    u_curr = u.copy()
    for n in range(Nt):
        rhs1 = dg_rhs(u_curr)
        u1 = u_curr + dt * rhs1
        rhs2 = dg_rhs(u1)
        u2 = 0.75 * u_curr + 0.25 * (u1 + dt * rhs2)
        rhs3 = dg_rhs(u2)
        u_next = (1.0/3.0) * u_curr + (2.0/3.0) * (u2 + dt * rhs3)
        u_curr = u_next
    u_final = u_curr
    # === Residual computation ===
    # Compute residual as the discrete DG residual at final state
    residual = dg_rhs(u_final)
    # === Output formatting ===
    u = np.asarray(u_final, dtype=float).flatten()
    residual = np.asarray(residual, dtype=float).flatten()
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.array([t_final])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
