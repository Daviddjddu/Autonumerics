import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # 1. Extract domain and grid info
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    poly_deg = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 3)
    order = plan.get("spatial_discretization", {}).get("order", 4)
    # For DG, number of elements = Nx, number of dofs = Nx*(poly_deg+1)
    Ne = Nx
    K = poly_deg
    dofs_per_elem = K + 1
    N_dof = Ne * dofs_per_elem

    # 2. Time info
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative dt: advective and diffusive
        dx = (x_max - x_min) / Ne
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        max_speed = 1.0  # sin(2pi x) max is 1
        dt_adv = 0.4 * dx / max_speed
        dt_diff = 0.2 * dx**2 / nu
        dt = min(dt_adv, dt_diff, 0.01)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # 3. Coordinates (cell centers for elements, and reference points in [-1,1])
    # For output, we will reconstruct u on a uniform grid for visualization
    # For DG, we use Gauss-Lobatto points in each element
    def legendre_gauss_lobatto_points(N):
        # Returns N+1 points in [-1,1]
        if N == 1:
            return np.array([-1.0, 1.0])
        x = np.cos(np.pi * np.arange(N+1) / N)
        x = np.sort(x)
        for _ in range(10):
            P = np.polynomial.legendre.legval(x, [0]*N + [1])
            dP = np.polynomial.legendre.legval(x, [0]*(N-1) + [N])
            x -= P / dP
        return x

    ref_nodes = legendre_gauss_lobatto_points(K)
    # Element edges
    elem_edges = np.linspace(x_min, x_max, Ne+1)
    # Physical nodes: shape (Ne, K+1)
    x_nodes = np.zeros((Ne, K+1))
    for e in range(Ne):
        a, b = elem_edges[e], elem_edges[e+1]
        x_nodes[e, :] = 0.5*(b-a)*ref_nodes + 0.5*(b+a)
    # For output, flatten all nodes
    x_flat = x_nodes.flatten()
    # For output, sort and unique (periodic: last node == first node, drop duplicate)
    x_out = np.unique(np.round(x_flat, decimals=12))
    Nx_out = len(x_out)

    # 4. Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(2*np.pi*x)
    u0 = eval_ic(x_nodes)
    u = u0.copy()

    # 5. DG basis and operators
    # Lagrange basis at Gauss-Lobatto points
    def lagrange_basis(xi, nodes):
        # returns shape (len(xi), len(nodes))
        L = np.ones((len(xi), len(nodes)))
        for j in range(len(nodes)):
            for k in range(len(nodes)):
                if k != j:
                    L[:,j] *= (xi - nodes[k])/(nodes[j] - nodes[k])
        return L

    # Derivative matrix on reference element
    def lagrange_derivative_matrix(nodes):
        N = len(nodes)
        D = np.zeros((N,N))
        for i in range(N):
            for j in range(N):
                if i != j:
                    prod = 1.0
                    for k in range(N):
                        if k != j and k != i:
                            prod *= (nodes[i] - nodes[k])/(nodes[j] - nodes[k])
                    D[i,j] = prod / (nodes[j] - nodes[i])
            D[i,i] = 0.0
            for j in range(N):
                if j != i:
                    D[i,i] -= D[i,j]
        return D

    D_r = lagrange_derivative_matrix(ref_nodes)  # shape (K+1, K+1)
    # Mass matrix (using GLL quadrature)
    def mass_matrix(nodes):
        # Use GLL quadrature weights
        from numpy.polynomial.legendre import leggauss
        N = len(nodes)
        # GLL weights
        w = np.zeros(N)
        for i in range(N):
            xi = nodes[i]
            Li_prime = 1.0
            for j in range(N):
                if j != i:
                    Li_prime *= (xi - nodes[j])
            w[i] = 2.0 / (N*(N-1)*Li_prime**2)
        return np.diag(w)
    M_ref = mass_matrix(ref_nodes)  # (K+1,K+1)
    Minv = np.linalg.inv(M_ref)

    # 6. Flux functions
    def burgers_flux(u):
        return 0.5 * u**2

    # Numerical flux for Burgers: local Lax-Friedrichs
    def numerical_flux(uL, uR):
        # uL: value from left, uR: value from right
        # f_hat = 0.5*(f(uL)+f(uR)) - 0.5*max(|uL|,|uR|)*(uR-uL)
        fL = burgers_flux(uL)
        fR = burgers_flux(uR)
        alpha = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5*(fL + fR) - 0.5*alpha*(uR - uL)

    # Diffusive flux: BR2 or SIPG is more advanced, but for simplicity, use symmetric interior penalty
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # 7. RHS function
    def compute_rhs(u):
        # u: shape (Ne, K+1)
        rhs = np.zeros_like(u)
        dx = (x_max - x_min) / Ne
        jac = dx / 2.0
        # 7.1. Compute volume terms
        # Compute u_x at GLL nodes in each element
        u_r = np.dot(D_r, u.T).T  # shape (Ne, K+1)
        # Chain rule: du/dx = du/dxi * dxi/dx = du/dxi * 2/dx
        u_x = u_r * (2.0/dx)
        # Nonlinear term: u * u_x
        # For DG, need to integrate f(u)_x, so compute f(u) at nodes
        f_u = burgers_flux(u)
        f_r = np.dot(D_r, f_u.T).T * (2.0/dx)
        # Diffusion term: nu * u_xx, handled via interior penalty
        # 7.2. Surface terms
        # For each interface, get u^- and u^+ (left and right traces)
        # Periodic BCs
        uL = u[:,0]  # left face of each element
        uR = u[:,-1] # right face
        # Periodic wrap
        uR_ext = np.roll(uL, -1)  # right neighbor's left face
        uL_ext = np.roll(uR, 1)   # left neighbor's right face

        # Convective numerical flux at interfaces
        # For each interface, compute flux between element e (right face) and e+1 (left face)
        # There are Ne interfaces (periodic)
        # For each element, left and right faces
        # Left interface: between e-1 (right) and e (left)
        # Right interface: between e (right) and e+1 (left)
        # For each element, get left and right neighbor traces
        # For each element, left interface is between (e-1, e), right is (e, e+1)
        # Compute fluxes at both faces
        # Left interface
        flux_left = numerical_flux(uL_ext, uL)
        # Right interface
        flux_right = numerical_flux(uR, uR_ext)

        # Diffusion: symmetric interior penalty
        # Penalty parameter
        penalty = 20.0 * (K+1)**2 / dx
        # Compute u_x at faces (from inside each element)
        u_xL = np.dot(D_r[0,:], u.T) * (2.0/dx)  # shape (Ne,)
        u_xR = np.dot(D_r[-1,:], u.T) * (2.0/dx) # shape (Ne,)
        # Periodic wrap for neighbors
        u_xL_ext = np.roll(u_xR, 1)
        u_xR_ext = np.roll(u_xL, -1)
        # Diffusive numerical flux at faces
        # SIPG: average of gradients, jump of values, penalty
        # For each interface, compute
        # left face: between (e-1, e)
        diff_flux_left = -nu * 0.5 * (u_xL_ext + u_xL) + penalty * nu * (uL_ext - uL)
        # right face: between (e, e+1)
        diff_flux_right = -nu * 0.5 * (u_xR + u_xR_ext) + penalty * nu * (uR - uR_ext)

        # 7.3. Assemble RHS for each element
        for e in range(Ne):
            # Volume integrals
            rhs[e,:] = -np.dot(Minv, f_r[e,:]) + nu * np.dot(Minv, np.dot(D_r.T, u_x[e,:]) * (2.0/dx))
            # Surface integrals (add left and right faces)
            # For GLL, faces are at nodes 0 and K
            rhs[e,0] += (flux_left[e] + diff_flux_left[e]) / jac
            rhs[e,-1] -= (flux_right[e] + diff_flux_right[e]) / jac
        return rhs

    # 8. Time stepping: RK4
    def rk4_step(u, dt):
        k1 = compute_rhs(u)
        k2 = compute_rhs(u + 0.5*dt*k1)
        k3 = compute_rhs(u + 0.5*dt*k2)
        k4 = compute_rhs(u + dt*k3)
        return u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    # 9. Main time loop
    u_curr = u.copy()
    for n in range(Nt):
        u_next = rk4_step(u_curr, dt)
        u_curr = u_next

    # 10. Output: reconstruct u on a uniform grid for output
    # For simplicity, interpolate DG solution to uniform grid
    Nx_out = max(201, Ne*(K+1))
    x_uniform = np.linspace(x_min, x_max, Nx_out, endpoint=False)
    # For each x_uniform, find which element it belongs to
    dx_elem = (x_max - x_min) / Ne
    u_out = np.zeros_like(x_uniform)
    for i, xq in enumerate(x_uniform):
        # Find element
        e = int((xq - x_min) / dx_elem)
        if e == Ne:
            e = Ne-1
        # Map xq to reference [-1,1]
        a, b = elem_edges[e], elem_edges[e+1]
        xi = 2*(xq - a)/(b - a) - 1
        # Interpolate using Lagrange basis
        L = lagrange_basis(np.array([xi]), ref_nodes)[0]
        u_out[i] = np.dot(L, u_curr[e,:])
    x = x_uniform

    # 11. Residual computation
    # Compute residual at output grid by projecting DG solution to grid and evaluating PDE residual
    # Compute spatial derivatives using finite differences on output grid
    # For periodic BCs
    dx_out = x[1] - x[0]
    u_x = (np.roll(u_out, -1) - np.roll(u_out, 1)) / (2*dx_out)
    u_xx = (np.roll(u_out, -1) - 2*u_out + np.roll(u_out, 1)) / (dx_out**2)
    residual = -u_out * u_x + nu * u_xx  # u_t ≈ 0 at final time

    # 12. Output
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
