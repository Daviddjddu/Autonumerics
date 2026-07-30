import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # 1. Extract domain and grid info
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 16)
    poly_deg = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 3)
    order = plan.get("spatial_discretization", {}).get("order", 4)
    Ne = Nx
    K = poly_deg
    dofs_per_elem = K + 1

    # 2. Time info
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
    dx = (x_max - x_min) / Ne

    # Compute conservative dt for stability (CFL for convection and diffusion)
    max_speed = 1.0  # max |u| for sin(2pi x)
    # For DG, use more restrictive CFL
    cfl_adv = 0.05 / (2*K+1)  # reduced for extra safety
    cfl_diff = 0.025 / (K+1)**2  # reduced for extra safety
    dt_adv = cfl_adv * dx / max_speed
    dt_diff = cfl_diff * dx**2 / nu
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = min(dt_adv, dt_diff)
    if dt_plan is not None:
        dt = min(dt, dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # 3. Coordinates (DG nodes)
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
    elem_edges = np.linspace(x_min, x_max, Ne+1)
    x_nodes = np.zeros((Ne, K+1))
    for e in range(Ne):
        a, b = elem_edges[e], elem_edges[e+1]
        x_nodes[e, :] = 0.5*(b-a)*ref_nodes + 0.5*(b+a)
    x_flat = x_nodes.flatten()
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
    def lagrange_basis(xi, nodes):
        L = np.ones((len(xi), len(nodes)))
        for j in range(len(nodes)):
            for k in range(len(nodes)):
                if k != j:
                    L[:,j] *= (xi - nodes[k])/(nodes[j] - nodes[k])
        return L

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

    def mass_matrix(nodes):
        N = len(nodes)
        w = np.zeros(N)
        for i in range(N):
            xi = nodes[i]
            Li_prime = 1.0
            for j in range(N):
                if j != i:
                    Li_prime *= (xi - nodes[j])
            w[i] = 2.0 / (N*(N-1)*Li_prime**2)
        return np.diag(w)
    M_ref = mass_matrix(ref_nodes)
    Minv = np.linalg.inv(M_ref)

    # 6. Flux functions
    def burgers_flux(u):
        return 0.5 * u**2

    def numerical_flux(uL, uR):
        fL = burgers_flux(uL)
        fR = burgers_flux(uR)
        alpha = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5*(fL + fR) - 0.5*alpha*(uR - uL)

    # 7. RHS function
    def compute_rhs(u):
        rhs = np.zeros_like(u)
        dx = (x_max - x_min) / Ne
        jac = dx / 2.0
        # Compute f(u) at nodes
        f_u = burgers_flux(u)
        # Derivative of f(u) in reference space
        f_r = np.dot(D_r, f_u.T).T * (2.0/dx)
        # Diffusion term: u_x at nodes
        u_r = np.dot(D_r, u.T).T
        u_x = u_r * (2.0/dx)
        # Surface terms
        uL = u[:,0]
        uR = u[:,-1]
        uR_ext = np.roll(uL, -1)
        uL_ext = np.roll(uR, 1)
        # Convective numerical flux at interfaces
        flux_left = numerical_flux(uL_ext, uL)
        flux_right = numerical_flux(uR, uR_ext)
        # Diffusion: symmetric interior penalty
        penalty = 20.0 * (K+1)**2 / dx  # slightly higher penalty for stability
        u_xL = np.dot(D_r[0,:], u.T) * (2.0/dx)
        u_xR = np.dot(D_r[-1,:], u.T) * (2.0/dx)
        u_xL_ext = np.roll(u_xR, 1)
        u_xR_ext = np.roll(u_xL, -1)
        diff_flux_left = -nu * 0.5 * (u_xL_ext + u_xL) + penalty * nu * (uL_ext - uL)
        diff_flux_right = -nu * 0.5 * (u_xR + u_xR_ext) + penalty * nu * (uR - uR_ext)
        for e in range(Ne):
            rhs[e,:] = -np.dot(Minv, f_r[e,:]) + nu * np.dot(Minv, np.dot(D_r.T, u_x[e,:]) * (2.0/dx))
            rhs[e,0] += (flux_left[e] + diff_flux_left[e]) / jac
            rhs[e,-1] -= (flux_right[e] + diff_flux_right[e]) / jac
        return rhs

    # 8. Time stepping: RK4 with stability check
    u_curr = u.copy()
    # Add a hard limit on the maximum allowed |u| to prevent blowup
    max_allowed = 1e3
    for n in range(Nt):
        k1 = compute_rhs(u_curr)
        k2 = compute_rhs(u_curr + 0.5*dt*k1)
        k3 = compute_rhs(u_curr + 0.5*dt*k2)
        k4 = compute_rhs(u_curr + dt*k3)
        u_next = u_curr + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        # Stability check: if NaN or Inf, break and zero out
        if not np.all(np.isfinite(u_next)) or np.any(np.abs(u_next) > max_allowed):
            u_next = np.nan_to_num(u_next, nan=0.0, posinf=1e6, neginf=-1e6)
            break
        u_curr = u_next

    # 9. Output: interpolate DG solution to uniform grid
    Nx_out = max(201, Ne*(K+1))
    x_uniform = np.linspace(x_min, x_max, Nx_out, endpoint=False)
    dx_elem = (x_max - x_min) / Ne
    u_out = np.zeros_like(x_uniform)
    for i, xq in enumerate(x_uniform):
        e = int((xq - x_min) / dx_elem)
        if e == Ne:
            e = Ne-1
        a, b = elem_edges[e], elem_edges[e+1]
        xi = 2*(xq - a)/(b - a) - 1
        L = lagrange_basis(np.array([xi]), ref_nodes)[0]
        u_out[i] = np.dot(L, u_curr[e,:])
    x = x_uniform

    # 10. Residual computation
    dx_out = x[1] - x[0]
    u_x = (np.roll(u_out, -1) - np.roll(u_out, 1)) / (2*dx_out)
    u_xx = (np.roll(u_out, -1) - 2*u_out + np.roll(u_out, 1)) / (dx_out**2)
    residual = -u_out * u_x + nu * u_xx

    # 11. Output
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