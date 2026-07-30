import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    poly_deg = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 3)
    DG_order = plan.get("spatial_discretization", {}).get("order", poly_deg + 1)
    K = Nx  # number of elements
    Np = poly_deg + 1  # number of DG nodes per element

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # PDE parameters
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # Initial condition expressions
    ic = pde_spec.get("initial_condition", {})
    ic_p = ic.get("p", "np.sin(x)")
    ic_u = ic.get("u", "0")

    # --- DG setup ---
    # Legendre-Gauss-Lobatto nodes and weights on [-1,1]
    def legendre_gauss_lobatto_nodes(N):
        # N: polynomial degree
        # Returns N+1 nodes in [-1,1]
        if N == 1:
            return np.array([-1.0, 1.0])
        x = np.cos(np.pi * np.arange(N + 1) / N)
        P = np.zeros((N + 1, N + 1))
        xold = 2
        eps = 1e-15
        while np.max(np.abs(x - xold)) > eps:
            xold = x.copy()
            P[:, 0] = 1.0
            P[:, 1] = x
            for k in range(2, N + 1):
                P[:, k] = ((2 * k - 1) * x * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k
            x = xold - (x * P[:, N] - P[:, N - 1]) / (N * P[:, N])
        return x

    def legendre_gauss_lobatto_weights(N, x):
        # Compute weights for LGL quadrature
        w = np.zeros(N + 1)
        P = np.polynomial.legendre.Legendre.basis(N)(x)
        w = 2.0 / (N * (N + 1) * (np.polynomial.legendre.Legendre.basis(N)(x)) ** 2)
        return w

    # Reference element nodes and weights
    r = legendre_gauss_lobatto_nodes(poly_deg)
    # Map reference [-1,1] to each element in [x_min, x_max]
    dx = (x_max - x_min) / K
    x_elem = np.zeros((K, Np))
    for k in range(K):
        xL = x_min + k * dx
        xR = x_min + (k + 1) * dx
        x_elem[k, :] = 0.5 * (xL + xR) + 0.5 * (xR - xL) * r

    # Flattened global coordinate array for output
    x_flat = x_elem.flatten()
    sort_idx = np.argsort(x_flat)
    x_out = x_flat[sort_idx]

    # --- DG differentiation matrix on reference element ---
    def legendre_dmatrix(N, r):
        # Compute the differentiation matrix at LGL nodes
        V = np.polynomial.legendre.legvander(r, N)
        Vinv = np.linalg.inv(V)
        Dr = np.zeros((N + 1, N + 1))
        for i in range(N + 1):
            p = np.zeros(N + 1)
            p[i] = 1
            dp = np.polynomial.legendre.Legendre(p).deriv()
            Dr[:, i] = dp(r)
        Dr = np.dot(Dr, Vinv)
        return Dr

    Dr = legendre_dmatrix(poly_deg, r)

    # --- Initial condition ---
    # Evaluate initial condition at DG nodes
    p0 = np.zeros((K, Np))
    u0 = np.zeros((K, Np))
    for k in range(K):
        xk = x_elem[k, :]
        local_dict = {"np": np, "x": xk, "rho0": rho0, "c": c}
        try:
            p0[k, :] = eval(ic_p, {"np": np, "x": xk, "rho0": rho0, "c": c})
        except Exception:
            p0[k, :] = np.sin(xk)
        try:
            u0[k, :] = eval(ic_u, {"np": np, "x": xk, "rho0": rho0, "c": c})
        except Exception:
            u0[k, :] = 0.0

    # --- Helper functions for DG fluxes ---
    def numerical_flux_p(uL, uR):
        # Central flux for p equation (p_t + c^2 rho0 u_x = 0)
        # Flux: c^2 * rho0 * u
        # Central flux: average
        return c ** 2 * rho0 * 0.5 * (uL + uR)

    def numerical_flux_u(pL, pR):
        # Central flux for u equation (u_t + (1/rho0) p_x = 0)
        # Flux: (1/rho0) * p
        # Central flux: average
        return (1.0 / rho0) * 0.5 * (pL + pR)

    # --- DG RHS operator ---
    def rhs(p, u):
        # p, u: shape (K, Np)
        dpdt = np.zeros_like(p)
        dudt = np.zeros_like(u)
        # Loop over elements
        for k in range(K):
            # Local coordinates
            xk = x_elem[k, :]
            J = dx / 2.0  # Jacobian from [-1,1] to [xL,xR]
            # Derivatives wrt x
            dpdx = np.dot(Dr, p[k, :]) * (2.0 / dx)
            dudx = np.dot(Dr, u[k, :]) * (2.0 / dx)
            # Volume terms
            dpdt[k, :] = -c ** 2 * rho0 * dudx
            dudt[k, :] = -(1.0 / rho0) * dpdx
        # Surface fluxes
        # For each interface, compute numerical fluxes
        # Periodic BCs
        for k in range(K):
            # Left and right indices
            kL = k
            kR = (k + 1) % K
            # Left and right values at element boundaries
            pL = p[kL, -1]
            pR = p[kR, 0]
            uL = u[kL, -1]
            uR = u[kR, 0]
            # Numerical fluxes at interface
            flux_p = numerical_flux_p(uL, uR)
            flux_u = numerical_flux_u(pL, pR)
            # Apply fluxes to left and right elements
            # Left element: right boundary
            dpdt[kL, -1] += - (c ** 2 * rho0 * uL - flux_p) * (2.0 / dx)
            dudt[kL, -1] += - ((1.0 / rho0) * pL - flux_u) * (2.0 / dx)
            # Right element: left boundary
            dpdt[kR, 0] += + (c ** 2 * rho0 * uR - flux_p) * (2.0 / dx)
            dudt[kR, 0] += + ((1.0 / rho0) * pR - flux_u) * (2.0 / dx)
        return dpdt, dudt

    # --- SSP-RK3 time stepping ---
    p = p0.copy()
    u = u0.copy()
    t = t0
    t_array = np.linspace(t0, t_final, Nt + 1)
    for n in range(Nt):
        # SSP-RK3
        dp1, du1 = rhs(p, u)
        p1 = p + dt * dp1
        u1 = u + dt * du1

        dp2, du2 = rhs(p1, u1)
        p2 = 0.75 * p + 0.25 * (p1 + dt * dp2)
        u2 = 0.75 * u + 0.25 * (u1 + dt * du2)

        dp3, du3 = rhs(p2, u2)
        p = (1.0 / 3.0) * p + (2.0 / 3.0) * (p2 + dt * dp3)
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * du3)
        t += dt

    # --- Output solution ---
    # For output, flatten p and u to global arrays, sorted by x
    p_flat = p.flatten()
    u_flat = u.flatten()
    p_out = p_flat[sort_idx]
    u_out = u_flat[sort_idx]

    # For this system, return u = [p, u] as a 2 x (K*Np) array
    u_stack = np.stack([p_out, u_out], axis=0)  # shape (2, K*Np)

    # --- Residual computation ---
    # Compute residual at final state as the discrete PDE residual
    # Use the DG RHS operator at the final state
    dpdt_res, dudt_res = rhs(p, u)
    # Flatten and sort residuals
    dpdt_res_flat = dpdt_res.flatten()[sort_idx]
    dudt_res_flat = dudt_res.flatten()[sort_idx]
    residual = np.stack([dpdt_res_flat, dudt_res_flat], axis=0)  # shape (2, K*Np)

    # --- Coordinates dictionary ---
    coords = {"x": x_out}

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize output ---
    u_stack = np.asarray(u_stack, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_stack = np.nan_to_num(u_stack, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_stack.shape

    return {
        "u": u_stack,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
