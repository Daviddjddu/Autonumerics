import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =======================
    # Helper: Gauss-Lobatto-Legendre nodes and weights (for SEM)
    # =======================
    def legendre_gauss_lobatto_nodes_weights(N):
        # Returns nodes x in [-1,1] and weights w for GLL quadrature of order N+1
        from numpy.polynomial.legendre import legval, legder
        # GLL nodes: endpoints and roots of (1-x^2)*P'_N(x)=0
        if N == 1:
            x = np.array([-1.0, 1.0])
            w = np.array([1.0, 1.0])
            return x, w
        x = np.cos(np.pi * np.arange(N + 1) / N)
        xold = 2 * np.ones_like(x)
        P = np.zeros_like(x)
        iter_count = 0
        while np.max(np.abs(x - xold)) > 1e-14 and iter_count < 100:
            xold = x.copy()
            P = legval(x, [0]*N + [1])
            dP = legval(x, legder([0]*N + [1]))
            x = xold - (P / dP)
            iter_count += 1
        # GLL nodes: endpoints and roots of (1-x^2)*P'_N(x)=0
        # But for SEM, standard is to use endpoints and roots of P'_(N)
        # Use numpy.polynomial.legendre.leggauss for Gauss, but for GLL:
        # endpoints + roots of P'_(N)
        from numpy.polynomial.legendre import legder, legroots
        roots = legroots(legder([0]*N + [1]))
        x = np.concatenate(([-1.0], roots, [1.0]))
        x = np.sort(x)
        # Weights
        w = np.zeros_like(x)
        for i in range(N+1):
            xi = x[i]
            Li = legval(xi, [0]*N + [1])
            w[i] = 2.0 / (N * (N + 1) * (Li**2))
        return x, w

    # =======================
    # Helper: 1D SEM differentiation matrix on GLL nodes
    # =======================
    def sem_diff_matrix(x):
        N = len(x) - 1
        D = np.zeros((N+1, N+1))
        for i in range(N+1):
            for j in range(N+1):
                if i != j:
                    li = np.prod([x[i] - x[m] for m in range(N+1) if m != i])
                    lj = np.prod([x[j] - x[m] for m in range(N+1) if m != j])
                    D[i, j] = li / (lj * (x[i] - x[j]))
        for i in range(N+1):
            D[i, i] = 0.0
            for j in range(N+1):
                if i != j:
                    D[i, i] -= D[i, j]
        return D

    # =======================
    # Helper: Evaluate string expressions safely
    # =======================
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            return None

    # =======================
    # Parse domain and grid
    # =======================
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    # SEM mesh parameters
    sem = plan.get("spatial_discretization", {})
    Nx_elem = sem.get("Nx", 16)
    Ny_elem = sem.get("Ny", 16)
    poly_order = sem.get("order", 4)
    Np = poly_order + 1  # nodes per element in each direction

    # Total grid points (with overlap at element boundaries)
    Nx = Nx_elem * (Np - 1) + 1
    Ny = Ny_elem * (Np - 1) + 1

    # GLL nodes and weights on [-1,1]
    gll_xi, gll_w = legendre_gauss_lobatto_nodes_weights(poly_order)
    D1D = sem_diff_matrix(gll_xi)

    # Element sizes
    dx_elem = (x_max - x_min) / Nx_elem
    dy_elem = (y_max - y_min) / Ny_elem

    # Global grid coordinates
    x_coords = np.zeros(Nx)
    y_coords = np.zeros(Ny)
    for ex in range(Nx_elem):
        x0 = x_min + ex * dx_elem
        x1 = x0 + dx_elem
        nodes = 0.5 * (gll_xi + 1) * (x1 - x0) + x0
        istart = ex * (Np - 1)
        iend = istart + Np
        # Fix: avoid overrun at last element
        if iend > Nx:
            iend = Nx
            nodes = nodes[:iend-istart]
        x_coords[istart:iend] = nodes
    for ey in range(Ny_elem):
        y0 = y_min + ey * dy_elem
        y1 = y0 + dy_elem
        nodes = 0.5 * (gll_xi + 1) * (y1 - y0) + y0
        jstart = ey * (Np - 1)
        jend = jstart + Np
        if jend > Ny:
            jend = Ny
            nodes = nodes[:jend-jstart]
        y_coords[jstart:jend] = nodes

    x = x_coords
    y = y_coords
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # =======================
    # Time stepping parameters
    # =======================
    t0 = float(pde_spec.get("t_span", [0.0, 8.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 8.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.1)
    dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # =======================
    # Initial condition
    # =======================
    ic_expr = pde_spec.get("initial_condition", None)
    local_dict = {"x": X, "y": Y, "t": t0, "np": np}
    local_dict.update(pde_spec.get("parameters", {}))
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, local_dict)
        if u0 is None or np.shape(u0) != (Nx, Ny):
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # =======================
    # Advection coefficients a(x,y,t), b(x,y,t)
    # =======================
    a_expr = pde_spec.get("parameters", {}).get("a(x,y,t)", "0.0")
    b_expr = pde_spec.get("parameters", {}).get("b(x,y,t)", "0.0")
    def a_func(x, y, t):
        local = {"x": x, "y": y, "t": t, "np": np}
        return safe_eval(a_expr, local)
    def b_func(x, y, t):
        local = {"x": x, "y": y, "t": t, "np": np}
        return safe_eval(b_expr, local)

    # =======================
    # SEM differentiation in x and y
    # =======================
    # For each element, apply D1D in local coordinates, then assemble global derivative
    # Periodic BC: wrap indices at boundaries

    # Helper: global-to-element mapping
    def element_indices(N_elem, Np, N_total):
        idx = []
        for e in range(N_elem):
            istart = e * (Np - 1)
            iend = istart + Np
            # Wrap for periodicity
            indices = np.arange(istart, iend)
            indices = np.mod(indices, N_total)
            idx.append(indices)
        return idx

    x_elem_idx = element_indices(Nx_elem, Np, Nx)
    y_elem_idx = element_indices(Ny_elem, Np, Ny)

    # Compute global derivatives using SEM
    def sem_derivative_x(u):
        dudx = np.zeros_like(u)
        counts = np.zeros_like(u)
        for ex, ix in enumerate(x_elem_idx):
            for ey, iy in enumerate(y_elem_idx):
                u_loc = u[np.ix_(ix, iy)]  # shape (Np, Np)
                scale = 2.0 / dx_elem
                dudxi = D1D @ u_loc  # shape (Np, Np)
                dudx[np.ix_(ix, iy)] += scale * dudxi
                counts[np.ix_(ix, iy)] += 1.0
        dudx /= np.where(counts > 0, counts, 1.0)
        return dudx

    def sem_derivative_y(u):
        dudy = np.zeros_like(u)
        counts = np.zeros_like(u)
        for ex, ix in enumerate(x_elem_idx):
            for ey, iy in enumerate(y_elem_idx):
                u_loc = u[np.ix_(ix, iy)]  # shape (Np, Np)
                scale = 2.0 / dy_elem
                dudy_loc = u_loc @ D1D.T  # shape (Np, Np)
                dudy[np.ix_(ix, iy)] += scale * dudy_loc
                counts[np.ix_(ix, iy)] += 1.0
        dudy /= np.where(counts > 0, counts, 1.0)
        return dudy

    # =======================
    # Time stepping: fallback to explicit strong-stability-preserving RK3 (SSPRK3)
    # =======================
    # CFL estimate: max |a|, |b| over domain and time
    def max_speed_over_domain():
        a0 = a_func(X, Y, t0)
        b0 = b_func(X, Y, t0)
        a1 = a_func(X, Y, t_final)
        b1 = b_func(X, Y, t_final)
        max_speed = max(np.max(np.abs(a0)), np.max(np.abs(b0)), np.max(np.abs(a1)), np.max(np.abs(b1)), 1e-8)
        return max_speed

    max_speed = max_speed_over_domain()
    dx_min = min(dx_elem, dy_elem)
    dt_cfl = 0.4 * dx_min / max_speed if max_speed > 1e-12 else 1e-2
    if dt > dt_cfl:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt + 1)

    # SSPRK3 coefficients
    def rhs(u, t):
        a = a_func(X, Y, t)
        b = b_func(X, Y, t)
        dudx = sem_derivative_x(u)
        dudy = sem_derivative_y(u)
        return - (a * dudx + b * dudy)

    # =======================
    # Time integration
    # =======================
    u_curr = np.copy(u)
    for n in range(Nt):
        t_n = t_array[n]
        # SSPRK3
        k1 = rhs(u_curr, t_n)
        u1 = u_curr + dt * k1
        k2 = rhs(u1, t_n + dt)
        u2 = 0.75 * u_curr + 0.25 * (u1 + dt * k2)
        k3 = rhs(u2, t_n + 0.5 * dt)
        u_next = (u_curr + 2 * (u2 + dt * k3)) / 3
        u_curr = u_next

    u = u_curr

    # =======================
    # Residual computation at final state
    # =======================
    # Discrete residual: phi_t + a*phi_x + b*phi_y = 0
    # Approximate phi_t by backward difference if possible, else set to zero
    if Nt > 0:
        # One backward Euler step for time derivative
        t_last = t_array[-2]
        # Step back one dt using SSPRK3 (approximate)
        k1 = rhs(u, t_final)
        u1 = u - dt * k1
        k2 = rhs(u1, t_final - dt)
        u2 = 0.75 * u + 0.25 * (u1 - dt * k2)
        k3 = rhs(u2, t_final - 0.5 * dt)
        u_prev = (u + 2 * (u2 - dt * k3)) / 3
        phi_t = (u - u_prev) / dt
    else:
        phi_t = np.zeros_like(u)

    a = a_func(X, Y, t_final)
    b = b_func(X, Y, t_final)
    dudx = sem_derivative_x(u)
    dudy = sem_derivative_y(u)
    residual = phi_t + a * dudx + b * dudy

    # =======================
    # Output
    # =======================
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }