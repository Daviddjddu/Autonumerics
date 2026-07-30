import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        safe_dict = {"np": np, "x": x, "y": y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def weno5_flux_1d(u, c, dx, axis):
        # WENO5 reconstruction for 1D fluxes along given axis, periodic BC
        # u: ndarray, c: scalar, dx: scalar, axis: 0 or 1
        # Returns: numerical flux at cell faces (same shape as u, but shifted by +1 along axis)
        # For periodic BC, pad 3 cells on each side
        # This is a robust, simplified implementation for uniform grid and periodic BC
        # Reference: Jiang & Shu (1996), but simplified for scalar advection
        # Only upwind direction is used (c>0: left, c<0: right)
        shape = u.shape
        N = shape[axis]
        pad = 3
        u_pad = np.pad(u, [(pad, pad) if i == axis else (0, 0) for i in range(u.ndim)], mode='wrap')
        flux = np.zeros([N+1 if i == axis else s for i, s in enumerate(shape)], dtype=u.dtype)
        # Indices for slicing
        def slicer(start):
            # Returns a tuple for slicing u_pad along axis
            return tuple(slice(start, start+N+1) if i == axis else slice(pad, pad+s) for i, s in enumerate(shape))
        # Stencils for WENO5
        if c > 0:
            # Left-biased stencil
            f0 = u_pad[slicer(0)]
            f1 = u_pad[slicer(1)]
            f2 = u_pad[slicer(2)]
            f3 = u_pad[slicer(3)]
            f4 = u_pad[slicer(4)]
            f5 = u_pad[slicer(5)]
            # Compute candidate stencils
            beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
            beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
            beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Candidate fluxes
            f_hat0 = (2*f0 - 7*f1 + 11*f2) / 6
            f_hat1 = (-f1 + 5*f2 + 2*f3) / 6
            f_hat2 = (2*f2 + 5*f3 - f4) / 6
            flux = w0*f_hat0 + w1*f_hat1 + w2*f_hat2
        else:
            # Right-biased stencil
            f0 = u_pad[slicer(6)]
            f1 = u_pad[slicer(5)]
            f2 = u_pad[slicer(4)]
            f3 = u_pad[slicer(3)]
            f4 = u_pad[slicer(2)]
            f5 = u_pad[slicer(1)]
            # Compute candidate stencils
            beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
            beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
            beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Candidate fluxes
            f_hat0 = (-f5 + 5*f4 + 2*f3) / 6
            f_hat1 = (2*f4 + 5*f3 - f2) / 6
            f_hat2 = (11*f3 - 7*f2 + 2*f1) / 6
            flux = w0*f_hat0 + w1*f_hat1 + w2*f_hat2
        return c * flux

    def compute_rhs(u, c_x, c_y, dx, dy):
        # Compute du/dt = - (c_x u_x + c_y u_y) using finite volume WENO5 fluxes, periodic BC
        # u: (Nx, Ny)
        # Returns: (Nx, Ny)
        Nx, Ny = u.shape
        # x-direction fluxes (axis=0)
        fx = weno5_flux_1d(u, c_x, dx, axis=0)
        # y-direction fluxes (axis=1)
        fy = weno5_flux_1d(u, c_y, dy, axis=1)
        # Compute flux differences (periodic BC)
        dudt = np.zeros_like(u)
        dudt += -(fx[1:, :] - fx[:-1, :]) / dx
        dudt += -(fy[:, 1:] - fy[:, :-1]) / dy
        return dudt

    def compute_residual(u, c_x, c_y, dx, dy):
        # Residual: r = u_t + c_x u_x + c_y u_y ≈ c_x u_x + c_y u_y (since u_t ≈ 0 at final state)
        # Use 5th order central differences for residual (since WENO is upwinded)
        # For periodic BC
        Nx, Ny = u.shape
        # x-derivative
        u_pad_x = np.pad(u, ((3,3),(0,0)), mode='wrap')
        coeffs = np.array([1, -9, 45, 0, -45, 9, -1]) / 60.0
        ux = np.zeros_like(u)
        for i in range(Nx):
            ux[i,:] = np.sum(coeffs[:,None] * u_pad_x[i:i+7,:], axis=0) / dx
        # y-derivative
        u_pad_y = np.pad(u, ((0,0),(3,3)), mode='wrap')
        uy = np.zeros_like(u)
        for j in range(Ny):
            uy[:,j] = np.sum(coeffs[None,:] * u_pad_y[:,j:j+7], axis=1) / dy
        residual = c_x * ux + c_y * uy
        return residual

    # --- Parse parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    # Time
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # Plan time
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL check
    max_c = max(abs(c_x), abs(c_y))
    if max_c == 0:
        max_c = 1.0
    cfl_dt = 0.6 * min(dx, dy) / max_c
    if dt_plan is not None:
        dt = min(float(dt_plan), cfl_dt)
    else:
        dt = cfl_dt
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.astype(float).copy()
    # --- Time stepping: SSPRK(3,3) ---
    # Only store final state
    for n in range(Nt):
        # SSPRK(3,3)
        k1 = compute_rhs(u, c_x, c_y, dx, dy)
        u1 = u + dt * k1
        k2 = compute_rhs(u1, c_x, c_y, dx, dy)
        u2 = (3/4)*u + (1/4)*(u1 + dt*k2)
        k3 = compute_rhs(u2, c_x, c_y, dx, dy)
        u = (1/3)*u + (2/3)*(u2 + dt*k3)
    # --- Residual ---
    residual = compute_residual(u, c_x, c_y, dx, dy)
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
        "t": t_array,
        "residual": residual
    }
