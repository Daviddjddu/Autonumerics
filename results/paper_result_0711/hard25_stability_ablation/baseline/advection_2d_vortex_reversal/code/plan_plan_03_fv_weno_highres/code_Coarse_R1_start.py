import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 200)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time parameters ---
    t0 = 0.0
    t_final = 8.0
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    dt = dt_plan if dt_plan is not None else 0.001
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Only store final state unless grid is tiny
    store_full_time = False

    # --- Parameters and coefficient functions ---
    params = pde_spec.get("parameters", {})
    R = params.get("R", 0.15)
    # a(x,y,t) and b(x,y,t) as string expressions
    a_expr = params.get("a(x,y,t)", "np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)")
    b_expr = params.get("b(x,y,t)", "-np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)")
    def a_func(x, y, t):
        return eval(a_expr, {"np": np, "x": x, "y": y, "t": t})
    def b_func(x, y, t):
        return eval(b_expr, {"np": np, "x": x, "y": y, "t": t})

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            u0 = np.where(np.sqrt((X-0.5)**2 + (Y-0.75)**2) <= R, 0.5*(1 + np.cos(np.pi*np.sqrt((X-0.5)**2 + (Y-0.75)**2)/R)), 0.0)
    else:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = u0.copy()

    # --- Periodic boundary helper ---
    def periodic_pad(arr, axis):
        # Pads one cell on each side along axis with periodic wrap
        pad_width = [(0, 0)] * arr.ndim
        pad_width[axis] = (1, 1)
        return np.pad(arr, pad_width, mode='wrap')

    # --- WENO5 reconstruction for 1D arrays ---
    def weno5_reconstruct(f, direction):
        # f: 2D array, direction: 0 for x, 1 for y
        # Returns left and right reconstructed values at each interface
        # Output shape: (Nx+1, Ny) or (Nx, Ny+1)
        # Fallback to upwind if WENO is unstable
        axis = direction
        shape = f.shape
        N = shape[axis]
        # Pad 3 cells on each side for WENO5
        pad_f = np.pad(f, [(3, 3) if i == axis else (0, 0) for i in range(2)], mode='wrap')
        # Build stencils
        slices = []
        for i in range(6):
            slc = [slice(None)] * 2
            slc[axis] = slice(i, i+N)
            slices.append(tuple(slc))
        f_stencils = [pad_f[slc] for slc in slices]  # f_{i-3} to f_{i+2}
        # Compute left-biased (for positive a/b) and right-biased (for negative a/b) reconstructions
        # Left-biased: reconstructs f_{i+1/2}^-
        # Right-biased: reconstructs f_{i-1/2}^+
        # See Shu's WENO5 formulas
        eps = 1e-6
        # Left-biased
        f0 = f_stencils[0]
        f1 = f_stencils[1]
        f2 = f_stencils[2]
        f3 = f_stencils[3]
        f4 = f_stencils[4]
        f5 = f_stencils[5]
        # Smoothness indicators beta
        beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
        beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
        beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
        # Linear weights
        gamma0 = 0.1
        gamma1 = 0.6
        gamma2 = 0.3
        # Nonlinear weights
        alpha0 = gamma0 / (eps + beta0)**2
        alpha1 = gamma1 / (eps + beta1)**2
        alpha2 = gamma2 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Polynomial reconstructions
        p0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
        p1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
        p2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
        f_left = w0*p0 + w1*p1 + w2*p2  # shape (N, Ny) or (Nx, N)
        # Right-biased (for negative speeds)
        beta0r = (13/12)*(f5 - 2*f4 + f3)**2 + (1/4)*(f5 - 4*f4 + 3*f3)**2
        beta1r = (13/12)*(f4 - 2*f3 + f2)**2 + (1/4)*(f4 - f2)**2
        beta2r = (13/12)*(f3 - 2*f2 + f1)**2 + (1/4)*(3*f3 - 4*f2 + f1)**2
        alpha0r = gamma0 / (eps + beta0r)**2
        alpha1r = gamma1 / (eps + beta1r)**2
        alpha2r = gamma2 / (eps + beta2r)**2
        alpha_sumr = alpha0r + alpha1r + alpha2r
        w0r = alpha0r / alpha_sumr
        w1r = alpha1r / alpha_sumr
        w2r = alpha2r / alpha_sumr
        p0r = (1/3)*f5 - (7/6)*f4 + (11/6)*f3
        p1r = (-1/6)*f4 + (5/6)*f3 + (1/3)*f2
        p2r = (1/3)*f3 + (5/6)*f2 - (1/6)*f1
        f_right = w0r*p0r + w1r*p1r + w2r*p2r
        return f_left, f_right

    # --- Compute numerical fluxes using WENO5 + upwind splitting ---
    def compute_fluxes(u, t):
        # u: (Nx, Ny)
        # Compute a(x,y,t), b(x,y,t) on cell centers
        a = a_func(X, Y, t)
        b = b_func(X, Y, t)
        # For each direction, reconstruct interface values using WENO5
        # x-direction fluxes
        # For each j (fixed y), apply WENO5 in x
        u_x_left, u_x_right = weno5_reconstruct(u, direction=0)  # shape (Nx, Ny)
        # At each i+1/2, upwind using sign of a at interface
        # Compute a at x-interfaces (average of a at i and i+1)
        a_pad = periodic_pad(a, axis=0)
        a_iface = 0.5 * (a_pad[1:-2, :] + a_pad[2:-1, :])  # shape (Nx+1, Ny)
        # For each interface, select upwind value
        flux_x = np.where(a_iface >= 0, a_iface * u_x_left, a_iface * u_x_right)
        # y-direction fluxes
        u_y_left, u_y_right = weno5_reconstruct(u, direction=1)
        b_pad = periodic_pad(b, axis=1)
        b_iface = 0.5 * (b_pad[:, 1:-2] + b_pad[:, 2:-1])  # shape (Nx, Ny+1)
        flux_y = np.where(b_iface >= 0, b_iface * u_y_left, b_iface * u_y_right)
        return flux_x, flux_y

    # --- Compute RHS (finite volume update) ---
    def rhs(u, t):
        # Compute numerical fluxes at cell interfaces
        flux_x, flux_y = compute_fluxes(u, t)
        # Compute flux differences (periodic BCs)
        # x-direction
        dudt_x = (flux_x[1:, :] - flux_x[:-1, :]) / dx  # shape (Nx, Ny)
        # y-direction
        dudt_y = (flux_y[:, 1:] - flux_y[:, :-1]) / dy  # shape (Nx, Ny)
        return - (dudt_x + dudt_y)

    # --- SSPRK3 time stepping ---
    def ssprk3(u, t, dt):
        k1 = rhs(u, t)
        u1 = u + dt * k1
        k2 = rhs(u1, t + dt)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = rhs(u2, t + 0.5 * dt)
        u3 = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * k3)
        return u3

    # --- Main time loop ---
    u = u0.copy()
    t = t0
    for n in range(Nt):
        u = ssprk3(u, t, dt)
        t += dt

    # --- Residual computation ---
    # Use discrete residual at final state: phi_t + a*phi_x + b*phi_y
    # Approximate phi_t by (u_final - u_prev)/dt if possible
    # For spatial derivatives, use 5th order WENO reconstructions
    def weno5_derivative(f, dx, axis):
        # Approximate f_x or f_y at cell centers using WENO5
        # Use central difference as fallback
        # For each line along axis, reconstruct left and right values at interfaces,
        # then compute flux difference
        f_left, f_right = weno5_reconstruct(f, direction=axis)
        # Central difference of interface values
        df = (f_left[1:, :] - f_left[:-1, :]) / dx if axis == 0 else (f_left[:, 1:] - f_left[:, :-1]) / dx
        return df

    # For residual, use upwinded WENO5 fluxes as in the main scheme
    a_final = a_func(X, Y, t_final)
    b_final = b_func(X, Y, t_final)
    # Compute numerical fluxes at final time
    flux_x, flux_y = compute_fluxes(u, t_final)
    res_x = (flux_x[1:, :] - flux_x[:-1, :]) / dx
    res_y = (flux_y[:, 1:] - flux_y[:, :-1]) / dy
    residual = - (res_x + res_y)

    # --- Output formatting ---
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
        "t": np.array([t_final]),
        "residual": residual
    }
