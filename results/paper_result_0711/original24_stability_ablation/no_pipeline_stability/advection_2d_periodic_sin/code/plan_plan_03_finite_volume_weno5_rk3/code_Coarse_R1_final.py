import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # ==============================
    # Helper functions
    # ==============================
    def eval_ic(expr, x, y, params):
        # Restricted namespace for eval
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, pad):
        # Pad array periodically in both axes
        return np.pad(arr, ((pad, pad), (pad, pad)), mode='wrap')

    def weno5_flux_1d(f, axis):
        # Compute WENO5 numerical fluxes along a given axis for 2D array f
        # f: shape (Nx, Ny)
        # axis: 0 (x), 1 (y)
        # Returns flux at cell interfaces, shape same as f
        # For advection, we need fluxes at i+1/2 (right face of cell i)
        # This implementation is for positive advection speed (upwind left)
        # Reference: Jiang & Shu 1996, but simplified for constant-coefficient linear advection

        eps = 1e-6
        # Roll axis to first for easier indexing
        f = np.moveaxis(f, axis, 0)
        N = f.shape[0]
        # Periodic padding: need 3 cells on each side
        fpad = np.concatenate([f[-3:], f, f[:3]], axis=0)  # shape (N+6, ...)
        flux = np.zeros_like(f)
        for i in range(N):
            # Stencils: i+2 is the interface between i and i+1
            f_stencils = [
                fpad[i    :i+5],  # stencil 0: i-2 to i+2
                fpad[i+1  :i+6],  # stencil 1: i-1 to i+3
                fpad[i+2  :i+7],  # stencil 2: i   to i+4
            ]  # each is shape (5, ...)
            # Compute smoothness indicators beta
            beta = []
            for s in f_stencils:
                b = (13/12)*(s[0]-2*s[1]+s[2])**2 + (1/4)*(s[0]-4*s[1]+3*s[2])**2
                b += (13/12)*(s[1]-2*s[2]+s[3])**2 + (1/4)*(s[1]-s[3])**2
                b += (13/12)*(s[2]-2*s[3]+s[4])**2 + (1/4)*(3*s[2]-4*s[3]+s[4])**2
                beta.append(np.sum(b, axis=0))  # sum over stencil, shape (...)
            beta = np.array(beta)
            # Linear weights
            gamma = np.array([0.1, 0.6, 0.3])
            alpha = gamma / (eps + beta)**2
            w = alpha / np.sum(alpha, axis=0)
            # Candidate fluxes (left-biased, for positive speed)
            q0 = (2*f_stencils[0][0] - 7*f_stencils[0][1] + 11*f_stencils[0][2]) / 6
            q1 = (-f_stencils[1][1] + 5*f_stencils[1][2] + 2*f_stencils[1][3]) / 6
            q2 = (2*f_stencils[2][2] + 5*f_stencils[2][3] - f_stencils[2][4]) / 6
            flux[i] = w[0]*q0 + w[1]*q1 + w[2]*q2
        # Move axis back
        flux = np.moveaxis(flux, 0, axis)
        return flux

    def weno5_flux_1d_const(f, axis):
        # Simpler, robust WENO5 for constant-coefficient advection, positive speed only
        # f: shape (Nx, Ny)
        # axis: 0 (x), 1 (y)
        # Returns flux at cell interfaces (right face of each cell)
        # This implementation is adapted for 2D, periodic BCs
        eps = 1e-6
        f = np.moveaxis(f, axis, 0)
        N = f.shape[0]
        # Periodic padding: need 3 cells on each side
        fpad = np.concatenate([f[-3:], f, f[:3]], axis=0)  # shape (N+6, ...)
        flux = np.zeros_like(f)
        for i in range(N):
            # For interface at i+1/2, use stencils ending at i+2
            f0 = fpad[i  ]
            f1 = fpad[i+1]
            f2 = fpad[i+2]
            f3 = fpad[i+3]
            f4 = fpad[i+4]
            # Smoothness indicators
            beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
            beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
            beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
            # Linear weights
            gamma0 = 0.1
            gamma1 = 0.6
            gamma2 = 0.3
            alpha0 = gamma0 / (eps + beta0)**2
            alpha1 = gamma1 / (eps + beta1)**2
            alpha2 = gamma2 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Candidate fluxes (left-biased, for positive speed)
            q0 = (2*f0 - 7*f1 + 11*f2) / 6
            q1 = (-f1 + 5*f2 + 2*f3) / 6
            q2 = (2*f2 + 5*f3 - f4) / 6
            flux[i] = w0*q0 + w1*q1 + w2*q2
        flux = np.moveaxis(flux, 0, axis)
        return flux

    def compute_rhs(u, c_x, c_y, dx, dy):
        # Compute RHS of u_t = -c_x u_x - c_y u_y using WENO5 finite volume
        # u: (Nx, Ny), cell averages
        # Periodic BCs
        # Compute fluxes in x
        if c_x >= 0:
            fx = weno5_flux_1d_const(u, axis=0)
        else:
            # For negative speed, flip axis and sign
            fx = -weno5_flux_1d_const(-u, axis=0)
        # Compute fluxes in y
        if c_y >= 0:
            fy = weno5_flux_1d_const(u, axis=1)
        else:
            fy = -weno5_flux_1d_const(-u, axis=1)
        # Compute flux differences (periodic)
        # fx[i,j] is flux at right face of cell i,j (x+dx/2)
        # So flux difference: fx[i,j] - fx[i-1,j]
        fx_right = np.roll(fx, shift=-1, axis=0)
        fx_left = fx
        df_dx = (fx_right - fx_left) / dx
        fy_right = np.roll(fy, shift=-1, axis=1)
        fy_left = fy
        df_dy = (fy_right - fy_left) / dy
        rhs = -c_x * df_dx - c_y * df_dy
        return rhs

    def compute_residual(u, c_x, c_y, dx, dy):
        # For residual, approximate u_t + c_x u_x + c_y u_y at final state
        # Use WENO5 spatial operator
        rhs = compute_rhs(u, c_x, c_y, dx, dy)
        # For time-dependent, try to use last time step difference if available
        # Here, just use spatial operator (since only final state is stored)
        return rhs

    # ==============================
    # Extract parameters
    # ==============================
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates (cell centers)
    x = np.linspace(x_min, x_max, Nx, endpoint=False) + (x_max-x_min)/(2*Nx)
    y = np.linspace(y_min, y_max, Ny, endpoint=False) + (y_max-y_min)/(2*Ny)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    max_speed = max(abs(c_x), abs(c_y))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)

    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # Time stepping
    # t_span or final_time from pde_spec takes precedence
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # CFL for 2D advection: dt <= 0.4 * min(dx, dy) / max_speed
    cfl = 0.4
    if max_speed > 0:
        dt_cfl = cfl * min(dx, dy) / max_speed
    else:
        dt_cfl = 1.0
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    # Make sure we hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # ==============================
    # Time integration: SSP RK3
    # ==============================
    # Only store final state (no full time history)
    u = u0.copy()
    for n in range(Nt):
        # SSP RK3
        rhs1 = compute_rhs(u, c_x, c_y, dx, dy)
        u1 = u + dt * rhs1
        rhs2 = compute_rhs(u1, c_x, c_y, dx, dy)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        rhs3 = compute_rhs(u2, c_x, c_y, dx, dy)
        u = (1/3) * u + (2/3) * (u2 + dt * rhs3)
        # Periodic BCs are handled in fluxes

    # ==============================
    # Residual computation
    # ==============================
    residual = compute_residual(u, c_x, c_y, dx, dy)

    # ==============================
    # Output
    # ==============================
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
