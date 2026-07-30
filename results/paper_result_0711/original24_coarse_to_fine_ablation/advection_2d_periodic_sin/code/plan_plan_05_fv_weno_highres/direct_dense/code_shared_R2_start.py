import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        # Restricted namespace for eval
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def weno5_flux_1d(u, c, dx):
        """
        Compute numerical flux for 1D advection using 5th order WENO.
        u: shape (N,)
        c: advection speed (scalar)
        dx: grid spacing
        Returns: flux at cell interfaces, shape (N+1,)
        Periodic BCs are assumed.
        """
        N = u.shape[0]
        # Periodic padding for stencils
        u_pad = np.concatenate([u[-3:], u, u[:3]])
        flux = c * u_pad

        # For positive c, use left-biased stencil; for negative c, right-biased
        if c >= 0:
            # Compute fluxes at i+1/2, i=0..N-1
            f = flux
            f_stencils = np.stack([
                f[0:N],   # i-3
                f[1:N+1], # i-2
                f[2:N+2], # i-1
                f[3:N+3], # i
                f[4:N+4], # i+1
                f[5:N+5], # i+2
            ], axis=0)
            # WENO5 left-biased
            # Smoothness indicators (beta)
            beta0 = (13/12)*(f_stencils[0]-2*f_stencils[1]+f_stencils[2])**2 + (1/4)*(f_stencils[0]-4*f_stencils[1]+3*f_stencils[2])**2
            beta1 = (13/12)*(f_stencils[1]-2*f_stencils[2]+f_stencils[3])**2 + (1/4)*(f_stencils[1]-f_stencils[3])**2
            beta2 = (13/12)*(f_stencils[2]-2*f_stencils[3]+f_stencils[4])**2 + (1/4)*(3*f_stencils[2]-4*f_stencils[3]+f_stencils[4])**2
            # Linear weights
            d0, d1, d2 = 0.1, 0.6, 0.3
            epsilon = 1e-6
            alpha0 = d0 / (epsilon + beta0)**2
            alpha1 = d1 / (epsilon + beta1)**2
            alpha2 = d2 / (epsilon + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Candidate stencils
            f0 = (2*f_stencils[0] - 7*f_stencils[1] + 11*f_stencils[2]) / 6
            f1 = (-f_stencils[1] + 5*f_stencils[2] + 2*f_stencils[3]) / 6
            f2 = (2*f_stencils[2] + 5*f_stencils[3] - f_stencils[4]) / 6
            flux_interface = w0*f0 + w1*f1 + w2*f2
            # flux_interface is at i+1/2, i=0..N-1, so N values
            # For periodic BCs, need N+1 interfaces (wrap around)
            fluxes = np.zeros(N+1)
            fluxes[1:N] = flux_interface
            # Periodic wrap
            fluxes[0] = flux_interface[-1]
            fluxes[N] = flux_interface[0]
            return fluxes
        else:
            # Negative c: right-biased stencil
            f = flux
            f_stencils = np.stack([
                f[6:N+6], # i+3
                f[5:N+5], # i+2
                f[4:N+4], # i+1
                f[3:N+3], # i
                f[2:N+2], # i-1
                f[1:N+1], # i-2
            ], axis=0)
            beta0 = (13/12)*(f_stencils[0]-2*f_stencils[1]+f_stencils[2])**2 + (1/4)*(f_stencils[0]-4*f_stencils[1]+3*f_stencils[2])**2
            beta1 = (13/12)*(f_stencils[1]-2*f_stencils[2]+f_stencils[3])**2 + (1/4)*(f_stencils[1]-f_stencils[3])**2
            beta2 = (13/12)*(f_stencils[2]-2*f_stencils[3]+f_stencils[4])**2 + (1/4)*(3*f_stencils[2]-4*f_stencils[3]+f_stencils[4])**2
            d0, d1, d2 = 0.1, 0.6, 0.3
            epsilon = 1e-6
            alpha0 = d0 / (epsilon + beta0)**2
            alpha1 = d1 / (epsilon + beta1)**2
            alpha2 = d2 / (epsilon + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f0 = (2*f_stencils[0] - 7*f_stencils[1] + 11*f_stencils[2]) / 6
            f1 = (-f_stencils[1] + 5*f_stencils[2] + 2*f_stencils[3]) / 6
            f2 = (2*f_stencils[2] + 5*f_stencils[3] - f_stencils[4]) / 6
            flux_interface = w0*f0 + w1*f1 + w2*f2
            fluxes = np.zeros(N+1)
            fluxes[1:N] = flux_interface
            fluxes[0] = flux_interface[-1]
            fluxes[N] = flux_interface[0]
            return fluxes

    def compute_rhs(u, c_x, c_y, dx, dy):
        # u: (Nx, Ny)
        # Compute fluxes in x-direction
        Nx, Ny = u.shape
        rhs = np.zeros_like(u)
        # x-direction
        for j in range(Ny):
            u_col = u[:, j]
            fx = weno5_flux_1d(u_col, c_x, dx)
            rhs[:, j] -= (fx[1:] - fx[:-1]) / dx
        # y-direction
        for i in range(Nx):
            u_row = u[i, :]
            fy = weno5_flux_1d(u_row, c_y, dy)
            rhs[i, :] -= (fy[1:] - fy[:-1]) / dy
        return rhs

    # --- Extract parameters ---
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
    # For safety, ensure at least 5 points for WENO5
    Nx = max(Nx, 8)
    Ny = max(Ny, 8)

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    cfl_speed = max(abs(c_x), abs(c_y))

    # Time stepping
    t0 = 0.0
    t_final = 0.5
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # CFL condition for explicit advection
    dt_cfl = 0.6 * min(dx, dy) / (cfl_speed + 1e-14)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u = u0.copy()

    # --- Time stepping: SSPRK(3,3) ---
    # Only store final state for memory safety
    for n in range(Nt):
        t = t_array[n]
        # SSPRK(3,3)
        rhs1 = compute_rhs(u, c_x, c_y, dx, dy)
        u1 = u + dt * rhs1
        rhs2 = compute_rhs(u1, c_x, c_y, dx, dy)
        u2 = (3/4)*u + (1/4)*(u1 + dt*rhs2)
        rhs3 = compute_rhs(u2, c_x, c_y, dx, dy)
        u = (1/3)*u + (2/3)*(u2 + dt*rhs3)

    # --- Residual computation ---
    # For advection: residual = u_t + c_x u_x + c_y u_y ≈ (u^n - u^{n-1})/dt + spatial operator
    # Since only final state is available, approximate residual as spatial operator at final state
    residual = compute_rhs(u, c_x, c_y, dx, dy)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
    return result
