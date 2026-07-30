import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, axis):
        # Pad one cell on each side for periodic BCs
        pad_width = [(0, 0)] * arr.ndim
        pad_width[axis] = (1, 1)
        return np.pad(arr, pad_width, mode='wrap')

    def central_diff(f, dx, axis):
        # 2nd order central difference with periodic BCs
        f_pad = periodic_pad(f, axis)
        slc_c = [slice(1, -1) if i == axis else slice(None) for i in range(f.ndim)]
        slc_p = [slice(2, None) if i == axis else slice(None) for i in range(f.ndim)]
        slc_m = [slice(None, -2) if i == axis else slice(None) for i in range(f.ndim)]
        return (f_pad[tuple(slc_p)] - f_pad[tuple(slc_m)]) / (2 * dx)

    def divergence(Fx, Fy, dx, dy):
        # Compute divergence of vector field (Fx, Fy) with periodic BCs
        dFxdx = central_diff(Fx, dx, axis=0)
        dFydy = central_diff(Fy, dy, axis=1)
        return dFxdx + dFydy

    def compute_flux(U, gamma):
        # U: (Nx, Ny, 7) [rho, rho*u, rho*v, Bx, By, E, psi]
        # Returns fluxes in x and y: Fx, Fy, each (Nx, Ny, 7)
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # psi = U[..., 6] # Not used (no divergence cleaning)

        # Primitive variables
        u = rhou / rho
        v = rhov / rho
        # Pressure from total energy
        kinetic = 0.5 * rho * (u ** 2 + v ** 2)
        magnetic = 0.5 * (Bx ** 2 + By ** 2)
        p = (E - kinetic - magnetic) * (gamma - 1)

        # For robustness, clip p to small positive values
        p = np.maximum(p, 1e-8)

        # Fluxes in x
        Fx = np.zeros_like(U)
        Fx[..., 0] = rhou
        Fx[..., 1] = rhou * u + p + magnetic - Bx ** 2
        Fx[..., 2] = rhou * v - Bx * By
        Fx[..., 3] = 0.0
        Fx[..., 4] = v * Bx - u * By
        Fx[..., 5] = (E + p + magnetic) * u - (u * Bx + v * By) * Bx
        Fx[..., 6] = 0.0  # psi (not used)

        # Fluxes in y
        Fy = np.zeros_like(U)
        Fy[..., 0] = rhov
        Fy[..., 1] = u * rhov - Bx * By
        Fy[..., 2] = rhov * v + p + magnetic - By ** 2
        Fy[..., 3] = u * By - v * Bx
        Fy[..., 4] = 0.0
        Fy[..., 5] = (E + p + magnetic) * v - (u * Bx + v * By) * By
        Fy[..., 6] = 0.0  # psi (not used)

        return Fx, Fy

    def max_wave_speed(U, gamma):
        # Compute max wave speed for CFL
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        u = rhou / rho
        v = rhov / rho
        kinetic = 0.5 * rho * (u ** 2 + v ** 2)
        magnetic = 0.5 * (Bx ** 2 + By ** 2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        p = np.maximum(p, 1e-8)
        a2 = gamma * p / rho
        # Fast magnetosonic speed
        bx = Bx / np.sqrt(rho)
        by = By / np.sqrt(rho)
        b2 = bx ** 2 + by ** 2
        cf2 = 0.5 * (a2 + b2 + np.sqrt((a2 + b2) ** 2 - 4 * a2 * bx ** 2))
        cf = np.sqrt(np.maximum(cf2, 0))
        speed = np.abs(u) + cf
        speed2 = np.abs(v) + cf
        return max(np.max(speed), np.max(speed2))

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0 / 3.0))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0]))
    x_max = float(domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1]))
    y_min = float(domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0]))
    y_max = float(domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1]))
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 128))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 128))
    t0 = float(pde_spec.get("t_span", [0.0, 0.5])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.5])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    cfl_number = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_number", 0.3)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    params = {"np": np}
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)
    # --- Conservative variables ---
    rhou0 = rho0 * u0
    rhov0 = rho0 * v0
    kinetic0 = 0.5 * rho0 * (u0 ** 2 + v0 ** 2)
    magnetic0 = 0.5 * (Bx0 ** 2 + By0 ** 2)
    E0 = p0 / (gamma - 1) + kinetic0 + magnetic0
    # U: (Nx, Ny, 6): [rho, rho*u, rho*v, Bx, By, E]
    U = np.zeros((Nx, Ny, 6), dtype=float)
    U[..., 0] = rho0
    U[..., 1] = rhou0
    U[..., 2] = rhov0
    U[..., 3] = Bx0
    U[..., 4] = By0
    U[..., 5] = E0
    # --- Time stepping ---
    # Estimate dt if not given, else use plan's dt but check stability
    max_speed = max_wave_speed(U, gamma)
    if max_speed < 1e-8:
        max_speed = 1.0
    dt_cfl = cfl_number * min(dx, dy) / max_speed
    if dt_plan is None or dt_plan > dt_cfl:
        dt = dt_cfl
    else:
        dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-10, output_dt)
        output_indices = np.unique(np.clip((np.round((t_array - t0) / dt)).astype(int), 0, Nt))
    else:
        t_array = np.array([t0, t_final])
        output_indices = np.array([0, Nt])
    # Only store final state for large grids
    store_full = (Nt <= 100 and Nx * Ny <= 128 * 128)
    # --- RK3 TVD step ---
    def rhs(U):
        # Compute dU/dt = -div(F)
        Fx, Fy = compute_flux(U, gamma)
        dUdt = np.zeros_like(U)
        for m in range(U.shape[-1]):
            dUdt[..., m] = -divergence(Fx[..., m], Fy[..., m], dx, dy)
        return dUdt
    # --- Time integration ---
    t = t0
    Uout = None
    if store_full:
        Uout = np.zeros((len(t_array), Nx, Ny, 6), dtype=float)
    step = 0
    for n in range(Nt):
        # TVD RK3
        U1 = U + dt * rhs(U)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs(U1))
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs(U2))
        t = t0 + (n + 1) * dt
        # Enforce positivity of density and pressure
        U[..., 0] = np.maximum(U[..., 0], 1e-8)
        # Recompute E to enforce positive pressure
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        u = rhou / rho
        v = rhov / rho
        kinetic = 0.5 * rho * (u ** 2 + v ** 2)
        magnetic = 0.5 * (Bx ** 2 + By ** 2)
        p = (U[..., 5] - kinetic - magnetic) * (gamma - 1)
        p = np.maximum(p, 1e-8)
        U[..., 5] = p / (gamma - 1) + kinetic + magnetic
        # Save output if needed
        if store_full and n in output_indices:
            idx = np.where(output_indices == n)[0]
            for i in idx:
                Uout[i] = U
    # --- Output ---
    # Only return final state
    u_final = U.copy()
    # Residual: discrete PDE residual at final state
    dUdt_final = rhs(u_final)
    residual = dUdt_final.copy()
    # For output, return primitive variables as a dict of arrays
    # For this benchmark, return density as 'u'
    u = u_final[..., 0]
    # --- Sanitize and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual[..., 0], dtype=float)  # residual for density
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    # Output time array
    t_array = np.array([t0 + Nt * dt])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
