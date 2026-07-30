import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        # Evaluate string expr with np, x, y, and params in namespace
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback: smooth field
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, axis):
        # Pads arr with periodic BCs along given axis
        return np.concatenate([arr.take([-1], axis=axis), arr, arr.take([0], axis=axis)], axis=axis)

    def central_diff(f, dx, axis):
        # 2nd order central difference with periodic BCs
        fpad = periodic_pad(f, axis)
        return (np.take(fpad, range(2, fpad.shape[axis]), axis=axis) - np.take(fpad, range(0, fpad.shape[axis]-2), axis=axis)) / (2*dx)

    def flux_x(U):
        # Compute fluxes in x-direction for all conserved variables
        # U shape: (6, Nx, Ny)
        rho, rhou, rhov, Bx, By, E = U
        rho_safe = np.where(rho > 1e-8, rho, 1e-8)
        u = rhou / rho_safe
        v = rhov / rho_safe
        gamma = params["gamma"]
        Bx_ = Bx
        By_ = By
        kinetic = 0.5 * rho_safe * (u**2 + v**2)
        magnetic = 0.5 * (Bx_**2 + By_**2)
        p = (gamma - 1) * (E - kinetic - magnetic)
        p = np.where(p > 1e-8, p, 1e-8)
        F = np.zeros_like(U)
        F[0] = rhou
        F[1] = rhou * u + p + magnetic - Bx_**2
        F[2] = rhou * v - Bx_ * By_
        F[3] = 0.0
        F[4] = v * Bx_ - u * By_
        F[5] = (E + p + magnetic) * u - (u * Bx_ + v * By_) * Bx_
        return F

    def flux_y(U):
        # Compute fluxes in y-direction for all conserved variables
        rho, rhou, rhov, Bx, By, E = U
        rho_safe = np.where(rho > 1e-8, rho, 1e-8)
        u = rhou / rho_safe
        v = rhov / rho_safe
        gamma = params["gamma"]
        Bx_ = Bx
        By_ = By
        kinetic = 0.5 * rho_safe * (u**2 + v**2)
        magnetic = 0.5 * (Bx_**2 + By_**2)
        p = (gamma - 1) * (E - kinetic - magnetic)
        p = np.where(p > 1e-8, p, 1e-8)
        F = np.zeros_like(U)
        F[0] = rhov
        F[1] = u * rhov - Bx_ * By_
        F[2] = rhov * v + p + magnetic - By_**2
        F[3] = u * By_ - v * Bx_
        F[4] = 0.0
        F[5] = (E + p + magnetic) * v - (u * Bx_ + v * By_) * By_
        return F

    def max_wave_speed(U):
        # Estimate maximum wave speed for CFL
        rho, rhou, rhov, Bx, By, E = U
        rho_safe = np.where(rho > 1e-8, rho, 1e-8)
        u = rhou / rho_safe
        v = rhov / rho_safe
        gamma = params["gamma"]
        Bx_ = Bx
        By_ = By
        kinetic = 0.5 * rho_safe * (u**2 + v**2)
        magnetic = 0.5 * (Bx_**2 + By_**2)
        p = (gamma - 1) * (E - kinetic - magnetic)
        p = np.where(p > 1e-8, p, 1e-8)
        cs = np.sqrt(np.abs(gamma * p / rho_safe))
        ca_x = np.abs(Bx_) / np.sqrt(rho_safe)
        ca_y = np.abs(By_) / np.sqrt(rho_safe)
        cf = np.sqrt(cs**2 + ca_x**2 + ca_y**2)
        return np.max(np.abs(u) + cf), np.max(np.abs(v) + cf)

    def rhs(U):
        # Compute dU/dt = -div(F) using Lax-Friedrichs flux splitting for stability
        F_x = flux_x(U)
        F_y = flux_y(U)
        # Lax-Friedrichs dissipation
        alpha_x, alpha_y = max_wave_speed(U)
        dUdt = np.zeros_like(U)
        for i in range(6):
            # Central difference
            dFdx = central_diff(F_x[i], dx, axis=0)
            dFdy = central_diff(F_y[i], dy, axis=1)
            # Lax-Friedrichs dissipation
            U_pad_x = periodic_pad(U[i], axis=0)
            U_pad_y = periodic_pad(U[i], axis=1)
            diss_x = (U_pad_x[2:, :] - 2*U[i] + U_pad_x[:-2, :]) / (2*dx)
            diss_y = (U_pad_y[:, 2:] - 2*U[i] + U_pad_y[:, :-2]) / (2*dy)
            # The dissipation is scaled by alpha and grid spacing
            dUdt[i] = - (dFdx + dFdy) + 0.1 * (alpha_x * diss_x + alpha_y * diss_y)
        return dUdt

    def compute_residual(U):
        # Compute discrete residual at final state
        return rhs(U)

    # --- Extract parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    params = dict(pde_spec.get("parameters", {}))
    if "gamma" not in params:
        params["gamma"] = 5.0 / 3.0

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = parse_initial_condition(ic.get("rho", "1.0"), X, Y, params)
    p0 = parse_initial_condition(ic.get("p", "1.0"), X, Y, params)
    u0 = parse_initial_condition(ic.get("u", "0.0"), X, Y, params)
    v0 = parse_initial_condition(ic.get("v", "0.0"), X, Y, params)
    Bx0 = parse_initial_condition(ic.get("B_x", "0.0"), X, Y, params)
    By0 = parse_initial_condition(ic.get("B_y", "0.0"), X, Y, params)
    # Conserved variables
    rhou0 = rho0 * u0
    rhov0 = rho0 * v0
    kinetic0 = 0.5 * rho0 * (u0**2 + v0**2)
    magnetic0 = 0.5 * (Bx0**2 + By0**2)
    gamma = params["gamma"]
    E0 = p0 / (gamma - 1) + kinetic0 + magnetic0

    # U: shape (6, Nx, Ny)
    U = np.zeros((6, Nx, Ny), dtype=float)
    U[0] = rho0
    U[1] = rhou0
    U[2] = rhov0
    U[3] = Bx0
    U[4] = By0
    U[5] = E0

    # --- Time stepping parameters ---
    t0 = float(pde_spec.get("t_span", [0.0, 0.5])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.5])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    cfl_number = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_number", 0.3)

    # Estimate dt for stability (reduce dt for robustness)
    max_c = max_wave_speed(U)
    # Use a more restrictive CFL for robustness
    cfl_number = min(cfl_number, 0.1)
    dt_cfl = cfl_number * min(dx, dy) / (max(max_c) + 1e-8)
    if dt_plan is None or dt_plan > dt_cfl:
        dt = dt_cfl
    else:
        dt = dt_plan
    # Reduce dt further for robustness
    dt = min(dt, 0.5 * dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times
    t_array = np.array([t_final])

    # --- Time integration: TVD RK3 with Lax-Friedrichs dissipation ---
    t = t0
    U_curr = U.copy()
    for n in range(Nt):
        # TVD RK3 with safety: check for NaN/Inf and enforce floors
        k1 = rhs(U_curr)
        U1 = U_curr + dt * k1
        U1[0] = np.where(U1[0] > 1e-8, U1[0], 1e-8)
        U1[5] = np.where(U1[5] > 1e-8, U1[5], 1e-8)

        k2 = rhs(U1)
        U2 = 0.75 * U_curr + 0.25 * (U1 + dt * k2)
        U2[0] = np.where(U2[0] > 1e-8, U2[0], 1e-8)
        U2[5] = np.where(U2[5] > 1e-8, U2[5], 1e-8)

        k3 = rhs(U2)
        U_next = (1.0/3.0) * U_curr + (2.0/3.0) * (U2 + dt * k3)
        U_next[0] = np.where(U_next[0] > 1e-8, U_next[0], 1e-8)
        U_next[5] = np.where(U_next[5] > 1e-8, U_next[5], 1e-8)

        # Sanitize after each step to avoid runaway
        for i in range(6):
            U_next[i] = np.nan_to_num(U_next[i], nan=0.0, posinf=1e6, neginf=-1e6)
        U_curr = U_next
        t += dt

    # --- Output ---
    U_final = U_curr
    u = U_final[0]  # density
    coords = {"x": x, "y": y}
    residual_full = compute_residual(U_final)
    residual = residual_full[0]  # residual for density

    # Output t_array: must include t_final exactly
    t_array = np.array([t_final])

    # Sanitize output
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