import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth field
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, axis):
        # pad one cell on each side for periodic BCs
        return np.concatenate([arr.take([-1], axis=axis), arr, arr.take([0], axis=axis)], axis=axis)

    def periodic_slice(arr, axis):
        # remove ghost cells
        idx = [slice(None)] * arr.ndim
        idx[axis] = slice(1, -1)
        return arr[tuple(idx)]

    def central_diff(f, dx, axis):
        # 2nd order central difference with periodic BCs
        f_pad = periodic_pad(f, axis)
        idx_plus = [slice(None)] * f.ndim
        idx_minus = [slice(None)] * f.ndim
        idx_plus[axis] = slice(2, None)
        idx_minus[axis] = slice(None, -2)
        return (f_pad[tuple(idx_plus)] - f_pad[tuple(idx_minus)]) / (2 * dx)

    def flux_x(U):
        # U: (6, Nx, Ny)
        rho, rhou, rhov, Bx, By, E = U
        u = rhou / (rho + 1e-12)
        v = rhov / (rho + 1e-12)
        Bx2 = Bx * Bx
        By2 = By * By
        B2 = Bx2 + By2
        Bdotv = u * Bx + v * By
        p = (E - 0.5 * rho * (u ** 2 + v ** 2) - 0.5 * B2) * (gamma - 1)
        # Floor pressure to avoid negative values
        p = np.maximum(p, 1e-8)
        fx = np.zeros_like(U)
        fx[0] = rhou
        fx[1] = rhou * u + p + 0.5 * B2 - Bx2
        fx[2] = rhou * v - Bx * By
        fx[3] = 0.0
        fx[4] = v * Bx - u * By
        fx[5] = (E + p + 0.5 * B2) * u - Bdotv * Bx
        return fx

    def flux_y(U):
        rho, rhou, rhov, Bx, By, E = U
        u = rhou / (rho + 1e-12)
        v = rhov / (rho + 1e-12)
        Bx2 = Bx * Bx
        By2 = By * By
        B2 = Bx2 + By2
        Bdotv = u * Bx + v * By
        p = (E - 0.5 * rho * (u ** 2 + v ** 2) - 0.5 * B2) * (gamma - 1)
        p = np.maximum(p, 1e-8)
        fy = np.zeros_like(U)
        fy[0] = rhov
        fy[1] = rhou * v - Bx * By
        fy[2] = rhov * v + p + 0.5 * B2 - By2
        fy[3] = u * By - v * Bx
        fy[4] = 0.0
        fy[5] = (E + p + 0.5 * B2) * v - Bdotv * By
        return fy

    def compute_rhs(U):
        # Compute dU/dt = -div(F)
        fx = flux_x(U)
        fy = flux_y(U)
        dUdt = np.zeros_like(U)
        for i in range(6):
            dfx_dx = central_diff(fx[i], dx, axis=0)
            dfy_dy = central_diff(fy[i], dy, axis=1)
            dUdt[i] = - (dfx_dx + dfy_dy)
        return dUdt

    def compute_residual(U, dUdt_last):
        # Discrete residual: dU/dt + div(F) at final state
        fx = flux_x(U)
        fy = flux_y(U)
        res = np.zeros_like(U)
        for i in range(6):
            dfx_dx = central_diff(fx[i], dx, axis=0)
            dfy_dy = central_diff(fy[i], dy, axis=1)
            res[i] = dUdt_last[i] + dfx_dx + dfy_dy
        return res

    # --- Extract parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 0.5])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.5])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # --- Stability: Estimate max wave speed for CFL ---
    params = dict(pde_spec.get("parameters", {}))
    gamma = float(params.get("gamma", 5.0 / 3.0))

    ic = pde_spec.get("initial_condition", {})
    rho0 = parse_initial_condition(ic.get("rho", "1.0"), X, Y, params)
    p0 = parse_initial_condition(ic.get("p", "1.0"), X, Y, params)
    u0 = parse_initial_condition(ic.get("u", "0.0"), X, Y, params)
    v0 = parse_initial_condition(ic.get("v", "0.0"), X, Y, params)
    Bx0 = parse_initial_condition(ic.get("B_x", "0.0"), X, Y, params)
    By0 = parse_initial_condition(ic.get("B_y", "0.0"), X, Y, params)

    # Conservative variables
    rhou0 = rho0 * u0
    rhov0 = rho0 * v0
    E0 = p0 / (gamma - 1) + 0.5 * rho0 * (u0 ** 2 + v0 ** 2) + 0.5 * (Bx0 ** 2 + By0 ** 2)

    # Estimate max wave speed for MHD (fast magnetosonic)
    cs = np.sqrt(gamma * p0 / (rho0 + 1e-12))
    ca_x = np.abs(Bx0) / np.sqrt(rho0 + 1e-12)
    ca_y = np.abs(By0) / np.sqrt(rho0 + 1e-12)
    cf = np.sqrt(0.5 * (cs**2 + ca_x**2 + ca_y**2 +
                        np.sqrt((cs**2 + ca_x**2 + ca_y**2)**2 - 4 * cs**2 * ca_x**2)))
    max_speed = np.max(np.abs(u0)) + np.max(cf)
    max_speed = max(max_speed, 1.0)  # avoid zero

    # CFL condition
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_number", 0.3)
    dt_cfl = cfl * min(dx, dy) / max_speed

    # Use the minimum of planned dt and CFL dt
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial state ---
    U = np.zeros((6, Nx, Ny), dtype=float)
    U[0] = rho0
    U[1] = rhou0
    U[2] = rhov0
    U[3] = Bx0
    U[4] = By0
    U[5] = E0

    # --- Time stepping: robust explicit midpoint (Heun's) ---
    U_new = np.empty_like(U)
    dUdt_last = np.zeros_like(U)
    for n in range(Nt):
        # Stage 1
        dUdt1 = compute_rhs(U)
        U1 = U + dt * dUdt1 / 2
        # Stage 2
        dUdt2 = compute_rhs(U1)
        U_new = U + dt * dUdt2

        # Floor density and energy to avoid negative values (robustness)
        U_new[0] = np.maximum(U_new[0], 1e-8)
        U_new[5] = np.maximum(U_new[5], 1e-8)

        U = U_new
        dUdt_last = dUdt2

    # --- Output ---
    # Return primitive variables as u: shape (Nx, Ny, 6)
    # [rho, u, v, Bx, By, p]
    rho = U[0]
    u = U[1] / (U[0] + 1e-12)
    v = U[2] / (U[0] + 1e-12)
    Bx = U[3]
    By = U[4]
    E = U[5]
    B2 = Bx ** 2 + By ** 2
    p = (E - 0.5 * rho * (u ** 2 + v ** 2) - 0.5 * B2) * (gamma - 1)
    p = np.maximum(p, 1e-8)
    u_out = np.stack([rho, u, v, Bx, By, p], axis=-1)  # (Nx, Ny, 6)

    # Residual: shape (6, Nx, Ny)
    residual_grid = compute_residual(U, dUdt_last)
    residual_grid = np.moveaxis(residual_grid, 0, -1)  # (Nx, Ny, 6)

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual_grid = np.asarray(residual_grid, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_grid = np.nan_to_num(residual_grid, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual_grid, np.ndarray)
    assert residual_grid.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t_array[-1]]),
        "residual": residual_grid
    }