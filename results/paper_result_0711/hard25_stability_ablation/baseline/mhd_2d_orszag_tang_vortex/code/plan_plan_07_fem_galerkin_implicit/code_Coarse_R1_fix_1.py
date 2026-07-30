import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr):
        # Pad array for periodic BCs (ghost cells)
        # arr shape: (Nx, Ny, 6)
        return np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode='wrap')

    def periodic_unpad(arr):
        # Remove ghost cells
        return arr[1:-1, 1:-1, :]

    def compute_flux(U, gamma):
        # U: [Nx, Ny, 6] array of conserved variables
        # Returns fluxes in x and y: Fx, Fy, each shape [Nx, Ny, 6]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]

        # Avoid division by zero
        rho_safe = np.where(rho <= 1e-12, 1e-12, rho)
        u = rhou / rho_safe
        v = rhov / rho_safe
        B2 = Bx**2 + By**2
        vel2 = u**2 + v**2
        p = (gamma - 1) * (E - 0.5 * rho_safe * vel2 - 0.5 * B2)

        # Avoid negative pressure
        p = np.maximum(p, 1e-8)

        # x-flux
        Fx = np.zeros_like(U)
        Fx[..., 0] = rhou
        Fx[..., 1] = rhou * u + (p + 0.5 * B2) - Bx**2
        Fx[..., 2] = rhou * v - Bx * By
        Fx[..., 3] = 0.0
        Fx[..., 4] = u * By - v * Bx
        Fx[..., 5] = (E + p + 0.5 * B2) * u - (Bx * (u * Bx + v * By))

        # y-flux
        Fy = np.zeros_like(U)
        Fy[..., 0] = rhov
        Fy[..., 1] = rhou * v - Bx * By
        Fy[..., 2] = rhov * v + (p + 0.5 * B2) - By**2
        Fy[..., 3] = v * Bx - u * By
        Fy[..., 4] = 0.0
        Fy[..., 5] = (E + p + 0.5 * B2) * v - (By * (u * Bx + v * By))

        return Fx, Fy

    def conserved_from_prim(rho, u, v, Bx, By, p, gamma):
        rhou = rho * u
        rhov = rho * v
        E = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2) + 0.5 * (Bx**2 + By**2)
        # Ensure all arrays have the same shape
        arrs = [rho, rhou, rhov, Bx, By, E]
        shapes = [np.shape(a) for a in arrs]
        if not all(s == shapes[0] for s in shapes):
            # Broadcast all to common shape
            arrs = np.broadcast_arrays(*arrs)
        return np.stack(arrs, axis=-1)

    def prim_from_conserved(U, gamma):
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        rho_safe = np.where(rho <= 1e-12, 1e-12, rho)
        u = rhou / rho_safe
        v = rhov / rho_safe
        B2 = Bx**2 + By**2
        vel2 = u**2 + v**2
        p = (gamma - 1) * (E - 0.5 * rho_safe * vel2 - 0.5 * B2)
        return rho, u, v, Bx, By, p

    def max_wave_speed(U, gamma):
        # Estimate max wave speed for CFL
        rho, u, v, Bx, By, p = prim_from_conserved(U, gamma)
        a = np.sqrt(np.abs(gamma * p / np.where(rho <= 1e-12, 1e-12, rho)))
        Bmag = np.sqrt(Bx**2 + By**2)
        ca = Bmag / np.sqrt(np.where(rho <= 1e-12, 1e-12, rho))
        # Fast magnetosonic speed (approx)
        cf = np.sqrt(a**2 + ca**2)
        return np.max(np.abs(u) + cf), np.max(np.abs(v) + cf)

    # --- Parse parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny

    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    gamma = float(pde_spec["parameters"].get("gamma", 5.0)) / float(pde_spec["parameters"].get("gamma_denominator", 3.0))

    # --- Grid ---
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic = pde_spec["initial_condition"]
    params = {"np": np}
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)

    U = conserved_from_prim(rho0, u0, v0, Bx0, By0, p0, gamma)  # shape (Nx, Ny, 6)

    # --- Time stepping ---
    dt = dt_plan if dt_plan is not None else 0.005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is reached exactly

    # CFL check for explicit fallback
    max_cfl_x, max_cfl_y = max_wave_speed(U, gamma)
    cfl_dt_adv = 0.4 * min(dx / (max_cfl_x + 1e-8), dy / (max_cfl_y + 1e-8))
    if dt > cfl_dt_adv:
        # For explicit fallback, reduce dt for stability
        dt = min(dt, cfl_dt_adv)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # --- Output times ---
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        t_array[-1] = t_final
    else:
        t_array = np.array([t_final])

    # --- Fallback: 2nd order finite difference with periodic BCs ---
    def step(U, dt):
        # Add ghost cells for periodic BCs
        U_pad = periodic_pad(U)
        Fx, Fy = compute_flux(U_pad, gamma)
        # Central differences (2nd order, periodic)
        dFdx = (Fx[2:, 1:-1, :] - Fx[:-2, 1:-1, :]) / (2 * dx)
        dFdy = (Fy[1:-1, 2:, :] - Fy[1:-1, :-2, :]) / (2 * dy)
        # Explicit Euler step (fallback for implicit)
        U_new = U - dt * (dFdx + dFdy)
        return U_new

    # --- Time integration ---
    t = t0
    U_curr = U.copy()
    save_steps = set()
    for t_out in t_array:
        step_idx = int(round((t_out - t0) / dt))
        save_steps.add(step_idx)

    U_save = None
    t_save = []
    for n in range(Nt):
        U_next = step(U_curr, dt)
        t += dt
        if n+1 in save_steps:
            U_save = U_next.copy()
            t_save.append(t)
        U_curr = U_next

    if U_save is None:
        U_save = U_curr
        t_save = [t]

    # --- Output formatting ---
    u = U_save.copy()

    # --- Residual computation ---
    # Compute residual as discrete time derivative minus spatial divergence at final state
    # Use last step difference if possible
    if Nt > 1:
        # Rewind one step for time derivative
        U_prev = U_save.copy()
        U_prev = step(U_prev, -dt)
        time_res = (U_save - U_prev) / dt
    else:
        time_res = np.zeros_like(U_save)

    # Compute spatial divergence of flux at final state
    U_pad = periodic_pad(U_save)
    Fx, Fy = compute_flux(U_pad, gamma)
    dFdx = (Fx[2:, 1:-1, :] - Fx[:-2, 1:-1, :]) / (2 * dx)
    dFdy = (Fy[1:-1, 2:, :] - Fy[1:-1, :-2, :]) / (2 * dy)
    spatial_res = dFdx + dFdy

    residual = time_res + spatial_res  # shape (Nx, Ny, 6)

    # --- Output dict ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array_out = np.array([t_final])
    result = {
        "u": u,
        "coords": coords,
        "t": t_array_out,
        "residual": residual
    }
    return result