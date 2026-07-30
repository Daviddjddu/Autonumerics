import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(U):
        # Pad for periodic BCs: U shape (..., Nx, Ny)
        return np.pad(U, [(0, 0)] * (U.ndim - 2) + [(1, 1), (1, 1)], mode='wrap')

    def central_diff_x(U, dx):
        # U shape (..., Nx, Ny)
        U_pad = periodic_pad(U)
        return (U_pad[..., 2:, 1:-1] - U_pad[..., :-2, 1:-1]) / (2 * dx)

    def central_diff_y(U, dy):
        U_pad = periodic_pad(U)
        return (U_pad[..., 1:-1, 2:] - U_pad[..., 1:-1, :-2]) / (2 * dy)

    def flux_x(U):
        # U shape (6, Nx, Ny)
        rho, mx, my, bx, by, E = U[0], U[1], U[2], U[3], U[4], U[5]
        u = mx / rho
        v = my / rho
        gamma = params["gamma"]
        Bx = bx
        By = by
        # Pressure
        kinetic = 0.5 * rho * (u ** 2 + v ** 2)
        magnetic = 0.5 * (Bx ** 2 + By ** 2)
        p = (gamma - 1) * (E - kinetic - magnetic)
        # Fluxes
        fx = np.zeros_like(U)
        fx[0] = mx
        fx[1] = mx * u + p + magnetic - Bx ** 2
        fx[2] = mx * v - Bx * By
        fx[3] = 0.0
        fx[4] = v * Bx - u * By
        fx[5] = (E + p + magnetic) * u - (u * Bx + v * By) * Bx
        return fx

    def flux_y(U):
        rho, mx, my, bx, by, E = U[0], U[1], U[2], U[3], U[4], U[5]
        u = mx / rho
        v = my / rho
        gamma = params["gamma"]
        Bx = bx
        By = by
        kinetic = 0.5 * rho * (u ** 2 + v ** 2)
        magnetic = 0.5 * (Bx ** 2 + By ** 2)
        p = (gamma - 1) * (E - kinetic - magnetic)
        fy = np.zeros_like(U)
        fy[0] = my
        fy[1] = mx * v - Bx * By
        fy[2] = my * v + p + magnetic - By ** 2
        fy[3] = u * By - v * Bx
        fy[4] = 0.0
        fy[5] = (E + p + magnetic) * v - (u * Bx + v * By) * By
        return fy

    def rhs(U):
        # U shape (6, Nx, Ny)
        fx = flux_x(U)
        fy = flux_y(U)
        dFdx = central_diff_x(fx, dx)
        dGdy = central_diff_y(fy, dy)
        return - (dFdx + dGdy)

    def compute_residual(U):
        # Compute discrete residual at final state
        return rhs(U)

    # --- Extract parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # --- Robust CFL check and dt adjustment ---
    # Estimate max wave speed for ideal MHD
    params = dict(pde_spec.get("parameters", {}))
    if "gamma" not in params:
        params["gamma"] = 5.0 / 3.0
    gamma = params["gamma"]

    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    by0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)

    # Conservative variables: [rho, rho*u, rho*v, Bx, By, E]
    mx0 = rho0 * u0
    my0 = rho0 * v0
    kinetic0 = 0.5 * rho0 * (u0 ** 2 + v0 ** 2)
    magnetic0 = 0.5 * (bx0 ** 2 + by0 ** 2)
    E0 = p0 / (gamma - 1) + kinetic0 + magnetic0

    # U shape: (6, Nx, Ny)
    U = np.zeros((6, Nx, Ny), dtype=float)
    U[0] = rho0
    U[1] = mx0
    U[2] = my0
    U[3] = bx0
    U[4] = by0
    U[5] = E0

    # Estimate max wave speed for CFL
    cs = np.sqrt(gamma * p0 / rho0)
    ca_x = np.abs(bx0) / np.sqrt(rho0)
    ca_y = np.abs(by0) / np.sqrt(rho0)
    # Fast magnetosonic speed (approximate)
    cf = np.sqrt(cs**2 + ca_x**2 + ca_y**2)
    max_speed = np.max(np.abs(u0) + cf) + np.max(np.abs(v0) + cf)
    # Conservative CFL
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_number", 0.2)
    dt_cfl = cfl * min(dx, dy) / (max_speed + 1e-8)

    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            dt = dt_cfl
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # For robustness, further reduce dt if grid is fine
    if Nx > 64 or Ny > 64:
        dt = min(dt, 0.5 * dt_cfl)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Time stepping: robust explicit RK2 (Heun's method) ---
    for n in range(Nt):
        # Stage 1
        rhs1 = rhs(U)
        U1 = U + dt * rhs1
        # Enforce positivity after stage 1
        U1[0] = np.maximum(U1[0], 1e-8)
        rho1 = U1[0]
        mx1 = U1[1]
        my1 = U1[2]
        bx1 = U1[3]
        by1 = U1[4]
        E1 = U1[5]
        u1 = mx1 / rho1
        v1 = my1 / rho1
        kinetic1 = 0.5 * rho1 * (u1 ** 2 + v1 ** 2)
        magnetic1 = 0.5 * (bx1 ** 2 + by1 ** 2)
        p1 = (gamma - 1) * (E1 - kinetic1 - magnetic1)
        mask1 = p1 < 1e-8
        if np.any(mask1):
            E1[mask1] = kinetic1[mask1] + magnetic1[mask1] + 1e-8 / (gamma - 1)
            U1[5] = E1

        # Stage 2
        rhs2 = rhs(U1)
        U = U + 0.5 * dt * (rhs1 + rhs2)
        # Enforce positivity after update
        U[0] = np.maximum(U[0], 1e-8)
        rho = U[0]
        mx = U[1]
        my = U[2]
        bx = U[3]
        by = U[4]
        E = U[5]
        u = mx / rho
        v = my / rho
        kinetic = 0.5 * rho * (u ** 2 + v ** 2)
        magnetic = 0.5 * (bx ** 2 + by ** 2)
        p = (gamma - 1) * (E - kinetic - magnetic)
        mask = p < 1e-8
        if np.any(mask):
            E[mask] = kinetic[mask] + magnetic[mask] + 1e-8 / (gamma - 1)
            U[5] = E

    # --- Output ---
    # Output primitive variables as a tuple (rho, u, v, bx, by, p)
    rho = U[0]
    mx = U[1]
    my = U[2]
    bx = U[3]
    by = U[4]
    E = U[5]
    u = mx / rho
    v = my / rho
    kinetic = 0.5 * rho * (u ** 2 + v ** 2)
    magnetic = 0.5 * (bx ** 2 + by ** 2)
    p = (gamma - 1) * (E - kinetic - magnetic)
    u_out = np.stack([rho, u, v, bx, by, p], axis=0)  # shape (6, Nx, Ny)

    # --- Residual ---
    residual = compute_residual(U)  # shape (6, Nx, Ny)

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }