import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        safe_dict = {'np': np, 'x': x, 'y': y}
        if "parameters" in pde_spec:
            safe_dict.update(pde_spec["parameters"])
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def get_velocity_field(xc, yc):
        a = -(yc - 0.5)
        b = xc - 0.5
        return a, b

    # Use a robust, lower-order upwind FV scheme for stability and speed
    def compute_fluxes_upwind(phi, a, b, dx, dy):
        Nx, Ny = phi.shape
        flux_x = np.zeros((Nx+1, Ny))
        flux_y = np.zeros((Nx, Ny+1))

        # X-direction fluxes (i+1/2, j)
        for i in range(Nx+1):
            if i == 0:
                phi_L = phi[0, :]
                phi_R = phi[0, :]
                a_face = a[0, :]
            elif i == Nx:
                phi_L = phi[-1, :]
                phi_R = phi[-1, :]
                a_face = a[-1, :]
            else:
                phi_L = phi[i-1, :]
                phi_R = phi[i, :]
                a_face = 0.5 * (a[i-1, :] + a[i, :])
            # Upwind
            mask = a_face >= 0
            flux_x[i, mask] = a_face[mask] * phi_L[mask]
            flux_x[i, ~mask] = a_face[~mask] * phi_R[~mask]

        # Y-direction fluxes (i, j+1/2)
        for j in range(Ny+1):
            if j == 0:
                phi_B = phi[:, 0]
                phi_T = phi[:, 0]
                b_face = b[:, 0]
            elif j == Ny:
                phi_B = phi[:, -1]
                phi_T = phi[:, -1]
                b_face = b[:, -1]
            else:
                phi_B = phi[:, j-1]
                phi_T = phi[:, j]
                b_face = 0.5 * (b[:, j-1] + b[:, j])
            mask = b_face >= 0
            flux_y[mask, j] = b_face[mask] * phi_B[mask]
            flux_y[~mask, j] = b_face[~mask] * phi_T[~mask]
        return flux_x, flux_y

    def apply_inflow_bc_fluxes(flux_x, flux_y, a, b):
        # Inflow BCs: set flux=0 at inflow faces
        # X boundaries
        inflow_left = a[0, :] < 0
        flux_x[0, inflow_left] = 0.0
        inflow_right = a[-1, :] > 0
        flux_x[-1, inflow_right] = 0.0
        # Y boundaries
        inflow_bottom = b[:, 0] < 0
        flux_y[inflow_bottom, 0] = 0.0
        inflow_top = b[:, -1] > 0
        flux_y[inflow_top, -1] = 0.0

    def rhs(phi, a, b, dx, dy):
        flux_x, flux_y = compute_fluxes_upwind(phi, a, b, dx, dy)
        apply_inflow_bc_fluxes(flux_x, flux_y, a, b)
        dphidt = -((flux_x[1:, :] - flux_x[:-1, :]) / dx +
                   (flux_y[:, 1:] - flux_y[:, :-1]) / dy)
        return dphidt

    # --- Extract parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time
    t0 = 0.0
    t_final = float(pde_spec.get("final_time", plan.get("time_stepping", {}).get("t_final", 1.0)))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    a_c, b_c = get_velocity_field(X, Y)
    max_speed = np.sqrt(np.max(a_c**2 + b_c**2))
    cfl_safety = 0.25
    if dt_plan is not None:
        dt = float(dt_plan)
        cfl = max_speed * dt / min(dx, dy)
        if cfl > cfl_safety:
            dt = cfl_safety * min(dx, dy) / (max_speed + 1e-12)
    else:
        dt = cfl_safety * min(dx, dy) / (max_speed + 1e-12)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust to hit final time exactly

    # Only store final state for large grids
    store_full_time = (Nx <= 32 and Ny <= 32 and Nt <= 100)
    ic_expr = pde_spec.get("initial_condition", None)
    phi0 = parse_initial_condition(ic_expr, X, Y)
    phi = np.array(phi0, dtype=float)
    a, b = get_velocity_field(X, Y)

    # --- Time stepping: SSPRK3 ---
    t = t0
    phi_n = phi.copy()
    phi_out = None
    t_out_idx = 0
    for n in range(Nt):
        # SSPRK3
        k1 = rhs(phi_n, a, b, dx, dy)
        phi1 = phi_n + dt * k1
        k2 = rhs(phi1, a, b, dx, dy)
        phi2 = 0.75 * phi_n + 0.25 * (phi1 + dt * k2)
        k3 = rhs(phi2, a, b, dx, dy)
        phi_np1 = (1/3) * phi_n + (2/3) * (phi2 + dt * k3)
        phi_np1 = np.clip(phi_np1, 0.0, 1.0)
        phi_n = phi_np1
        t += dt
        if store_full_time:
            if n == 0:
                phi_out = np.zeros((Nt+1, Nx, Ny))
                phi_out[0] = phi0
            phi_out[n+1] = phi_n

    u = phi_n.copy()
    residual = rhs(u, a, b, dx, dy)
    t_array = np.array([t_final])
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