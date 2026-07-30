import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse grid and time parameters ---
    def get_grid_and_time(pde_spec, plan):
        # Domain bounds
        x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
        y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
        y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
        # Grid size
        Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
        # Coordinates (cell centers for FV)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
        y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
        # Time
        t0 = 0.0
        t_final = None
        if "t_span" in pde_spec:
            t0, t_final = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t_final = pde_spec["final_time"]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t_final = plan["time_stepping"]["t_final"]
        else:
            t_final = 1.0
        # dt and Nt
        dt_plan = plan.get("time_stepping", {}).get("dt", None)
        Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
        # Conservative dt: max(|a|), max(|b|) <= 0.5 (domain center), so max speed = sqrt(0.5^2 + 0.5^2) = ~0.707
        max_speed = np.sqrt(0.5**2 + 0.5**2)
        cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.8)
        dt_cfl = cfl * min(dx, dy) / max_speed
        if dt_plan is not None:
            dt = min(dt_plan, dt_cfl)
        else:
            dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
        # Output times
        output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
        if output_dt is not None and output_dt > 0:
            t_array = np.arange(t0, t_final + 1e-12, output_dt)
            if abs(t_array[-1] - t_final) > 1e-10:
                t_array = np.append(t_array, t_final)
        else:
            t_array = np.array([t0, t_final])
        return x, y, dx, dy, Nx, Ny, t0, t_final, dt, Nt, t_array

    # --- Helper: initial condition (Zalesak disk) ---
    def initial_condition(x, y):
        # x, y: 1D arrays
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Zalesak disk parameters
        R = pde_spec.get("parameters", {}).get("R", 0.15)
        slot_width = pde_spec.get("parameters", {}).get("slot_width", 0.05)
        slot_depth = pde_spec.get("parameters", {}).get("slot_depth", 0.25)
        slot_center = pde_spec.get("parameters", {}).get("slot_center", [0.5, 0.75])
        xc, yc = slot_center
        r = np.sqrt((X - xc)**2 + (Y - yc)**2)
        # Slot rectangle
        slot_x_half = slot_width / 2
        slot_y_top = yc + R
        slot_y_bottom = slot_y_top - slot_depth
        in_disk = r <= R
        in_slot = (np.abs(X - xc) <= slot_x_half) & (Y >= slot_y_bottom) & (Y <= slot_y_top)
        phi0 = np.where(in_disk & ~in_slot, 1.0, 0.0)
        return phi0

    # --- Helper: velocity field ---
    def velocity_field(x, y):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        X, Y = np.meshgrid(x, y, indexing='ij')
        a = -(Y - 0.5)
        b = X - 0.5
        return a, b

    # --- Helper: upwind FV fluxes ---
    def compute_flux(phi, a, b, dx, dy):
        # phi: (Nx, Ny), a, b: (Nx, Ny)
        Nx, Ny = phi.shape
        # x-fluxes at i+1/2, j
        flux_x = np.zeros((Nx+1, Ny))
        # a at faces: average of a at (i,j) and (i+1,j)
        a_face_x = 0.5 * (a[:-1, :] + a[1:, :])
        # Upwind: if a_face_x > 0, use phi[i,j], else phi[i+1,j]
        phi_pad_x = np.pad(phi, ((1,1),(0,0)), mode='edge')
        for i in range(Nx+1):
            a_face = 0.5 * (a[min(i,Nx-1), :] + a[max(i-1,0), :])
            mask = a_face >= 0
            flux_x[i, :] = np.where(mask, a_face * phi_pad_x[i, :], a_face * phi_pad_x[i+1, :])
        # y-fluxes at i, j+1/2
        flux_y = np.zeros((Nx, Ny+1))
        b_face_y = 0.5 * (b[:, :-1] + b[:, 1:])
        phi_pad_y = np.pad(phi, ((0,0),(1,1)), mode='edge')
        for j in range(Ny+1):
            b_face = 0.5 * (b[:, min(j,Ny-1)] + b[:, max(j-1,0)])
            mask = b_face >= 0
            flux_y[:, j] = np.where(mask, b_face * phi_pad_y[:, j], b_face * phi_pad_y[:, j+1])
        return flux_x, flux_y

    # --- Helper: FV update (1st order upwind) ---
    def fv_upwind_step(phi, a, b, dx, dy, dt):
        # Compute fluxes
        flux_x, flux_y = compute_flux(phi, a, b, dx, dy)
        # Divergence
        dphidt = -(flux_x[1:, :] - flux_x[:-1, :]) / dx - (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        return phi + dt * dphidt

    # --- Helper: boundary conditions (inflow-outflow) ---
    def apply_inflow_bc(phi, a, b, x, y):
        # For each boundary, set phi=0 where inflow (normal velocity < 0)
        Nx, Ny = phi.shape
        # Left (x=0)
        X0, Y0 = x[0], y
        a_left = -(Y0 - 0.5)
        b_left = X0 - 0.5
        n_left = np.array([-1, 0])
        v_left = a_left * n_left[0] + b_left * n_left[1]
        inflow_left = v_left < 0
        phi[0, inflow_left] = 0.0
        # Right (x=1)
        X1, Y1 = x[-1], y
        a_right = -(Y1 - 0.5)
        b_right = X1 - 0.5
        n_right = np.array([1, 0])
        v_right = a_right * n_right[0] + b_right * n_right[1]
        inflow_right = v_right < 0
        phi[-1, inflow_right] = 0.0
        # Bottom (y=0)
        Xb, Yb = x, y[0]
        a_bot = -(Yb - 0.5)
        b_bot = Xb - 0.5
        n_bot = np.array([0, -1])
        v_bot = a_bot * n_bot[0] + b_bot * n_bot[1]
        inflow_bot = v_bot < 0
        phi[inflow_bot, 0] = 0.0
        # Top (y=1)
        Xt, Yt = x, y[-1]
        a_top = -(Yt - 0.5)
        b_top = Xt - 0.5
        n_top = np.array([0, 1])
        v_top = a_top * n_top[0] + b_top * n_top[1]
        inflow_top = v_top < 0
        phi[inflow_top, -1] = 0.0
        return phi

    # --- Main routine ---
    x, y, dx, dy, Nx, Ny, t0, t_final, dt, Nt, t_array = get_grid_and_time(pde_spec, plan)
    coords = {"x": x, "y": y}
    # Initial condition
    try:
        X, Y = np.meshgrid(x, y, indexing='ij')
        phi0 = eval(pde_spec.get("initial_condition", ""), {"np": np, "x": X, "y": Y})
        phi0 = np.asarray(phi0, dtype=float)
        if phi0.shape != (Nx, Ny):
            raise ValueError
    except Exception:
        phi0 = initial_condition(x, y)
    phi = phi0.copy()
    # Precompute velocity field at cell centers
    a, b = velocity_field(x, y)
    # Time stepping: SSP RK2
    t = t0
    output_times = set(np.round(t_array/dt).astype(int))
    phi_out = None
    last_phi = phi.copy()
    for n in range(Nt):
        # Stage 1
        phi1 = fv_upwind_step(phi, a, b, dx, dy, dt)
        phi1 = apply_inflow_bc(phi1, a, b, x, y)
        # Stage 2
        phi2 = fv_upwind_step(phi1, a, b, dx, dy, dt)
        phi2 = apply_inflow_bc(phi2, a, b, x, y)
        phi = 0.5 * (phi + phi2)
        phi = apply_inflow_bc(phi, a, b, x, y)
        t += dt
        if n == Nt-2:
            last_phi = phi.copy()
    u = phi.copy()
    # Residual: discrete PDE at final state
    # Use backward difference in time if possible, else spatial operator only
    if Nt >= 2:
        # Use last two states to approximate time derivative
        res_time = (u - last_phi) / dt
        # Compute spatial operator at final state
        flux_x, flux_y = compute_flux(u, a, b, dx, dy)
        res_space = -(flux_x[1:, :] - flux_x[:-1, :]) / dx - (flux_y[:, 1:] - flux_y[:, :-1]) / dy
        residual = res_time + res_space
    else:
        # Fallback: spatial operator only
        flux_x, flux_y = compute_flux(u, a, b, dx, dy)
        residual = -(flux_x[1:, :] - flux_x[:-1, :]) / dx - (flux_y[:, 1:] - flux_y[:, :-1]) / dy
    # Output time array: only start and final time
    t_array = np.array([t0, t_final])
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
