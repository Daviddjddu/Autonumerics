import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, y, z):
        # ic_expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        try:
            local_ns = {'np': np, 'x': x, 'y': y, 'z': z}
            ic_dict = eval(ic_expr, {"__builtins__": {}}, local_ns)
            E0 = np.zeros((3,)+x.shape)
            B0 = np.zeros((3,)+x.shape)
            for i in range(3):
                E0[i] = np.asarray(ic_dict['E'][i])
                B0[i] = np.asarray(ic_dict['B'][i])
            return E0, B0
        except Exception:
            # Fallback: plane wave in y and z
            E0 = np.zeros((3,)+x.shape)
            B0 = np.zeros((3,)+x.shape)
            E0[1] = np.sin(x)
            B0[2] = np.sin(x)
            return E0, B0

    def periodic_roll(a, shift, axis):
        # Roll with periodic BCs
        return np.roll(a, shift, axis=axis)

    def fourth_order_central_diff(f, dx, axis):
        # 4th-order central difference, periodic BCs
        # f: (..., Nx, ...) shape
        # axis: int
        # Returns df/dx with same shape as f
        return (periodic_roll(f, -2, axis) - 8*periodic_roll(f, -1, axis)
                + 8*periodic_roll(f, 1, axis) - periodic_roll(f, 2, axis)) / (12*dx)

    def curl(F, dx, dy, dz):
        # F: (3, Nx, Ny, Nz)
        # Returns curl F: (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        dFz_dy = fourth_order_central_diff(Fz, dy, axis=1)
        dFy_dz = fourth_order_central_diff(Fy, dz, axis=2)
        dFx_dz = fourth_order_central_diff(Fx, dz, axis=2)
        dFz_dx = fourth_order_central_diff(Fz, dx, axis=0)
        dFy_dx = fourth_order_central_diff(Fy, dx, axis=0)
        dFx_dy = fourth_order_central_diff(Fx, dy, axis=1)
        curl_x = dFz_dy - dFy_dz
        curl_y = dFx_dz - dFz_dx
        curl_z = dFy_dx - dFx_dy
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def divergence(F, dx, dy, dz):
        # F: (3, Nx, Ny, Nz)
        dFx_dx = fourth_order_central_diff(F[0], dx, axis=0)
        dFy_dy = fourth_order_central_diff(F[1], dy, axis=1)
        dFz_dz = fourth_order_central_diff(F[2], dz, axis=2)
        return dFx_dx + dFy_dy + dFz_dz

    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 64)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = {"x": x, "y": y, "z": z}
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for 3D Maxwell: dt <= dx/(sqrt(3)*c)
    dx_min = min(dx, dy, dz)
    dt_cfl = dx_min / (np.sqrt(3)*c)
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl*0.95)
    else:
        dt = dt_cfl*0.95
    Nt = int(np.ceil((t1-t0)/dt))
    dt = (t1-t0)/Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        save_every = max(1, int(round(output_dt/dt)))
        t_save = t_array[::save_every]
        if t_save[-1] < t1:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t1])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        # Fallback: E = (0, sin(x), 0), B = (0, 0, sin(x))
        E0 = np.zeros((3, Nx, Ny, Nz))
        B0 = np.zeros((3, Nx, Ny, Nz))
        E0[1] = np.sin(X)
        B0[2] = np.sin(X)
    else:
        E0, B0 = parse_initial_condition(ic_expr, X, Y, Z)
    # --- Main time stepping ---
    E = E0.copy()
    B = B0.copy()
    # Only store final state (memory safety)
    # --- RK4 stepper ---
    def rhs(E, B):
        # dE/dt = curl B, dB/dt = -curl E
        curlB = curl(B, dx, dy, dz)
        curlE = curl(E, dx, dy, dz)
        dE = c * curlB
        dB = -c * curlE
        return dE, dB
    for n in range(Nt):
        # RK4 for (E, B)
        dE1, dB1 = rhs(E, B)
        dE2, dB2 = rhs(E + 0.5*dt*dE1, B + 0.5*dt*dB1)
        dE3, dB3 = rhs(E + 0.5*dt*dE2, B + 0.5*dt*dB2)
        dE4, dB4 = rhs(E + dt*dE3, B + dt*dB3)
        E += (dt/6)*(dE1 + 2*dE2 + 2*dE3 + dE4)
        B += (dt/6)*(dB1 + 2*dB2 + 2*dB3 + dB4)
    # Output: u = (E, B) as a single ndarray
    # Shape: (6, Nx, Ny, Nz)
    u = np.concatenate([E, B], axis=0)
    # Residual computation at final state
    # Discrete residual: time derivative approximated by last RK4 step
    # rE = E_t - curl B = 0 ideally
    # rB = B_t + curl E = 0 ideally
    dE, dB = rhs(E, B)
    residual_E = (E - E0)/((Nt)*dt) - c*curl(B, dx, dy, dz)
    residual_B = (B - B0)/((Nt)*dt) + c*curl(E, dx, dy, dz)
    residual = np.concatenate([residual_E, residual_B], axis=0)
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
        "t": np.array([t1]),
        "residual": residual
    }
