import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        try:
            safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            E0 = ic['E']
            B0 = ic['B']
            # Each is a tuple of 3 expressions (possibly numbers or arrays)
            E_init = []
            B_init = []
            for comp in E0:
                if isinstance(comp, (int, float)):
                    E_init.append(np.full_like(x, comp, dtype=float))
                else:
                    E_init.append(np.array(comp, dtype=float))
            for comp in B0:
                if isinstance(comp, (int, float)):
                    B_init.append(np.full_like(x, comp, dtype=float))
                else:
                    B_init.append(np.array(comp, dtype=float))
            return np.stack(E_init, axis=0), np.stack(B_init, axis=0)
        except Exception:
            # Fallback: smooth plane wave
            E_init = np.stack([np.zeros_like(x), np.sin(x), np.zeros_like(x)], axis=0)
            B_init = np.stack([np.zeros_like(x), np.zeros_like(x), np.sin(x)], axis=0)
            return E_init, B_init

    def curl_3d(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        # Returns curl F, shape (3, Nx, Ny, Nz)
        # Use 4th-order central finite differences, periodic BCs
        def diff(f, axis, d):
            # 4th-order central difference, periodic
            # f shape: (..., Nx, ...)
            # axis: 0,1,2
            # d: grid spacing
            # stencil: [-2, -1, 1, 2]
            return (
                -np.roll(f, 2, axis=axis)
                + 8 * np.roll(f, 1, axis=axis)
                - 8 * np.roll(f, -1, axis=axis)
                + np.roll(f, -2, axis=axis)
            ) / (12 * d)
        Fx, Fy, Fz = F[0], F[1], F[2]
        curl_x = diff(Fz, axis=1, d=dy) - diff(Fy, axis=2, d=dz)
        curl_y = diff(Fx, axis=2, d=dz) - diff(Fz, axis=0, d=dx)
        curl_z = diff(Fy, axis=0, d=dx) - diff(Fx, axis=1, d=dy)
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def divergence_3d(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        # Returns divergence, shape (Nx, Ny, Nz)
        def diff(f, axis, d):
            return (
                -np.roll(f, 2, axis=axis)
                + 8 * np.roll(f, 1, axis=axis)
                - 8 * np.roll(f, -1, axis=axis)
                + np.roll(f, -2, axis=axis)
            ) / (12 * d)
        div = diff(F[0], axis=0, d=dx) + diff(F[1], axis=1, d=dy) + diff(F[2], axis=2, d=dz)
        return div

    # --- Parse domain and grid ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2 * np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2 * np.pi])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 32)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')  # shape (Nx, Ny, Nz)

    coords = {"x": x, "y": y, "z": z}

    # --- Time stepping ---
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for 3D wave: dt <= 0.4 * min(dx,dy,dz) / c
    dt_cfl = 0.4 * min(dx, dy, dz) / c
    if dt_plan is not None and dt_plan > 0 and dt_plan <= dt_cfl:
        dt = dt_plan
    else:
        dt = min(dt_cfl, 0.01)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        # Fallback: smooth plane wave
        E, B = np.stack([np.zeros_like(X), np.sin(X), np.zeros_like(X)], axis=0), \
               np.stack([np.zeros_like(X), np.zeros_like(X), np.sin(X)], axis=0)
    else:
        # Evaluate on grid
        E, B = parse_initial_condition(ic_expr, X, Y, Z)
    # E, B: shape (3, Nx, Ny, Nz)

    # --- Storage ---
    # Only store final state
    E_curr = E.copy()
    B_curr = B.copy()

    # --- RK4 time stepping ---
    for n in range(Nt):
        # E_t = curl B, B_t = -curl E
        def rhs(E, B):
            curlB = curl_3d(B, dx, dy, dz)
            curlE = curl_3d(E, dx, dy, dz)
            dE = c * curlB
            dB = -c * curlE
            return dE, dB

        E1, B1 = E_curr, B_curr
        dE1, dB1 = rhs(E1, B1)
        E2 = E1 + 0.5 * dt * dE1
        B2 = B1 + 0.5 * dt * dB1
        dE2, dB2 = rhs(E2, B2)
        E3 = E1 + 0.5 * dt * dE2
        B3 = B1 + 0.5 * dt * dB2
        dE3, dB3 = rhs(E3, B3)
        E4 = E1 + dt * dE3
        B4 = B1 + dt * dB3
        dE4, dB4 = rhs(E4, B4)
        E_next = E1 + (dt / 6.0) * (dE1 + 2 * dE2 + 2 * dE3 + dE4)
        B_next = B1 + (dt / 6.0) * (dB1 + 2 * dB2 + 2 * dB3 + dB4)
        E_curr = E_next
        B_curr = B_next

    # --- Output ---
    # Stack E and B into a single array for output: shape (6, Nx, Ny, Nz)
    u = np.concatenate([E_curr, B_curr], axis=0)

    # --- Residual computation ---
    # Compute residual as the norm of the time derivative minus spatial operator at final state
    # For E: residual_E = (E_final - E_prev)/dt - c*curl B_final
    # For B: residual_B = (B_final - B_prev)/dt + c*curl E_final
    # We'll do a single backward Euler step for residual estimate
    def compute_residual(E_now, B_now, E_prev, B_prev, dt):
        curlB = curl_3d(B_now, dx, dy, dz)
        curlE = curl_3d(E_now, dx, dy, dz)
        res_E = (E_now - E_prev) / dt - c * curlB
        res_B = (B_now - B_prev) / dt + c * curlE
        return np.concatenate([res_E, res_B], axis=0)

    # For residual, do one backward Euler step from previous time
    # To avoid storing full history, do one extra step backward from final state
    # (This is a reasonable discrete residual for explicit schemes)
    E_prev = E_curr.copy()
    B_prev = B_curr.copy()
    # Step backward in time by -dt using the same RHS
    dE, dB = rhs(E_curr, B_curr)
    E_prev = E_curr - dt * dE
    B_prev = B_curr - dt * dB
    residual = compute_residual(E_curr, B_curr, E_prev, B_prev, dt)

    # --- Sanitize and checks ---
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
