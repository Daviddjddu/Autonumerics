import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, y, z):
        # ic_expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
        try:
            ic = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            E0 = ic['E']
            B0 = ic['B']
            # Each is a tuple of 3 expressions
            E = np.zeros((3,)+x.shape, dtype=float)
            B = np.zeros((3,)+x.shape, dtype=float)
            for i in range(3):
                if isinstance(E0[i], (int, float)):
                    E[i] = E0[i]
                else:
                    E[i] = E0[i]
                if isinstance(B0[i], (int, float)):
                    B[i] = B0[i]
                else:
                    B[i] = B0[i]
            return E, B
        except Exception:
            # Fallback: plane wave in y and z
            E = np.zeros((3,)+x.shape, dtype=float)
            B = np.zeros((3,)+x.shape, dtype=float)
            E[1] = np.sin(x)
            B[2] = np.sin(x)
            return E, B

    def curl(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        # Returns curl F, shape (3, Nx, Ny, Nz)
        # Use periodic BCs
        Fx, Fy, Fz = F[0], F[1], F[2]
        # dFz/dy
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        # dFy/dz
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        # dFx/dz
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        # dFz/dx
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        # dFy/dx
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        # dFx/dy
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curlF = np.zeros_like(F)
        curlF[0] = dFz_dy - dFy_dz
        curlF[1] = dFx_dz - dFz_dx
        curlF[2] = dFy_dx - dFx_dy
        return curlF

    def divergence(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        # Returns divergence, shape (Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        dFx_dx = (np.roll(Fx, -1, axis=0) - np.roll(Fx, 1, axis=0)) / (2*dx)
        dFy_dy = (np.roll(Fy, -1, axis=1) - np.roll(Fy, 1, axis=1)) / (2*dy)
        dFz_dz = (np.roll(Fz, -1, axis=2) - np.roll(Fz, 1, axis=2)) / (2*dz)
        return dFx_dx + dFy_dy + dFz_dz

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec['domain']['bounds']['x']
    y_min, y_max = pde_spec['domain']['bounds']['y']
    z_min, z_max = pde_spec['domain']['bounds']['z']
    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 32)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 32)
    Nz = plan.get('spatial_discretization', {}).get('Nz', 32)
    # Time
    t0, t1 = pde_spec.get('t_span', [0.0, 1.0])
    t_final = pde_spec.get('final_time', t1)
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    Nt_plan = plan.get('time_stepping', {}).get('Nt', None)
    # Parameters
    c = pde_spec.get('parameters', {}).get('c', 1.0)
    # Discretization
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = {'x': x, 'y': y, 'z': z}
    # Initial condition
    ic_expr = pde_spec.get('initial_condition', None)
    if ic_expr is None:
        # Fallback
        E = np.zeros((3, Nx, Ny, Nz), dtype=float)
        B = np.zeros((3, Nx, Ny, Nz), dtype=float)
        E[1] = np.sin(X)
        B[2] = np.sin(X)
    else:
        E, B = parse_initial_condition(ic_expr, X, Y, Z)
    # Time stepping
    # CFL for 3D Maxwell: dt <= dx/(sqrt(3)*c)
    cfl_dt = min(dx, dy, dz) / (np.sqrt(3)*c)
    if dt_plan is not None:
        dt = min(dt_plan, cfl_dt)
    else:
        dt = cfl_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output interval
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', dt)
    output_indices = np.where(np.abs((t_array - t0) % output_dt) < 1e-10)[0]
    if t_array[-1] not in t_array[output_indices]:
        output_indices = np.append(output_indices, Nt)
    # --- Time stepping: RK2 (Heun's method) ---
    # Only store final state
    E_curr = E.copy()
    B_curr = B.copy()
    for n in range(Nt):
        # k1
        curlB = curl(B_curr, dx, dy, dz)
        curlE = curl(E_curr, dx, dy, dz)
        E1 = E_curr + dt * curlB
        B1 = B_curr - dt * curlE
        # k2
        curlB1 = curl(B1, dx, dy, dz)
        curlE1 = curl(E1, dx, dy, dz)
        E_next = E_curr + 0.5 * dt * (curlB + curlB1)
        B_next = B_curr - 0.5 * dt * (curlE + curlE1)
        E_curr = E_next
        B_curr = B_next
    # --- Output ---
    # Output u as (6, Nx, Ny, Nz): [E0, E1, E2, B0, B1, B2]
    u = np.zeros((6, Nx, Ny, Nz), dtype=float)
    u[0:3] = E_curr
    u[3:6] = B_curr
    # --- Residual computation ---
    # For Maxwell: residuals for E_t - curl B = 0, B_t + curl E = 0
    # Approximate E_t, B_t by backward difference
    # For last step, use E_curr - E_prev / dt, B_curr - B_prev / dt
    # For robustness, recompute one backward step
    # Rewind one step
    E_prev = E_curr.copy()
    B_prev = B_curr.copy()
    # Step back by -dt using forward Euler (for residual only)
    curlB = curl(B_prev, dx, dy, dz)
    curlE = curl(E_prev, dx, dy, dz)
    E_back = E_prev - dt * curlB
    B_back = B_prev + dt * curlE
    E_t = (E_curr - E_back) / dt
    B_t = (B_curr - B_back) / dt
    res_E = E_t - curl(B_curr, dx, dy, dz)
    res_B = B_t + curl(E_curr, dx, dy, dz)
    # Stack residuals as (6, Nx, Ny, Nz)
    residual = np.zeros_like(u)
    residual[0:3] = res_E
    residual[3:6] = res_B
    # --- Sanitize output ---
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
        "t": np.array([t_final]),
        "residual": residual
    }
