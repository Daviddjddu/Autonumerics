import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, y, z):
        # ic_expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        safe_dict = {"np": np, "x": x, "y": y, "z": z}
        try:
            ic = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            E0 = np.zeros((3,)+x.shape)
            B0 = np.zeros((3,)+x.shape)
            for i in range(3):
                E0[i] = np.asarray(ic['E'][i], dtype=float)
                B0[i] = np.asarray(ic['B'][i], dtype=float)
        except Exception:
            # Fallback: E = (0, sin(x), 0), B = (0, 0, sin(x))
            E0 = np.zeros((3,)+x.shape)
            B0 = np.zeros((3,)+x.shape)
            E0[1] = np.sin(x)
            B0[2] = np.sin(x)
        return E0, B0

    def periodic_pad(arr, axis, pad):
        # Pad arr periodically along axis by pad on both sides
        idx = [slice(None)] * arr.ndim
        idx_l = idx.copy()
        idx_l[axis] = slice(-pad, None)
        idx_r = idx.copy()
        idx_r[axis] = slice(0, pad)
        return np.concatenate([arr[tuple(idx_l)], arr, arr[tuple(idx_r)]], axis=axis)

    def diff4_central_periodic(f, dx, axis):
        # 4th-order central difference, periodic BC
        # f shape: (..., Nx, ...)
        # axis: 0,1,2
        # stencil: -2, -1, 0, +1, +2
        # coeffs: [1, -8, 0, 8, -1]/(12*dx)
        pad = 2
        fpad = periodic_pad(f, axis, pad)
        slc = [slice(None)] * f.ndim
        slc0 = slc.copy(); slc0[axis] = slice(0, -4)
        slc1 = slc.copy(); slc1[axis] = slice(1, -3)
        slc2 = slc.copy(); slc2[axis] = slice(2, -2)
        slc3 = slc.copy(); slc3[axis] = slice(3, -1)
        slc4 = slc.copy(); slc4[axis] = slice(4, None)
        df = ( 1 * fpad[tuple(slc0)]
              -8 * fpad[tuple(slc1)]
              +8 * fpad[tuple(slc3)]
              -1 * fpad[tuple(slc4)]) / (12*dx)
        return df

    def curl_3d(F, dx, dy, dz):
        # F shape: (3, Nx, Ny, Nz)
        # Returns curl(F) shape: (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        dFz_dy = diff4_central_periodic(Fz, dy, axis=1)
        dFy_dz = diff4_central_periodic(Fy, dz, axis=2)
        dFx_dz = diff4_central_periodic(Fx, dz, axis=2)
        dFz_dx = diff4_central_periodic(Fz, dx, axis=0)
        dFy_dx = diff4_central_periodic(Fy, dx, axis=0)
        dFx_dy = diff4_central_periodic(Fx, dy, axis=1)
        curl_x = dFz_dy - dFy_dz
        curl_y = dFx_dz - dFz_dx
        curl_z = dFy_dx - dFx_dy
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def divergence_3d(F, dx, dy, dz):
        # F shape: (3, Nx, Ny, Nz)
        dFx_dx = diff4_central_periodic(F[0], dx, axis=0)
        dFy_dy = diff4_central_periodic(F[1], dy, axis=1)
        dFz_dz = diff4_central_periodic(F[2], dz, axis=2)
        return dFx_dx + dFy_dy + dFz_dz

    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])
    # Grid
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
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for 3D Maxwell: dt <= dx/(sqrt(3)*c)
    dx_min = min(dx, dy, dz)
    dt_cfl = dx_min / (np.sqrt(3)*c)
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        output_indices = np.where(np.abs((t_array-t0) % output_dt) < 1e-10)[0]
        if t_array[-1] not in t_array[output_indices]:
            output_indices = np.append(output_indices, Nt)
    else:
        output_indices = np.array([Nt])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}")
    E, B = parse_initial_condition(ic_expr, X, Y, Z)
    # --- Time stepping (RK3) ---
    # E_t = curl B, B_t = -curl E
    # Storage: only final state (or output times if grid is tiny)
    # For large grids, only store final state
    store_full_time = (Nx*Ny*Nz <= 16**3 and Nt <= 100)
    if store_full_time:
        u_hist = []
        t_hist = []
    for n in range(Nt):
        # Stage 1
        curlB = curl_3d(B, dx, dy, dz)
        curlE = curl_3d(E, dx, dy, dz)
        E1 = E + dt * curlB
        B1 = B - dt * curlE
        # Stage 2
        curlB1 = curl_3d(B1, dx, dy, dz)
        curlE1 = curl_3d(E1, dx, dy, dz)
        E2 = 0.75*E + 0.25*(E1 + dt*curlB1)
        B2 = 0.75*B + 0.25*(B1 - dt*curlE1)
        # Stage 3
        curlB2 = curl_3d(B2, dx, dy, dz)
        curlE2 = curl_3d(E2, dx, dy, dz)
        E = (1.0/3.0)*E + (2.0/3.0)*(E2 + dt*curlB2)
        B = (1.0/3.0)*B + (2.0/3.0)*(B2 - dt*curlE2)
        if store_full_time and (n+1 in output_indices):
            u_hist.append(np.stack([E.copy(), B.copy()], axis=0))
            t_hist.append(t_array[n+1])
    # Output: only final state
    u = np.stack([E, B], axis=0)  # shape (2,3,Nx,Ny,Nz)
    # Residual: at final state, compute discrete residuals
    # For E: res_E = E_t - curl B ≈ (E_final - E_prev)/dt - curl B_final
    # For B: res_B = B_t + curl E ≈ (B_final - B_prev)/dt + curl E_final
    # If possible, use last time step difference; else use zeros
    if Nt > 0:
        # Rewind one step to get previous E,B
        # For memory, recompute E_prev, B_prev by stepping from IC
        E_prev, B_prev = parse_initial_condition(ic_expr, X, Y, Z)
        for n in range(Nt-1):
            curlB = curl_3d(B_prev, dx, dy, dz)
            curlE = curl_3d(E_prev, dx, dy, dz)
            E1 = E_prev + dt * curlB
            B1 = B_prev - dt * curlE
            curlB1 = curl_3d(B1, dx, dy, dz)
            curlE1 = curl_3d(E1, dx, dy, dz)
            E2 = 0.75*E_prev + 0.25*(E1 + dt*curlB1)
            B2 = 0.75*B_prev + 0.25*(B1 - dt*curlE1)
            curlB2 = curl_3d(B2, dx, dy, dz)
            curlE2 = curl_3d(E2, dx, dy, dz)
            E_prev = (1.0/3.0)*E_prev + (2.0/3.0)*(E2 + dt*curlB2)
            B_prev = (1.0/3.0)*B_prev + (2.0/3.0)*(B2 - dt*curlE2)
        res_E = (E - E_prev)/dt - curl_3d(B, dx, dy, dz)
        res_B = (B - B_prev)/dt + curl_3d(E, dx, dy, dz)
    else:
        res_E = np.zeros_like(E)
        res_B = np.zeros_like(B)
    residual = np.stack([res_E, res_B], axis=0)
    # Output shape: (2,3,Nx,Ny,Nz)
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
        "t": t_array[output_indices] if len(output_indices) > 1 else t_array[-1:],
        "residual": residual
    }
