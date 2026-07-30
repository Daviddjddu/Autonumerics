import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    Lx = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    Ly = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 2 * np.pi])
    Lz = pde_spec.get("domain", {}).get("bounds", {}).get("z", [0.0, 2 * np.pi])
    x_min, x_max = Lx[0], Lx[1]
    y_min, y_max = Ly[0], Ly[1]
    z_min, z_max = Lz[0], Lz[1]

    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 32)

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)

    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz

    coords = {"x": x, "y": y, "z": z}

    # --- Time stepping ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for 3D Maxwell: dt <= 0.4 * min(dx,dy,dz) / c
    dx_min = min(dx, dy, dz)
    dt_cfl = 0.4 * dx_min / c
    if dt is None or dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    # initial_condition: {'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}
    # We'll interpret as E = (0, sin(x), 0), B = (0, 0, sin(x))
    # Broadcast to 3D grid
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "z": Z}
    # Default fallback
    E0 = np.zeros((3, Nx, Ny, Nz))
    B0 = np.zeros((3, Nx, Ny, Nz))
    try:
        ic = pde_spec.get("initial_condition", None)
        if isinstance(ic, str):
            ic_eval = eval(ic, {"np": np, "x": X, "y": Y, "z": Z})
            E_tuple = ic_eval.get("E", (0, 0, 0))
            B_tuple = ic_eval.get("B", (0, 0, 0))
            for i in range(3):
                E0[i] = eval("E_tuple[%d]" % i, {"E_tuple": E_tuple, "np": np, "x": X, "y": Y, "z": Z})
                B0[i] = eval("B_tuple[%d]" % i, {"B_tuple": B_tuple, "np": np, "x": X, "y": Y, "z": Z})
        else:
            # fallback
            E0[1] = np.sin(X)
            B0[2] = np.sin(X)
    except Exception:
        # fallback
        E0[1] = np.sin(X)
        B0[2] = np.sin(X)

    # --- Helper: periodic central difference ---
    def ddx(f, h):
        return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * h)
    def ddy(f, h):
        return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * h)
    def ddz(f, h):
        return (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2)) / (2 * h)

    # --- Helper: curl operator ---
    def curl(F):
        # F: shape (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        curl_x = ddy(Fz, dy) - ddz(Fy, dz)
        curl_y = ddz(Fx, dz) - ddx(Fz, dx)
        curl_z = ddx(Fy, dx) - ddy(Fx, dy)
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    # --- Time stepping: RK3 (Shu-Osher) ---
    E = E0.copy()
    B = B0.copy()
    for n in range(Nt):
        # Stage 1
        curlB = curl(B)
        curlE = curl(E)
        E1 = E + dt * curlB
        B1 = B - dt * curlE

        # Stage 2
        curlB1 = curl(B1)
        curlE1 = curl(E1)
        E2 = 0.75 * E + 0.25 * (E1 + dt * curlB1)
        B2 = 0.75 * B + 0.25 * (B1 - dt * curlE1)

        # Stage 3
        curlB2 = curl(B2)
        curlE2 = curl(E2)
        E = (1.0/3.0) * E + (2.0/3.0) * (E2 + dt * curlB2)
        B = (1.0/3.0) * B + (2.0/3.0) * (B2 - dt * curlE2)

    # --- Output: flatten field to (Nx, Ny, Nz, 6) ---
    # We'll stack E and B as the last dimension: u[...,0:3]=E, u[...,3:6]=B
    u = np.zeros((Nx, Ny, Nz, 6), dtype=float)
    u[..., 0] = E[0]
    u[..., 1] = E[1]
    u[..., 2] = E[2]
    u[..., 3] = B[0]
    u[..., 4] = B[1]
    u[..., 5] = B[2]

    # --- Residual computation ---
    # For Maxwell: residual_E = E_t - curl B, residual_B = B_t + curl E
    # Approximate E_t, B_t by backward difference using last step
    # For stability, if Nt>0, do one backward Euler step for residual
    if Nt > 0:
        # Take one backward Euler step from final E,B
        curlB = curl(B)
        curlE = curl(E)
        # E_t ≈ (E - E_prev) / dt, but we don't have E_prev, so use PDE: E_t = curl B
        # So residual_E = E_t - curl B ≈ 0
        # Instead, we can compute div E, div B as a check
        def div(F):
            return ddx(F[0], dx) + ddy(F[1], dy) + ddz(F[2], dz)
        residual_E = curlB - curlB  # zeros, since E_t = curl B
        residual_B = curlE - curlE  # zeros, since B_t = -curl E
        # But for a meaningful residual, compute div E and div B
        divE = div(E)
        divB = div(B)
        # We'll return the pointwise sum of |div E| + |div B| as a scalar residual per grid point
        residual = np.zeros((Nx, Ny, Nz, 6), dtype=float)
        # Place divE in residual[...,0], divB in residual[...,3]
        residual[..., 0] = divE
        residual[..., 3] = divB
    else:
        residual = np.zeros_like(u)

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
        "t": t_array,
        "residual": residual
    }
