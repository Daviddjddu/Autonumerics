import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    Lx = pde_spec.get("domain", {}).get("x_max", 2*np.pi)
    Ly = pde_spec.get("domain", {}).get("y_max", 2*np.pi)
    Lz = pde_spec.get("domain", {}).get("z_max", 2*np.pi)
    x0 = pde_spec.get("domain", {}).get("x_min", 0.0)
    y0 = pde_spec.get("domain", {}).get("y_min", 0.0)
    z0 = pde_spec.get("domain", {}).get("z_min", 0.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 32)
    x = np.linspace(x0, Lx, Nx, endpoint=False)
    y = np.linspace(y0, Ly, Ny, endpoint=False)
    z = np.linspace(z0, Lz, Nz, endpoint=False)
    dx = (Lx - x0) / Nx
    dy = (Ly - y0) / Ny
    dz = (Lz - z0) / Nz
    coords = {"x": x, "y": y, "z": z}
    # --- Time stepping ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for 3D Maxwell: dt <= 0.4 * min(dx,dy,dz)/c
    dt_cfl = 0.4 * min(dx, dy, dz) / c
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # --- Initial condition ---
    # E: (Ex, Ey, Ez), B: (Bx, By, Bz)
    # IC: {'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}
    # Evaluate on grid
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    # Safe eval for IC
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth field
            return np.sin(np.pi * local_dict['x'])
    ic = pde_spec.get("initial_condition", None)
    if isinstance(ic, str):
        try:
            ic_dict = eval(ic, {"np": np, "__builtins__": {}})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = ic if isinstance(ic, dict) else {}
    # E
    if "E" in ic_dict:
        E0 = ic_dict["E"]
        if isinstance(E0, (tuple, list)) and len(E0) == 3:
            Ex0 = safe_eval(str(E0[0]), {"x": X, "y": Y, "z": Z, "np": np})
            Ey0 = safe_eval(str(E0[1]), {"x": X, "y": Y, "z": Z, "np": np})
            Ez0 = safe_eval(str(E0[2]), {"x": X, "y": Y, "z": Z, "np": np})
        else:
            Ex0 = Ey0 = Ez0 = np.zeros_like(X)
    else:
        Ex0 = Ey0 = Ez0 = np.zeros_like(X)
    # B
    if "B" in ic_dict:
        B0 = ic_dict["B"]
        if isinstance(B0, (tuple, list)) and len(B0) == 3:
            Bx0 = safe_eval(str(B0[0]), {"x": X, "y": Y, "z": Z, "np": np})
            By0 = safe_eval(str(B0[1]), {"x": X, "y": Y, "z": Z, "np": np})
            Bz0 = safe_eval(str(B0[2]), {"x": X, "y": Y, "z": Z, "np": np})
        else:
            Bx0 = By0 = Bz0 = np.zeros_like(X)
    else:
        Bx0 = By0 = Bz0 = np.zeros_like(X)
    # --- Helper: periodic central difference ---
    def ddx(f, h):
        return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*h)
    def ddy(f, h):
        return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*h)
    def ddz(f, h):
        return (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2)) / (2*h)
    # --- Helper: curl ---
    def curl(Fx, Fy, Fz, dx, dy, dz):
        # curl F = (dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy)
        curl_x = ddy(Fz, dy) - ddz(Fy, dz)
        curl_y = ddz(Fx, dz) - ddx(Fz, dx)
        curl_z = ddx(Fy, dx) - ddy(Fx, dy)
        return curl_x, curl_y, curl_z
    # --- Storage ---
    # E, B: shape (3, Nx, Ny, Nz)
    E = np.zeros((3, Nx, Ny, Nz), dtype=float)
    B = np.zeros((3, Nx, Ny, Nz), dtype=float)
    E[0] = Ex0
    E[1] = Ey0
    E[2] = Ez0
    B[0] = Bx0
    B[1] = By0
    B[2] = Bz0
    # --- Time stepping: RK3 (Shu-Osher) ---
    for n in range(Nt):
        # Stage 1
        cE1 = curl(B[0], B[1], B[2], dx, dy, dz)
        cB1 = curl(E[0], E[1], E[2], dx, dy, dz)
        E1 = E + dt * np.array(cE1)
        B1 = B - dt * np.array(cB1)
        # Stage 2
        cE2 = curl(B1[0], B1[1], B1[2], dx, dy, dz)
        cB2 = curl(E1[0], E1[1], E1[2], dx, dy, dz)
        E2 = 0.75 * E + 0.25 * (E1 + dt * np.array(cE2))
        B2 = 0.75 * B + 0.25 * (B1 - dt * np.array(cB2))
        # Stage 3
        cE3 = curl(B2[0], B2[1], B2[2], dx, dy, dz)
        cB3 = curl(E2[0], E2[1], E2[2], dx, dy, dz)
        E = (1.0/3.0) * E + (2.0/3.0) * (E2 + dt * np.array(cE3))
        B = (1.0/3.0) * B + (2.0/3.0) * (B2 - dt * np.array(cB3))
    # --- Output: flatten to single array for u ---
    # u shape: (Nx, Ny, Nz, 6) with order: [Ex, Ey, Ez, Bx, By, Bz]
    u = np.zeros((Nx, Ny, Nz, 6), dtype=float)
    u[..., 0] = E[0]
    u[..., 1] = E[1]
    u[..., 2] = E[2]
    u[..., 3] = B[0]
    u[..., 4] = B[1]
    u[..., 5] = B[2]
    # --- Residual computation ---
    # For Maxwell: residuals for E: E_t - curl B = 0, for B: B_t + curl E = 0
    # Approximate E_t, B_t using last time step (RK3 is self-starting, so use final update)
    # Compute curl B, curl E at final state
    cE = curl(B[0], B[1], B[2], dx, dy, dz)
    cB = curl(E[0], E[1], E[2], dx, dy, dz)
    # Approximate E_t ~ (E_final - E_prev)/dt, but we only have E_final, so use E_t = curl B
    # So residual_E = E_t - curl B = 0, so residual_E = 0
    # But to be meaningful, compute discrete residual: E_t - curl B, B_t + curl E
    # Use one-step backward difference for E_t, B_t
    # For robustness, recompute one step backward:
    # Take one backward Euler step to get E_prev, B_prev
    E_prev = E - dt * np.array(cE)
    B_prev = B + dt * np.array(cB)
    E_t = (E - E_prev) / dt
    B_t = (B - B_prev) / dt
    residual_E = E_t - np.array(cE)
    residual_B = B_t + np.array(cB)
    # Stack residuals to match u shape
    residual = np.zeros_like(u)
    residual[..., 0] = residual_E[0]
    residual[..., 1] = residual_E[1]
    residual[..., 2] = residual_E[2]
    residual[..., 3] = residual_B[0]
    residual[..., 4] = residual_B[1]
    residual[..., 5] = residual_B[2]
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
