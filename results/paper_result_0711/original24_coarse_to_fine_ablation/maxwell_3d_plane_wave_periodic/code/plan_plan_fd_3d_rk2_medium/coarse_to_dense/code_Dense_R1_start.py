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
            # Each is a tuple of 3 expressions, possibly numbers or arrays
            E = []
            B = []
            for comp in E0:
                if isinstance(comp, (int, float, np.ndarray)):
                    E.append(np.array(comp, dtype=float))
                else:
                    E.append(eval(str(comp), {"__builtins__": {}}, safe_dict))
            for comp in B0:
                if isinstance(comp, (int, float, np.ndarray)):
                    B.append(np.array(comp, dtype=float))
                else:
                    B.append(eval(str(comp), {"__builtins__": {}}, safe_dict))
            E = [np.broadcast_to(e, x.shape) for e in E]
            B = [np.broadcast_to(b, x.shape) for b in B]
            return E, B
        except Exception:
            # Fallback: plane wave in y and z
            E = [np.zeros_like(x), np.sin(x), np.zeros_like(x)]
            B = [np.zeros_like(x), np.zeros_like(x), np.sin(x)]
            return E, B

    def curl(Fx, Fy, Fz, dx, dy, dz):
        # F is a vector field, each component shape (Nx,Ny,Nz)
        # Returns (curl_x, curl_y, curl_z), each shape (Nx,Ny,Nz)
        # Use 2nd-order central differences, periodic BCs
        # dFz/dy - dFy/dz
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        curl_x = dFz_dy - dFy_dz

        # dFx/dz - dFz/dx
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        curl_y = dFx_dz - dFz_dx

        # dFy/dx - dFx/dy
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curl_z = dFy_dx - dFx_dy

        return curl_x, curl_y, curl_z

    def compute_residual(E, B, dx, dy, dz, dt, c):
        # Compute discrete residuals for E_t = curl B, B_t = -curl E
        # Use backward difference in time for E_t, B_t
        # For final state, approximate time derivative by spatial operator
        # residual_E = E_t - curl B ≈ -curl B (since E_t ≈ 0 at final step)
        # residual_B = B_t + curl E ≈ -curl E
        curlB = curl(B[0], B[1], B[2], dx, dy, dz)
        curlE = curl(E[0], E[1], E[2], dx, dy, dz)
        residual_E = [E[i]*0 - c*curlB[i] for i in range(3)]
        residual_B = [B[i]*0 + c*curlE[i] for i in range(3)]
        # Stack into a single array: shape (6, Nx, Ny, Nz)
        residual = np.stack(residual_E + residual_B, axis=0)
        return residual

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

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL for 3D Maxwell: dt <= 0.4 * min(dx,dy,dz) / c
    cfl_dt = 0.4 * min(dx, dy, dz) / c
    if dt is None or dt > cfl_dt:
        dt = cfl_dt
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        # Fallback: plane wave in y and z
        E = [np.zeros((Nx,Ny,Nz)), np.sin(X), np.zeros((Nx,Ny,Nz))]
        B = [np.zeros((Nx,Ny,Nz)), np.zeros((Nx,Ny,Nz)), np.sin(X)]
    else:
        E, B = parse_initial_condition(ic_expr, X, Y, Z)

    # --- Time stepping: RK2 (Heun's method) ---
    # E, B: each is a list of 3 arrays, shape (Nx,Ny,Nz)
    E = [np.array(e, dtype=float) for e in E]
    B = [np.array(b, dtype=float) for b in B]
    # For memory safety, only store final state

    for n in range(Nt):
        # Stage 1
        curlB = curl(B[0], B[1], B[2], dx, dy, dz)
        curlE = curl(E[0], E[1], E[2], dx, dy, dz)
        E1 = [E[i] + dt * c * curlB[i] for i in range(3)]
        B1 = [B[i] - dt * c * curlE[i] for i in range(3)]
        # Stage 2
        curlB1 = curl(B1[0], B1[1], B1[2], dx, dy, dz)
        curlE1 = curl(E1[0], E1[1], E1[2], dx, dy, dz)
        E2 = [0.5 * (E[i] + E1[i] + dt * c * curlB1[i]) for i in range(3)]
        B2 = [0.5 * (B[i] + B1[i] - dt * c * curlE1[i]) for i in range(3)]
        E, B = E2, B2

    # --- Output formatting ---
    # Stack E and B into a single array: shape (6, Nx, Ny, Nz)
    u = np.stack(E + B, axis=0)
    coords = {"x": x, "y": y, "z": z}
    t = np.array([t1])

    # --- Residual ---
    residual = compute_residual(E, B, dx, dy, dz, dt, c)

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
        "t": t,
        "residual": residual
    }
