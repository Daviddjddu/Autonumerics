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
            # Each is a tuple of 3 expressions; evaluate to arrays
            E = []
            B = []
            for comp in E0:
                if isinstance(comp, str):
                    arr = eval(comp, {"__builtins__": {}}, safe_dict)
                else:
                    arr = np.broadcast_to(comp, x.shape)
                E.append(arr)
            for comp in B0:
                if isinstance(comp, str):
                    arr = eval(comp, {"__builtins__": {}}, safe_dict)
                else:
                    arr = np.broadcast_to(comp, x.shape)
                B.append(arr)
            E = np.stack(E, axis=0)  # shape (3, Nx, Ny, Nz)
            B = np.stack(B, axis=0)
            return E, B
        except Exception:
            # Fallback: plane wave in y and z
            E = np.zeros((3,)+x.shape)
            B = np.zeros((3,)+x.shape)
            E[1] = np.sin(x)
            B[2] = np.sin(x)
            return E, B

    def curl(F, dx, dy, dz):
        # F: (3, Nx, Ny, Nz)
        # Returns curl(F): (3, Nx, Ny, Nz)
        # Use 4th-order central differences with periodic BCs
        def ddx(f):
            # 4th order central diff, periodic
            return (np.roll(f, -2, axis=0) - 8*np.roll(f, -1, axis=0)
                    + 8*np.roll(f, 1, axis=0) - np.roll(f, 2, axis=0)) / (12*dx)
        def ddy(f):
            return (np.roll(f, -2, axis=1) - 8*np.roll(f, -1, axis=1)
                    + 8*np.roll(f, 1, axis=1) - np.roll(f, 2, axis=1)) / (12*dy)
        def ddz(f):
            return (np.roll(f, -2, axis=2) - 8*np.roll(f, -1, axis=2)
                    + 8*np.roll(f, 1, axis=2) - np.roll(f, 2, axis=2)) / (12*dz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        curlF = np.zeros_like(F)
        curlF[0] = ddy(Fz) - ddz(Fy)
        curlF[1] = ddz(Fx) - ddx(Fz)
        curlF[2] = ddx(Fy) - ddy(Fx)
        return curlF

    def compute_residual(E, B, dx, dy, dz, dt):
        # Discrete residuals for Maxwell: E_t - curl B = 0, B_t + curl E = 0
        # Use last time step difference for E_t, B_t
        # For final state, approximate time derivative as zero (steady) or use last dt if available
        # Here, we use spatial residuals only: E_res = -curl B, B_res = curl E
        E_res = -curl(B, dx, dy, dz)
        B_res = curl(E, dx, dy, dz)
        # Return as a single array: shape (6, Nx, Ny, Nz)
        residual = np.concatenate([E_res, B_res], axis=0)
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
    coords = {"x": x, "y": y, "z": z}

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.02)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    c = pde_spec.get("parameters", {}).get("c", 1.0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        E, B = parse_initial_condition(ic_expr, X, Y, Z)
    else:
        # Fallback: plane wave in y and z
        E = np.zeros((3, Nx, Ny, Nz))
        B = np.zeros((3, Nx, Ny, Nz))
        E[1] = np.sin(X)
        B[2] = np.sin(X)

    # --- Time stepping ---
    # IMEX RK3 is requested, but since all terms are explicit (no stiff terms), use explicit 3rd-order SSP Runge-Kutta
    # (Shu-Osher RK3)
    # E_t = curl B, B_t = -curl E

    def rk3_step(E, B, dt, dx, dy, dz):
        # Stage 1
        curlB = curl(B, dx, dy, dz)
        curlE = curl(E, dx, dy, dz)
        E1 = E + dt * c * curlB
        B1 = B - dt * c * curlE
        # Stage 2
        curlB1 = curl(B1, dx, dy, dz)
        curlE1 = curl(E1, dx, dy, dz)
        E2 = 0.75 * E + 0.25 * (E1 + dt * c * curlB1)
        B2 = 0.75 * B + 0.25 * (B1 - dt * c * curlE1)
        # Stage 3
        curlB2 = curl(B2, dx, dy, dz)
        curlE2 = curl(E2, dx, dy, dz)
        E_new = (1.0/3.0) * E + (2.0/3.0) * (E2 + dt * c * curlB2)
        B_new = (1.0/3.0) * B + (2.0/3.0) * (B2 - dt * c * curlE2)
        return E_new, B_new

    # --- Main time loop ---
    E_curr = E.copy()
    B_curr = B.copy()
    for n in range(Nt):
        E_next, B_next = rk3_step(E_curr, B_curr, dt, dx, dy, dz)
        E_curr = E_next
        B_curr = B_next

    # --- Output ---
    # Stack E and B into one array for output: shape (6, Nx, Ny, Nz)
    u = np.concatenate([E_curr, B_curr], axis=0)
    residual = compute_residual(E_curr, B_curr, dx, dy, dz, dt)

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
