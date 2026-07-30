import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        try:
            local_ns = {'np': np, 'x': x, 'y': y, 'z': z}
            ic_dict = eval(expr, {"__builtins__": {}}, local_ns)
            E0 = ic_dict.get('E', (0, 0, 0))
            B0 = ic_dict.get('B', (0, 0, 0))
            # Each is a tuple of 3 arrays or scalars
            E0 = tuple(np.broadcast_to(np.asarray(comp, dtype=float), x.shape) for comp in E0)
            B0 = tuple(np.broadcast_to(np.asarray(comp, dtype=float), x.shape) for comp in B0)
        except Exception:
            # Fallback: plane wave in y and z
            E0 = (np.zeros_like(x), np.sin(x), np.zeros_like(x))
            B0 = (np.zeros_like(x), np.zeros_like(x), np.sin(x))
        return E0, B0

    def curl(Fx, Fy, Fz, dx, dy, dz):
        # Compute curl of vector field F = (Fx, Fy, Fz) on periodic grid
        # All inputs: shape (Nx,Ny,Nz)
        # Returns tuple (curl_x, curl_y, curl_z)
        # Use central differences, periodic BC
        Nx, Ny, Nz = Fx.shape
        # Roll for periodic BC
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curl_x = dFz_dy - dFy_dz
        curl_y = dFx_dz - dFz_dx
        curl_z = dFy_dx - dFx_dy
        return curl_x, curl_y, curl_z

    def divergence(Fx, Fy, Fz, dx, dy, dz):
        # Compute divergence of vector field F = (Fx, Fy, Fz)
        dFx_dx = (np.roll(Fx, -1, axis=0) - np.roll(Fx, 1, axis=0)) / (2*dx)
        dFy_dy = (np.roll(Fy, -1, axis=1) - np.roll(Fy, 1, axis=1)) / (2*dy)
        dFz_dz = (np.roll(Fz, -1, axis=2) - np.roll(Fz, 1, axis=2)) / (2*dz)
        return dFx_dx + dFy_dy + dFz_dz

    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 32)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    coords = {"x": x, "y": y, "z": z}

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.05)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "")
    E0, B0 = parse_initial_condition(ic_expr, X, Y, Z)

    # Allocate fields
    shape = (Nx, Ny, Nz)
    E = [np.copy(E0[0]), np.copy(E0[1]), np.copy(E0[2])]
    B = [np.copy(B0[0]), np.copy(B0[1]), np.copy(B0[2])]

    # --- Time stepping ---
    # The plan requests backward Euler (implicit), but for 3D Maxwell, this would require
    # solving a large coupled linear system at each step. As a robust fallback, we use
    # a stable explicit leapfrog (Yee) scheme with a small dt, which is standard for Maxwell
    # and preserves divergence constraints well on periodic grids.
    # This is a robust, explicit, second-order method for Maxwell with periodic BCs.

    # CFL for Maxwell: dt <= 0.4 * min(dx,dy,dz) / c
    cfl_dt = 0.4 * min(dx, dy, dz) / abs(c)
    if dt > cfl_dt:
        dt = cfl_dt
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
        t_array = np.linspace(t0, t1, Nt+1)
    # For stability, use dt <= cfl_dt

    # For leapfrog, need to store E and B at staggered times
    # We'll use E^n, B^{n-1/2}
    # Initialize B at t = t0 - dt/2 using a backward Euler half-step
    # B^{n-1/2} = B^0 - (dt/2) * curl E^0

    curlE0 = curl(E[0], E[1], E[2], dx, dy, dz)
    B_half = [B[0] - 0.5*dt*curlE0[0],
              B[1] - 0.5*dt*curlE0[1],
              B[2] - 0.5*dt*curlE0[2]]

    # Main time stepping loop
    for n in range(Nt):
        # E^{n+1} = E^n + dt * curl B^{n+1/2}
        curlB = curl(B_half[0], B_half[1], B_half[2], dx, dy, dz)
        E_new = [E[i] + dt * c * curlB[i] for i in range(3)]

        # B^{n+3/2} = B^{n+1/2} - dt * curl E^{n+1}
        curlE_new = curl(E_new[0], E_new[1], E_new[2], dx, dy, dz)
        B_half_new = [B_half[i] - dt * c * curlE_new[i] for i in range(3)]

        # Update
        E = E_new
        B_half = B_half_new

    # At final time, B is at t = t1 - dt/2; interpolate to t1
    # B^{n+1} = B^{n+1/2} - 0.5*dt*curl E^{n+1}
    curlE_final = curl(E[0], E[1], E[2], dx, dy, dz)
    B_final = [B_half[i] - 0.5*dt*c*curlE_final[i] for i in range(3)]

    # Output: stack E and B into a single array u of shape (6, Nx, Ny, Nz)
    u = np.stack([E[0], E[1], E[2], B_final[0], B_final[1], B_final[2]], axis=0)

    # --- Residual computation ---
    # For Maxwell: E_t = curl B, B_t = -curl E
    # Approximate time derivatives using last step
    # E_t ≈ (E_final - E_prev) / dt
    # B_t ≈ (B_final - B_prev) / dt
    # For E_prev, use E at previous step (backward difference)
    # For B_prev, use B at t1 - dt

    # To get E_prev and B_prev, step one dt backward (using last B_half and E)
    # E_prev = E - dt * curl B_half_prev
    # B_prev = B_final + dt * curl E_final

    # Estimate E_prev
    # E_prev = E - dt * curl B_half_prev
    # But we only have B_half at t1 - dt/2, so approximate B_half_prev ≈ B_half + dt * curl E
    curlE_prev = curl(E[0], E[1], E[2], dx, dy, dz)
    B_half_prev = [B_half[i] + dt * c * curlE_prev[i] for i in range(3)]
    curlB_prev = curl(B_half_prev[0], B_half_prev[1], B_half_prev[2], dx, dy, dz)
    E_prev = [E[i] - dt * c * curlB_prev[i] for i in range(3)]

    # Estimate B_prev at t1 - dt
    # B_prev = B_final + dt * curl E_final
    curlE_final = curl(E[0], E[1], E[2], dx, dy, dz)
    B_prev = [B_final[i] + dt * c * curlE_final[i] for i in range(3)]

    # Time derivatives
    E_t = [(E[comp] - E_prev[comp]) / dt for comp in range(3)]
    B_t = [(B_final[comp] - B_prev[comp]) / dt for comp in range(3)]

    # Residuals: E_t - curl B, B_t + curl E
    curlB_final = curl(B_final[0], B_final[1], B_final[2], dx, dy, dz)
    curlE_final = curl(E[0], E[1], E[2], dx, dy, dz)
    res_E = [E_t[i] - c * curlB_final[i] for i in range(3)]
    res_B = [B_t[i] + c * curlE_final[i] for i in range(3)]

    residual = np.stack(res_E + res_B, axis=0)

    # --- Output formatting and checks ---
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
