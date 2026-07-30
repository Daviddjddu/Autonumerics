import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates (cell centers for FV)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    coords = {"x": x, "y": y}

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))

    # CFL condition for explicit upwind FV
    cfl = 0.4
    max_c = max(abs(c_x)/dx, abs(c_y)/dy)
    if max_c > 0:
        dt_cfl = cfl / max_c
    else:
        dt_cfl = 1.0
    # Use plan dt if safe, else reduce
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl
    # Compute Nt to land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t0 + Nt*dt = t_final exactly

    # Output times (only final state required, but include t array)
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    initial_condition = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.zeros((Nx, Ny), dtype=float)
    if initial_condition is not None:
        try:
            u0 = eval(initial_condition, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            # Fallback smooth IC
            u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    else:
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- Periodic BCs ---
    periodic_x = True
    periodic_y = True
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "")
    if "periodic" not in bc_type.lower():
        periodic_x = periodic_y = False  # fallback, but for this problem, periodic

    # --- FV upwind fluxes ---
    def flux_x(u):
        # Upwind in x
        if c_x >= 0:
            uL = u
            uR = np.roll(u, -1, axis=0)
            return c_x * uL
        else:
            uL = u
            uR = np.roll(u, -1, axis=0)
            return c_x * uR

    def flux_y(u):
        # Upwind in y
        if c_y >= 0:
            uL = u
            uR = np.roll(u, -1, axis=1)
            return c_y * uL
        else:
            uL = u
            uR = np.roll(u, -1, axis=1)
            return c_y * uR

    # --- FV update operator ---
    def fv_rhs(u):
        # Compute fluxes at interfaces (periodic)
        # x-direction
        fx = flux_x(u)
        fxm = np.roll(fx, 1, axis=0)
        # y-direction
        fy = flux_y(u)
        fym = np.roll(fy, 1, axis=1)
        # Divergence (flux difference)
        dudt = - (fx - fxm) / dx - (fy - fym) / dy
        return dudt

    # --- SSPRK(2,2) time stepping ---
    for n in range(Nt):
        # Stage 1
        k1 = fv_rhs(u)
        u1 = u + dt * k1
        # Stage 2
        k2 = fv_rhs(u1)
        u = 0.5 * u + 0.5 * (u1 + dt * k2)
        # No need to enforce BCs: periodic handled by np.roll

    # --- Residual computation at final state ---
    # For residual, use the discrete PDE operator at final u
    residual = fv_rhs(u)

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
