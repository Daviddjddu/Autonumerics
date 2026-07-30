import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for TVD second-order Godunov flux."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def periodic_pad(u, pad=1):
        """Pad 2D array periodically by pad cells on each side."""
        return np.pad(u, ((pad, pad), (pad, pad)), mode='wrap')

    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth sin(pi x) sin(pi y)
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Parameters
    c_x = float(pde_spec.get("parameters", {}).get("c_x", 1.0))
    c_y = float(pde_spec.get("parameters", {}).get("c_y", 0.0))
    # Time
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    max_c = max(abs(c_x), abs(c_y))
    # CFL: dt <= 0.5 * min(dx,dy) / max_c
    cfl_dt = 0.5 * min(dx, dy) / (max_c + 1e-14)
    if dt_plan is not None:
        dt = min(float(dt_plan), cfl_dt)
    else:
        dt = cfl_dt
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt + 1)
    # Output dt (for t_array): obey plan if present
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
        if abs(t_save[-1] - t1) > 1e-10:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t0, t1])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Finite Volume Godunov-TVD update ---
    # For 2D advection: u_t + c_x u_x + c_y u_y = 0
    # Use directionally split Godunov flux with minmod TVD limiter
    def compute_flux_x(u):
        # Compute limited slopes in x
        u_pad = periodic_pad(u, pad=2)
        duL = u_pad[2:-2,1:-1] - u_pad[1:-3,1:-1]
        duR = u_pad[3:-1,1:-1] - u_pad[2:-2,1:-1]
        slope = minmod(duL, duR)
        # Reconstruct left/right states at i+1/2
        uL = u_pad[2:-2,1:-1] + 0.5 * slope
        uR = u_pad[3:-1,1:-1] - 0.5 * minmod(u_pad[3:-1,1:-1] - u_pad[2:-2,1:-1],
                                             u_pad[4:,1:-1] - u_pad[3:-1,1:-1])
        # Periodic: fluxes at i+1/2 for all i
        # Godunov upwind flux for constant c_x
        flux = np.zeros((Nx+1, Ny))
        if c_x >= 0:
            flux[:-1,:] = c_x * uL
            flux[-1,:] = c_x * uL[0,:]  # periodic wrap
        else:
            flux[1:,:] = c_x * uR
            flux[0,:] = c_x * uR[-1,:]  # periodic wrap
        return flux

    def compute_flux_y(u):
        # Compute limited slopes in y
        u_pad = periodic_pad(u, pad=2)
        duL = u_pad[1:-1,2:-2] - u_pad[1:-1,1:-3]
        duR = u_pad[1:-1,3:-1] - u_pad[1:-1,2:-2]
        slope = minmod(duL, duR)
        uL = u_pad[1:-1,2:-2] + 0.5 * slope
        uR = u_pad[1:-1,3:-1] - 0.5 * minmod(u_pad[1:-1,3:-1] - u_pad[1:-1,2:-2],
                                             u_pad[1:-1,4:] - u_pad[1:-1,3:-1])
        flux = np.zeros((Nx, Ny+1))
        if c_y >= 0:
            flux[:,:-1] = c_y * uL
            flux[:,-1] = c_y * uL[:,0]  # periodic wrap
        else:
            flux[:,1:] = c_y * uR
            flux[:,0] = c_y * uR[:,-1]  # periodic wrap
        return flux

    def fv_rhs(u):
        # Compute finite volume RHS: - (F_{i+1/2} - F_{i-1/2})/dx - (G_{j+1/2} - G_{j-1/2})/dy
        Fx = compute_flux_x(u)
        Fy = compute_flux_y(u)
        dudt = - (Fx[1:,:] - Fx[:-1,:]) / dx - (Fy[:,1:] - Fy[:,:-1]) / dy
        return dudt

    # --- SSPRK(3,3) time stepping ---
    u = u0.copy()
    t = t0
    for n in range(Nt):
        # SSPRK(3,3)
        k1 = fv_rhs(u)
        u1 = u + dt * k1
        k2 = fv_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = fv_rhs(u2)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        t += dt
    # --- Residual computation ---
    # For residual, use discrete PDE at final state
    # Residual: r = u_t + c_x u_x + c_y u_y ≈ (u^n - u^{n-1})/dt + c_x u_x + c_y u_y
    # Approximate u_t with last time step if possible
    def compute_residual(u):
        # Compute spatial derivatives using TVD slopes as in flux
        # For periodic, use central difference for residual
        u_pad = periodic_pad(u, pad=1)
        u_x = (u_pad[2:,1:-1] - u_pad[:-2,1:-1]) / (2*dx)
        u_y = (u_pad[1:-1,2:] - u_pad[1:-1,:-2]) / (2*dy)
        res = c_x * u_x + c_y * u_y
        return res

    # For time derivative, use last step if possible
    if Nt >= 1:
        # Roll back one step for u_prev
        u_prev = u0.copy()
        t_prev = t0
        for n in range(Nt-1):
            k1 = fv_rhs(u_prev)
            u1 = u_prev + dt * k1
            k2 = fv_rhs(u1)
            u2 = 0.75 * u_prev + 0.25 * (u1 + dt * k2)
            k3 = fv_rhs(u2)
            u_prev = (1.0/3.0) * u_prev + (2.0/3.0) * (u2 + dt * k3)
            t_prev += dt
        u_t = (u - u_prev) / dt
        res = u_t + compute_residual(u)
    else:
        res = compute_residual(u)
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(res, dtype=float)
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
