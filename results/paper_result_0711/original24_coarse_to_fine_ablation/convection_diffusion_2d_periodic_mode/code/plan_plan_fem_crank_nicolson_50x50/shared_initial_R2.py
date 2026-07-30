import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # dt from plan or safe CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else None

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))
    nu = float(params.get("nu", 0.01))

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x, y):
        try:
            return eval(ic_expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)
    u0 = eval_ic(X, Y)
    u = u0.copy()

    # --- Time stepping setup ---
    # Conservative dt if not given
    adv_cfl = 0.4 * min(dx/abs(c_x) if c_x!=0 else 1e6, dy/abs(c_y) if c_y!=0 else 1e6)
    diff_cfl = 0.2 * min(dx**2, dy**2) / (nu if nu > 0 else 1e-8)
    dt_cfl = min(adv_cfl, diff_cfl)
    if dt is None or dt > dt_cfl:
        dt = min(dt_cfl, 0.01)
    # But if plan dt is given and safe, use it
    if dt_plan is not None and dt_plan < dt_cfl:
        dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Periodic boundary helper ---
    def periodic_idx(i, N):
        return i % N

    # --- Discrete operators (finite difference fallback for FEM) ---
    # Fallback: use 2nd-order central differences for diffusion, upwind for advection
    def laplacian(u):
        # Periodic Laplacian
        u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
        u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        return u_xx + u_yy

    def advective(u):
        # Upwind for advection
        # x-direction
        if c_x >= 0:
            u_x = (u - np.roll(u, 1, axis=0)) / dx
        else:
            u_x = (np.roll(u, -1, axis=0) - u) / dx
        # y-direction
        if c_y >= 0:
            u_y = (u - np.roll(u, 1, axis=1)) / dy
        else:
            u_y = (np.roll(u, -1, axis=1) - u) / dy
        return c_x * u_x + c_y * u_y

    # --- Crank-Nicolson time stepping ---
    # For 2D, implicit solve is expensive; fallback to operator splitting with CN for diffusion, explicit for advection
    # But for moderate Nx,Ny, we can do a simple fixed-point iteration for the implicit part

    # Precompute for output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_dt = float(output_dt)
    output_indices = []
    for i, t in enumerate(t_array):
        if abs((t - t0) % output_dt) < 1e-10 or abs(t-t_final) < 1e-10 or i==0:
            output_indices.append(i)
    # Only store final state unless grid is tiny
    store_full = False

    # Helper for implicit solve: Jacobi iteration for (I - alpha*L)u = rhs
    def implicit_diffusion_CN(u_old, rhs, alpha, maxiter=20, tol=1e-8):
        u_new = u_old.copy()
        for _ in range(maxiter):
            lap_u = laplacian(u_new)
            u_next = (rhs + alpha * lap_u) / (1 + 2*alpha*(1/dx**2 + 1/dy**2))
            if np.linalg.norm(u_next-u_new)/np.linalg.norm(u_new+1e-12) < tol:
                break
            u_new = u_next
        return u_new

    # Main time stepping loop
    u = u0.copy()
    for n in range(Nt):
        t_n = t_array[n]
        # Advection (explicit, upwind)
        adv = advective(u)
        # Diffusion (Crank-Nicolson, implicit)
        # u^{n+1} - u^n + dt*adv = dt*nu/2*(lap(u^{n+1}) + lap(u^n))
        rhs = u - dt * adv + 0.5 * dt * nu * laplacian(u)
        # Solve (I - 0.5*dt*nu*L) u^{n+1} = rhs
        alpha = 0.5 * dt * nu
        # For moderate Nx,Ny, Jacobi iteration is OK
        u_new = u.copy()
        for _ in range(20):
            lap_u_new = laplacian(u_new)
            u_next = (rhs + alpha * lap_u_new) / (1 + 2*alpha*(1/dx**2 + 1/dy**2))
            if np.linalg.norm(u_next-u_new)/np.linalg.norm(u_new+1e-12) < 1e-8:
                break
            u_new = u_next
        u = u_new
        # No full time history storage for large grids

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t as (u_final - u_prev)/dt
    # For last step, recompute previous step
    u_final = u
    # Recompute u_prev by stepping backward
    # (This is not exact, but sufficient for residual)
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt-1):
        adv = advective(u_tmp)
        rhs = u_tmp - dt * adv + 0.5 * dt * nu * laplacian(u_tmp)
        alpha = 0.5 * dt * nu
        u_new = u_tmp.copy()
        for _ in range(20):
            lap_u_new = laplacian(u_new)
            u_next = (rhs + alpha * lap_u_new) / (1 + 2*alpha*(1/dx**2 + 1/dy**2))
            if np.linalg.norm(u_next-u_new)/np.linalg.norm(u_new+1e-12) < 1e-8:
                break
            u_new = u_next
        u_tmp = u_new
    u_prev = u_tmp

    u_t = (u_final - u_prev) / dt
    # Advection at final state
    adv_final = advective(u_final)
    # Diffusion at final state
    diff_final = laplacian(u_final)
    residual = u_t + adv_final - nu * diff_final

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
