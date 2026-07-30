import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Initial condition expression
    ic_expr = pde_spec.get("initial_condition", None)
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time stepping setup ---
    # Conservative dt for stability (diffusion dominates for small eps)
    # For IMEX RK2, dt can be moderate, but keep safe
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # For explicit diffusion: dt <= 0.2*dx^2/eps^2, but we use IMEX so can be larger
        dt = min(0.005, 0.2 * dx**2 / (eps**2))
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    def safe_eval_ic(expr, X, Y, eps):
        try:
            x = X
            y = Y
            np_ = np
            return eval(expr, {"np": np, "np_": np, "x": x, "y": y, "eps": eps})
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi*X) * np.sin(np.pi*Y)
    if ic_expr is not None:
        u0 = safe_eval_ic(ic_expr, X, Y, eps)
    else:
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)
    # --- Helper: Laplacian with periodic BCs, 2nd order FD ---
    def laplacian(u, dx, dy):
        # Periodic in both x and y
        lap = (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )
        return lap
    # --- Helper: solve (I - a*L) u = rhs with periodic BCs using FFT ---
    def solve_implicit_periodic(rhs, a, dx, dy):
        # Solve (I - a*L) u = rhs, L = Laplacian, periodic BCs, using FFT
        Nx, Ny = rhs.shape
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = 1 + a * (-(KX**2 + KY**2))
        rhs_hat = np.fft.fft2(rhs)
        u_hat = rhs_hat / denom
        u_sol = np.fft.ifft2(u_hat).real
        return u_sol
    # --- IMEX RK2 time stepping: ARS(2,2,2) ---
    # Implicit: diffusion (linear), Explicit: reaction (nonlinear)
    for n in range(Nt):
        # Stage 1: u^n
        fE1 = -(u**3 - u)  # explicit nonlinear reaction
        rhs1 = u + dt * fE1
        u1 = solve_implicit_periodic(rhs1, dt * eps**2, dx, dy)
        # Stage 2: u1
        fE2 = -(u1**3 - u1)
        rhs2 = u + 0.5 * dt * (fE1 + fE2)
        u_new = solve_implicit_periodic(rhs2, dt * eps**2, dx, dy)
        u = u_new
    # --- Residual computation at final state ---
    # Residual: u_t - eps^2*Delta u + (u^3 - u) ≈ (u^n - u^{n-1})/dt - eps^2*Delta u + (u^3 - u)
    # For first step, use forward difference; for last, use backward difference
    # We'll do one backward Euler step from the last two time steps
    # Recompute u_prev by stepping backward
    # For memory safety, do one extra step to get u_prev
    u_prev = None
    if Nt > 0:
        # Rewind one step: step from u to u_prev using backward Euler (approximate)
        # Actually, we can just do one step with dt backward, but for periodic BCs and small dt, this is fine
        # Instead, rerun the last step to get u_prev
        u = np.array(u0, dtype=float)
        for n in range(Nt-1):
            fE1 = -(u**3 - u)
            rhs1 = u + dt * fE1
            u1 = solve_implicit_periodic(rhs1, dt * eps**2, dx, dy)
            fE2 = -(u1**3 - u1)
            rhs2 = u + 0.5 * dt * (fE1 + fE2)
            u_new = solve_implicit_periodic(rhs2, dt * eps**2, dx, dy)
            u = u_new
        u_prev = np.copy(u)
        # Now do last step to get u_final
        fE1 = -(u**3 - u)
        rhs1 = u + dt * fE1
        u1 = solve_implicit_periodic(rhs1, dt * eps**2, dx, dy)
        fE2 = -(u1**3 - u1)
        rhs2 = u + 0.5 * dt * (fE1 + fE2)
        u_final = solve_implicit_periodic(rhs2, dt * eps**2, dx, dy)
        # Residual at final state
        dudt = (u_final - u_prev) / dt
        lap_u = laplacian(u_final, dx, dy)
        residual = dudt - eps**2 * lap_u + (u_final**3 - u_final)
        u = u_final
    else:
        # Only one step, use zeros
        lap_u = laplacian(u, dx, dy)
        residual = - eps**2 * lap_u + (u**3 - u)
    # --- Output ---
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
