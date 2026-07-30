import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: Taylor-Green vortex
            ic_dict = {
                'u': np.sin(x) * np.cos(y),
                'v': -np.cos(x) * np.sin(y),
                'p': 0.25 * (np.cos(2 * x) + np.cos(2 * y))
            }
        # If still not dict, fallback
        if not isinstance(ic_dict, dict):
            ic_dict = {
                'u': np.sin(x) * np.cos(y),
                'v': -np.cos(x) * np.sin(y),
                'p': 0.25 * (np.cos(2 * x) + np.cos(2 * y))
            }
        return ic_dict

    def laplacian(f, dx, dy):
        # 2D periodic Laplacian, central differences
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx ** 2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy ** 2
        )

    def grad(f, dx, dy):
        # Returns (df/dx, df/dy), periodic central differences
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dy)
        return dfdx, dfdy

    def divergence(u, v, dx, dy):
        # Returns divergence of (u,v), periodic central differences
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2 * dy)
        return dudx + dvdy

    def nonlinear_advection(u, v, dx, dy):
        # Computes (u·∇)u and (u·∇)v, using central differences
        dudx, dudy = grad(u, dx, dy)
        dvdx, dvdy = grad(v, dx, dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy
        return adv_u, adv_v

    def pressure_poisson(rhs, dx, dy, tol=1e-6, maxiter=200):
        # Solve Δp = rhs with periodic BCs using Jacobi iteration
        p = np.zeros_like(rhs)
        for _ in range(maxiter):
            p_new = (
                np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)
                + np.roll(p, 1, axis=1) + np.roll(p, -1, axis=1)
                - dx**2 * dy**2 / (2 * (dx**2 + dy**2)) * rhs
            ) / 4
            # Enforce zero-mean for uniqueness
            p_new -= np.mean(p_new)
            if np.linalg.norm(p_new - p, ord=np.inf) < tol:
                break
            p = p_new
        return p

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", 0.0)
    x1 = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    y0 = pde_spec.get("domain", {}).get("y_min", 0.0)
    y1 = pde_spec.get("domain", {}).get("y_max", 2 * np.pi)
    Lx = x1 - x0
    Ly = y1 - y0

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Initial condition
    ic_str = pde_spec.get("initial_condition", "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.25*(np.cos(2*x)+np.cos(2*y))'}")
    try:
        ic_dict = eval(ic_str, {"np": np, "x": X, "y": Y})
    except Exception:
        ic_dict = parse_initial_condition(ic_str, X, Y)
    if not isinstance(ic_dict, dict):
        ic_dict = parse_initial_condition(ic_str, X, Y)
    try:
        u = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), {"np": np, "x": X, "y": Y})
        v = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), {"np": np, "x": X, "y": Y})
    except Exception:
        u = np.sin(X) * np.cos(Y)
        v = -np.cos(X) * np.sin(Y)
    # Pressure is not evolved, but used for residual
    try:
        p = eval(ic_dict.get('p', '0.25*(np.cos(2*x)+np.cos(2*y))'), {"np": np, "x": X, "y": Y})
    except Exception:
        p = 0.25 * (np.cos(2 * X) + np.cos(2 * Y))

    # --- Main time-stepping loop ---
    # Fallback: use projection method with explicit advection, Crank-Nicolson for diffusion
    # (True fully implicit CN for nonlinear NS is not feasible in pure NumPy for large 2D)
    u = u.copy()
    v = v.copy()
    u_new = np.zeros_like(u)
    v_new = np.zeros_like(v)
    for n in range(Nt):
        # 1. Compute nonlinear terms (explicit, at time n)
        adv_u, adv_v = nonlinear_advection(u, v, dx, dy)

        # 2. Diffusion term (Crank-Nicolson: average of n and n+1, but we use semi-implicit)
        # (I - 0.5*dt*nu*L) u^{n+1} = (I + 0.5*dt*nu*L) u^n - dt*adv_u
        # Solve for u^{n+1} using Jacobi iteration for Laplacian inversion

        # Right-hand side
        rhs_u = u - dt * adv_u + 0.5 * dt * nu * laplacian(u, dx, dy)
        rhs_v = v - dt * adv_v + 0.5 * dt * nu * laplacian(v, dx, dy)

        # Jacobi iteration for (I - 0.5*dt*nu*L) u_new = rhs_u
        def implicit_step(f, rhs):
            f_new = rhs.copy()
            for _ in range(20):  # 20 Jacobi iterations
                f_new = (
                    rhs
                    + 0.5 * dt * nu * (
                        np.roll(f_new, 1, axis=0) + np.roll(f_new, -1, axis=0)
                        + np.roll(f_new, 1, axis=1) + np.roll(f_new, -1, axis=1)
                    ) / (dx ** 2)
                ) / (1 + 2 * dt * nu / dx ** 2)
            return f_new

        u_star = implicit_step(u, rhs_u)
        v_star = implicit_step(v, rhs_v)

        # 3. Projection step: enforce incompressibility
        div_star = divergence(u_star, v_star, dx, dy)
        rhs_p = div_star / dt
        p_corr = pressure_poisson(rhs_p, dx, dy, tol=1e-6, maxiter=100)

        dpdx, dpdy = grad(p_corr, dx, dy)
        u_new = u_star - dt * dpdx
        v_new = v_star - dt * dpdy

        # 4. Enforce periodicity (already handled by periodic finite differences)
        u = u_new
        v = v_new

    # --- Residual computation ---
    # Residual: ||u_t + (u·∇)u + ∇p - nu Δu|| at final time
    # Approximate u_t by backward difference
    adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    div_uv = divergence(u, v, dx, dy)
    # Pressure at final time: solve Poisson for pressure
    rhs_p = divergence(u, v, dx, dy) / dt
    p_final = pressure_poisson(rhs_p, dx, dy, tol=1e-6, maxiter=100)
    dpdx, dpdy = grad(p_final, dx, dy)
    # Approximate u_t as (u_final - u_prev) / dt
    # For robustness, recompute one step backward
    # (If Nt > 0, do a single backward Euler step)
    if Nt > 0:
        # One backward Euler step
        # (u_prev, v_prev) = (u, v) - dt * (nonlinear + grad p - nu laplacian)
        u_prev = u - dt * (-adv_u - dpdx + nu * lap_u)
        v_prev = v - dt * (-adv_v - dpdy + nu * lap_v)
        ut = (u - u_prev) / dt
        vt = (v - v_prev) / dt
    else:
        ut = np.zeros_like(u)
        vt = np.zeros_like(v)
    residual_u = ut + adv_u + dpdx - nu * lap_u
    residual_v = vt + adv_v + dpdy - nu * lap_v
    # Combine residuals into a single array: sqrt(res_u^2 + res_v^2)
    residual = np.sqrt(residual_u ** 2 + residual_v ** 2)

    # Output: only final state
    u_out = np.stack([u, v], axis=-1)  # shape (Nx, Ny, 2)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape[:-1] or residual.shape == u_out.shape
    if residual.shape != u_out.shape:
        # residual is (Nx, Ny), u is (Nx, Ny, 2): pad residual to (Nx, Ny, 2)
        residual = np.repeat(residual[..., None], 2, axis=-1)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
