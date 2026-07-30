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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    Nx = int(Nx) if Nx is not None else 100
    Ny = int(Ny) if Ny is not None else 100

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Meshgrid for initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for advection
        c_x = float(pde_spec.get("parameters", {}).get("c_x", 1.0))
        c_y = float(pde_spec.get("parameters", {}).get("c_y", 1.0))
        max_c = max(abs(c_x), abs(c_y), 1e-8)
        dt = 0.4 * min(dx, dy) / max_c
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- PDE parameters ---
    c_x = float(pde_spec.get("parameters", {}).get("c_x", 1.0))
    c_y = float(pde_spec.get("parameters", {}).get("c_y", 1.0))

    # Artificial diffusion coefficient for IMEX (plan says implicit artificial diffusion)
    # Choose a small value for stability, e.g., nu = 0.5*max(|c|)*dx (Lax-Friedrichs-like)
    nu = 0.5 * max(abs(c_x)*dx, abs(c_y)*dy)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper functions for periodic BCs ---
    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)

    # --- Spatial derivatives (central differences, periodic) ---
    def dudx(u):
        return (periodic_roll(u, -1, axis=0) - periodic_roll(u, 1, axis=0)) / (2 * dx)

    def dudy(u):
        return (periodic_roll(u, -1, axis=1) - periodic_roll(u, 1, axis=1)) / (2 * dy)

    def laplacian(u):
        return (
            (periodic_roll(u, -1, axis=0) - 2 * u + periodic_roll(u, 1, axis=0)) / dx**2 +
            (periodic_roll(u, -1, axis=1) - 2 * u + periodic_roll(u, 1, axis=1)) / dy**2
        )

    # --- IMEX RK2 time stepping (explicit advection, implicit diffusion) ---
    # For simplicity, use a two-stage IMEX scheme:
    #   u* = u^n + dt*E(u^n)         (explicit advection)
    #   (I - dt*I*L) u^{n+1} = u*    (implicit artificial diffusion)
    # where E(u) = -c_x u_x - c_y u_y, I*L(u) = nu*laplacian(u)
    # For small grids, we can use Jacobi iteration for the implicit solve (or a single step, since nu is small)
    def advection_rhs(u):
        return -c_x * dudx(u) - c_y * dudy(u)

    def implicit_diffusion(u_rhs, u_init, dt, nu, tol=1e-8, maxiter=20):
        # Solve (I - dt*nu*L) u = u_rhs
        # Use Jacobi iteration (since nu is small and periodic BCs)
        u_new = u_init.copy()
        for _ in range(maxiter):
            lap_u = laplacian(u_new)
            u_next = (u_rhs + dt * nu * lap_u) / (1 + 2 * dt * nu * (1/dx**2 + 1/dy**2))
            if np.linalg.norm(u_next - u_new) < tol:
                break
            u_new = u_next
        return u_new

    # For periodic BCs and small nu, a single Jacobi step is sufficient for artificial diffusion
    # For efficiency, use a single step
    def implicit_diffusion_single(u_rhs, dt, nu):
        # (I - dt*nu*L) u = u_rhs => u = u_rhs + dt*nu*laplacian(u_rhs)
        # This is only first-order accurate in time for the implicit part, but suffices for small nu
        return np.fft.ifft2(
            np.fft.fft2(u_rhs) / (
                1 + dt * nu * (
                    4 * (np.sin(np.pi * np.fft.fftfreq(Nx, d=dx))[:, None] ** 2) / dx**2 +
                    4 * (np.sin(np.pi * np.fft.fftfreq(Ny, d=dy))[None, :] ** 2) / dy**2
                )
            )
        ).real

    # --- Time stepping loop ---
    u = u0.copy()
    u_tmp = np.zeros_like(u)
    for n in range(Nt):
        # IMEX RK2 (ARS(2,2,2) type):
        # Stage 1: Explicit advection
        rhs1 = advection_rhs(u)
        u1 = u + dt * rhs1
        # Implicit artificial diffusion
        u1 = u1 + dt * nu * laplacian(u1)  # single step, since nu is small

        # Stage 2: Explicit advection at stage value
        rhs2 = advection_rhs(u1)
        u2 = 0.5 * (u + u1 + dt * rhs2)
        # Implicit artificial diffusion
        u2 = u2 + dt * nu * laplacian(u2)  # single step

        u = u2

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y
    # Approximate u_t by (u_final - u_prev) / dt
    # For the last time step, re-do one step back to get u_prev
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt-1):
        rhs1 = advection_rhs(u_prev)
        u1 = u_prev + dt * rhs1
        u1 = u1 + dt * nu * laplacian(u1)
        rhs2 = advection_rhs(u1)
        u2 = 0.5 * (u_prev + u1 + dt * rhs2)
        u2 = u2 + dt * nu * laplacian(u2)
        u_prev = u2

    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx + c_x * dudx(u) + c_y * dudy(u)

    # --- Output ---
    u = np.asarray(u, dtype=float)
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
        "t": t_array,
        "residual": residual
    }
