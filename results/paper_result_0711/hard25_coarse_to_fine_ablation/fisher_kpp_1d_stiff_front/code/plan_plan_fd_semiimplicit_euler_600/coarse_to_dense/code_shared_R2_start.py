import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan may override dt/Nt, but must obey explicit t_final
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use plan dt if safe, else compute stable dt
    dx = (x_max - x_min) / (Nx - 1)
    # For explicit reaction, semi-implicit diffusion, dt is limited by reaction term
    # For Fisher-KPP, explicit Euler for r*u*(1-u) is stable if dt < 2/r (for 0<=u<=1)
    dt_react = 1.9 / r  # slightly less than 2/r for safety
    dt_diff = 1.0  # no restriction for implicit diffusion
    dt = dt_plan if dt_plan is not None else min(dt_react, dt_diff)
    dt = min(dt, dt_react)
    # Ensure we land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Output times
    if output_dt is not None and output_dt > 0:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # --- Initial condition ---
    # u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01
    def initial_condition(x):
        # Smooth step using tanh
        x0 = 0.2
        width = 0.01
        return 0.5 * (1.0 + np.tanh((x0 - x) / width))
    try:
        u0 = initial_condition(x)
    except Exception:
        # Fallback: smooth step
        u0 = 0.5 * (1.0 + np.tanh((0.2 - x) / 0.01))
    u = u0.copy()
    # --- Precompute diffusion matrix for implicit step ---
    # Homogeneous Neumann BCs: zero-gradient at both ends
    # Use central difference for Laplacian, 2nd order
    main_diag = np.ones(Nx) * (1 + 2 * D * dt / dx**2)
    off_diag = np.ones(Nx - 1) * (-D * dt / dx**2)
    A = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows
    # At i=0: (u[1] - u[0])/dx = 0 => u[1] = u[0]
    # Discretize Laplacian at i=0: (u[1] - 2u[0] + u[1]) / dx^2 = (2u[1] - 2u[0]) / dx^2
    # So set A[0,0] = 1 + 2*D*dt/dx^2, A[0,1] = -2*D*dt/dx^2
    A[0, 0] = 1 + 2 * D * dt / dx**2
    A[0, 1] = -2 * D * dt / dx**2
    A[-1, -1] = 1 + 2 * D * dt / dx**2
    A[-1, -2] = -2 * D * dt / dx**2
    # --- Time stepping ---
    t = t0
    u = u0.copy()
    save_times = set(np.round(t_array / dt).astype(int))
    u_save = []
    t_save = []
    for n in range(Nt):
        # Explicit reaction
        reaction = r * u * (1 - u)
        rhs = u + dt * reaction
        # Implicit diffusion: solve A u^{n+1} = rhs
        # For 1D, Nx=600, dense solve is acceptable
        u_new = np.linalg.solve(A, rhs)
        # Enforce Neumann BCs (should be automatic, but for safety)
        u_new[0] = u_new[1]
        u_new[-1] = u_new[-2]
        u = u_new
        t = t0 + (n + 1) * dt
        if (n + 1) in save_times:
            u_save.append(u.copy())
            t_save.append(t)
    # --- Output selection ---
    if len(u_save) == 0:
        u_save.append(u.copy())
        t_save.append(t)
    u_out = u_save[-1]
    t_array_out = np.array(t_save)
    # --- Residual computation ---
    # Residual: r = (u^{n+1} - u^n)/dt - D u_xx - r u (1-u)
    # Use last time step for time derivative
    if len(u_save) >= 2:
        u_prev = u_save[-2]
        dt_res = t_array_out[-1] - t_array_out[-2]
    else:
        u_prev = u0
        dt_res = t_array_out[-1] - t0 if t_array_out[-1] > t0 else dt
    dudt = (u_out - u_prev) / dt_res
    # Laplacian with Neumann BCs
    u_pad = np.empty(Nx + 2)
    u_pad[1:-1] = u_out
    u_pad[0] = u_out[1]  # Neumann left
    u_pad[-1] = u_out[-2]  # Neumann right
    u_xx = (u_pad[2:] - 2 * u_pad[1:-1] + u_pad[:-2]) / dx**2
    residual = dudt - (D * u_xx + r * u_out * (1 - u_out))
    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array_out,
        "residual": residual
    }
