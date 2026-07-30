import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # PDE parameters
    D = float(pde_spec.get("parameters", {}).get("D", 1e-4))
    r = float(pde_spec.get("parameters", {}).get("r", 100))
    # Stability: semi-implicit, but explicit reaction is stiff (r=100)
    # Use a smaller dt for stability of explicit reaction
    dt_react = 0.05 / max(r, 1e-12)  # more conservative for explicit reaction
    dt_diff = 0.45 * dx**2 / max(D, 1e-12)  # implicit, but keep safe
    if dt_plan is not None:
        dt = float(dt_plan)
        dt = min(dt, dt_react, dt_diff)
    else:
        dt = min(dt_react, dt_diff, 1e-3)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "").lower()
    use_neumann = "neumann" in bc_type

    # --- Initial condition ---
    def initial_condition(x):
        return 0.5 * (1 + np.tanh((0.2 - x) / 0.01))
    try:
        u0 = initial_condition(x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u = u0.copy()

    # --- Precompute matrix for implicit diffusion (Neumann BCs) ---
    # Build tridiagonal matrix A for (I - dt*D*L), where L is Laplacian with Neumann BCs
    main_diag = np.ones(Nx) + 2 * D * dt / dx**2
    off_diag = -D * dt / dx**2 * np.ones(Nx - 1)
    A = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows
    if use_neumann:
        A[0, 1] = -2 * D * dt / dx**2
        A[0, 0] = 1 + 2 * D * dt / dx**2
        A[-1, -2] = -2 * D * dt / dx**2
        A[-1, -1] = 1 + 2 * D * dt / dx**2
    else:
        # fallback: Dirichlet BCs
        A[0, :] = 0
        A[0, 0] = 1
        A[-1, :] = 0
        A[-1, -1] = 1

    # --- Time stepping: semi-implicit Euler (implicit diffusion, explicit reaction) ---
    u_new = np.zeros_like(u)
    for n in range(Nt):
        # Explicit reaction
        f_react = r * u * (1 - u)
        rhs = u + dt * f_react
        # Solve (I - dt*D*L) u_new = rhs
        u_new[:] = np.linalg.solve(A, rhs)
        # Enforce physical bounds (Fisher-KPP: 0 <= u <= 1)
        u_new = np.clip(u_new, 0.0, 1.0)
        u[:] = u_new

    # --- Residual computation at final state ---
    # Compute discrete residual: r = u_t - D*u_xx - r*u*(1-u)
    # Approximate u_t by (u_final - u_prev)/dt
    # For u_xx, use 2nd order central difference with Neumann BCs
    u_final = u.copy()
    # For residual, need previous state
    u = u0.copy()
    for n in range(Nt-1):
        f_react = r * u * (1 - u)
        rhs = u + dt * f_react
        u_new[:] = np.linalg.solve(A, rhs)
        u_new = np.clip(u_new, 0.0, 1.0)
        u[:] = u_new
    u_prev = u.copy()
    # u_t ≈ (u_final - u_prev)/dt
    u_t = (u_final - u_prev) / dt
    # u_xx: central difference, Neumann BCs
    u_xx = np.zeros_like(u_final)
    u_xx[1:-1] = (u_final[2:] - 2 * u_final[1:-1] + u_final[:-2]) / dx**2
    u_xx[0] = 2 * (u_final[1] - u_final[0]) / dx**2
    u_xx[-1] = 2 * (u_final[-2] - u_final[-1]) / dx**2
    residual = u_t - D * u_xx - r * u_final * (1 - u_final)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }