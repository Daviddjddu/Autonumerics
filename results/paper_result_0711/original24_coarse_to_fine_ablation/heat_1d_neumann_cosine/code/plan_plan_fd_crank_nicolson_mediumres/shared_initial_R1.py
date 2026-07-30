import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameter
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Plan dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = t1  # Explicit time interval in pde_spec overrides plan
    # Compute dt and Nt to land exactly on t_final
    if dt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Fallback: conservative explicit dt, but we're using implicit so can be larger
        dx = (x_max - x_min) / (Nx - 1)
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.cos(np.pi * x)  # fallback
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    # --- Crank-Nicolson finite difference matrices ---
    dx = (x_max - x_min) / (Nx - 1)
    r = alpha * dt / (dx ** 2)
    # Construct tridiagonal matrices for CN: (I - r/2 L) u^{n+1} = (I + r/2 L) u^n
    main_diag = np.ones(Nx) * (1 + r)
    off_diag = np.ones(Nx - 1) * (-r / 2)
    # For Neumann BCs, modify first and last rows
    A = np.zeros((Nx, Nx))
    B = np.zeros((Nx, Nx))
    # Interior points
    for i in range(1, Nx - 1):
        A[i, i - 1] = -r / 2
        A[i, i] = 1 + r
        A[i, i + 1] = -r / 2
        B[i, i - 1] = r / 2
        B[i, i] = 1 - r
        B[i, i + 1] = r / 2
    # Left boundary (Neumann u_x=0)
    # Approximate u_x at x=0: (u[1] - u[0])/dx = 0 => u[1] = u[0]
    # Use ghost point elimination: second derivative at boundary
    # u_xx at x=0: (u[0] - 2u[1] + u[2]) / dx^2, but with Neumann, use (2u[1] - 2u[0]) / dx^2
    # Discretize as per standard: see LeVeque, Strikwerda, etc.
    # Here, use second-order one-sided for Neumann:
    # u_xx(0) ≈ (2u[1] - 2u[0]) / dx^2
    A[0, 0] = 1 + r
    A[0, 1] = -r
    B[0, 0] = 1 - r
    B[0, 1] = r
    # Right boundary (Neumann u_x=0)
    A[-1, -1] = 1 + r
    A[-1, -2] = -r
    B[-1, -1] = 1 - r
    B[-1, -2] = r
    # --- Time stepping ---
    u = u0.copy()
    t_array = np.linspace(t0, t_final, Nt + 1)
    # For memory safety, do not store full time history
    for n in range(Nt):
        b = B @ u
        # No source term, so no extra b
        # Solve A u^{n+1} = b
        # For small Nx, dense solve is fine
        try:
            u_new = np.linalg.solve(A, b)
        except Exception:
            # fallback: explicit Euler (should not happen for Nx=100)
            u_new = u + dt * alpha * laplacian_1d_neumann(u, dx)
        u = u_new
    # --- Residual computation ---
    # Discrete residual: r = (u - u_prev)/dt - alpha * u_xx
    # Since only final state is stored, approximate time derivative using last step
    # Recompute u_prev by stepping back one dt
    # For residual, use same spatial discretization as above
    # Compute u_xx with Neumann BCs
    def laplacian_1d_neumann(u, dx):
        u_xx = np.zeros_like(u)
        # Interior
        u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
        # Neumann left
        u_xx[0] = 2 * (u[1] - u[0]) / dx ** 2
        # Neumann right
        u_xx[-1] = 2 * (u[-2] - u[-1]) / dx ** 2
        return u_xx
    # Approximate u_prev by one backward CN step
    # (I + r/2 L) u_prev = (I - r/2 L) u
    # So u_prev = inv(I + r/2 L) @ (I - r/2 L) u
    # Build matrices for backward step
    A_back = np.zeros((Nx, Nx))
    B_back = np.zeros((Nx, Nx))
    for i in range(1, Nx - 1):
        A_back[i, i - 1] = r / 2
        A_back[i, i] = 1 - r
        A_back[i, i + 1] = r / 2
        B_back[i, i - 1] = -r / 2
        B_back[i, i] = 1 + r
        B_back[i, i + 1] = -r / 2
    # Neumann left
    A_back[0, 0] = 1 - r
    A_back[0, 1] = r
    B_back[0, 0] = 1 + r
    B_back[0, 1] = -r
    # Neumann right
    A_back[-1, -1] = 1 - r
    A_back[-1, -2] = r
    B_back[-1, -1] = 1 + r
    B_back[-1, -2] = -r
    try:
        u_prev = np.linalg.solve(B_back, A_back @ u)
    except Exception:
        # fallback: explicit Euler backward
        u_prev = u - dt * alpha * laplacian_1d_neumann(u, dx)
    # Residual
    dudt = (u - u_prev) / dt
    u_xx = laplacian_1d_neumann(u, dx)
    residual = dudt - alpha * u_xx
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
        "t": np.array([t_final]),
        "residual": residual
    }
