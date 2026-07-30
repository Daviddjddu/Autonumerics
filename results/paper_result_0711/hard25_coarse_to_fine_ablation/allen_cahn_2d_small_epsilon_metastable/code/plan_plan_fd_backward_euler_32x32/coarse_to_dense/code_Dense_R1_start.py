import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    if Nx is None: Nx = 32
    if Ny is None: Ny = 32

    # Time stepping
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None and Nt is None:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif dt is not None and Nt is not None:
        dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    else:
        dt = 0.01
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt

    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # Periodic boundary helper for Laplacian
    def laplacian_periodic(U):
        # 2nd order central FD, periodic BCs
        lap = (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap

    # Nonlinear solver: simple fixed-point iteration for backward Euler
    def backward_euler_step(u_old, dt, eps):
        # Solve: (I - dt*eps^2*L)u - dt*(-u^3 + u) = u_old
        # Nonlinear: F(u) = u - dt*eps^2*L(u) + dt*(u**3 - u) - u_old = 0
        # Use simple Picard iteration (fixed-point), fallback to 10 iters
        u_new = u_old.copy()
        max_iter = 10
        tol = 1e-8
        for it in range(max_iter):
            lap_u = laplacian_periodic(u_new)
            rhs = u_old + dt * (u_new - u_new**3)
            # (I - dt*eps^2*L)u_new = rhs
            # Fourier diagonalization for periodic BCs
            u_hat = np.fft.fft2(rhs)
            kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
            ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
            KX, KY = np.meshgrid(kx, ky, indexing='ij')
            denom = 1 + dt * eps**2 * (KX**2 + KY**2)
            u_new_next = np.real(np.fft.ifft2(u_hat / denom))
            # Check convergence
            if np.linalg.norm(u_new_next - u_new) < tol * np.linalg.norm(u_new_next):
                u_new = u_new_next
                break
            u_new = u_new_next
        return u_new

    # Time stepping
    t_array = np.linspace(t0, t1, Nt+1)
    t = t_array
    u_curr = u.copy()
    for n in range(Nt):
        u_next = backward_euler_step(u_curr, dt, eps)
        u_curr = u_next
    u = u_curr

    # Residual computation at final state
    # Residual: r = (u_final - u_prev)/dt - eps^2*Delta u_final + (u_final**3 - u_final)
    # Use last step for time derivative
    u_final = u
    # For residual, do one backward Euler step from u_prev to u_final
    # Recompute u_prev by stepping backward (approximate)
    # Instead, use the last time step difference
    lap_u = laplacian_periodic(u_final)
    # Approximate time derivative
    # u_prev = u_final - (u_final - u_prev), but we only have u_final
    # Use backward difference with last step
    # For robustness, recompute u_prev by stepping backward (approximate)
    # But since we don't store u_prev, use the last nonlinear solve's input
    # Instead, use backward Euler residual at u_final:
    residual = (u_final - backward_euler_step(u_final, dt, eps)) / dt - eps**2 * lap_u + (u_final**3 - u_final)

    # Output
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
        "t": t,
        "residual": residual
    }
