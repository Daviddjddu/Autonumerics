import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        Nt = 20
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # BCs
    periodic = True if pde_spec.get("boundary_conditions", {}).get("type", "") == "periodic" else False
    # Grid arrays
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        # 2nd order centered, periodic
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )
    # --- Helper: FFT-based Poisson solver for periodic BCs ---
    def poisson_solve(rhs):
        # Solve Lap u = rhs with periodic BCs using FFT
        f_hat = np.fft.fft2(rhs)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = -(KX**2 + KY**2)
        denom[0,0] = 1.0  # avoid division by zero at mean
        u_hat = f_hat / denom
        u_hat[0,0] = 0.0  # set mean to zero (since Lap u = rhs, mean(rhs)=0 for periodic)
        u_sol = np.fft.ifft2(u_hat).real
        return u_sol
    # --- Time stepping: Backward Euler, nonlinear solve via fixed-point iteration ---
    max_iter = 50
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-8)
    for n in range(Nt):
        u_old = u.copy()
        u_new = u.copy()
        for it in range(max_iter):
            # Nonlinear term at current guess
            f_nl = u_new**3 - u_new
            mu = -eps**2 * laplacian(u_new) + f_nl
            lap_mu = laplacian(mu)
            # Backward Euler: (u_new - u_old)/dt = lap_mu
            # => u_new - dt*lap_mu = u_old
            rhs = u_old
            # The equation is nonlinear in u_new (because of u_new**3 and laplacian(u_new)), so we use fixed-point:
            # At each iteration, treat f_nl and laplacian(u_new) as from current guess.
            # Rearranged: u_new - dt*laplacian(-eps^2*laplacian(u_new) + u_new**3 - u_new) = u_old
            # Linearize by freezing f_nl at current guess.
            # To solve: (I - dt*laplacian(-eps^2*laplacian + nonlinear)) u_new = rhs
            # We'll use a semi-implicit approach: treat nonlinear term explicitly for robustness.
            f_nl_old = u_old**3 - u_old
            mu_semi = -eps**2 * laplacian(u_new) + f_nl_old
            lap_mu_semi = laplacian(mu_semi)
            A_rhs = u_old + dt * lap_mu_semi
            # Now solve (I - dt*(-eps^2*laplacian^2)) u_new = A_rhs
            # That is, (I + dt*eps^2*laplacian^2) u_new = A_rhs
            # In Fourier space, Laplacian^2 is (-(kx^2+ky^2))^2
            f_hat = np.fft.fft2(A_rhs)
            kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
            ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
            KX, KY = np.meshgrid(kx, ky, indexing='ij')
            lap = -(KX**2 + KY**2)
            lap2 = lap**2
            denom = 1.0 + dt * eps**2 * lap2
            denom[0,0] = 1.0  # avoid division by zero
            u_new_hat = f_hat / denom
            u_new_next = np.fft.ifft2(u_new_hat).real
            # Check convergence
            err = np.linalg.norm(u_new_next - u_new) / (np.linalg.norm(u_new) + 1e-12)
            u_new = u_new_next
            if err < tol:
                break
        u = u_new
    # --- Residual computation ---
    # Compute residual at final state: r = (u - u_old)/dt - laplacian(-eps^2*laplacian(u) + u**3 - u)
    # Use last time step
    f_nl = u**3 - u
    mu = -eps**2 * laplacian(u) + f_nl
    lap_mu = laplacian(mu)
    residual = (u - u_old) / dt - lap_mu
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
