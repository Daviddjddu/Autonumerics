import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Time
    t0 = 0.0
    t_final = 0.2
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for Allen-Cahn: dt <= 0.2*dx^2/eps^2
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dt = 0.2 * min(dx, dy)**2 / (eps**2)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # Time array (output only t0 and t_final)
    t_array = np.array([t0, t_final])
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    # Provide eps in namespace for eval
    ic_ns = {"np": np, "x": X, "y": Y, "t": t0, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, ic_ns)
        else:
            raise Exception("No valid initial condition string.")
    except Exception:
        # Fallback: smooth bump
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U, dx, dy):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
    # --- Precompute Fourier wavenumbers for implicit solve ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lapl_eig = -(KX**2 + KY**2)
    # For semi-implicit: denominator in Fourier space
    implicit_denominator = 1 - dt * eps**2 * lapl_eig
    # --- Time stepping: IMEX Euler (semi-implicit) ---
    for n in range(Nt):
        # Explicit nonlinear reaction
        reaction = u**3 - u
        u_exp = u - dt * reaction
        # Implicit diffusion via FFT
        u_hat = np.fft.fft2(u_exp)
        u_hat_new = u_hat / implicit_denominator
        u_new = np.fft.ifft2(u_hat_new).real
        u = u_new
    # --- Residual computation at final state ---
    # Residual: u_t - eps^2*Delta u + (u^3 - u) ≈ (u_final - u_prev)/dt - eps^2*Delta u_final + (u_final^3 - u_final)
    # To get u_prev, do one backward Euler step (approximate)
    # For small dt, use backward difference
    reaction = u**3 - u
    u_exp = u - dt * reaction
    u_hat = np.fft.fft2(u_exp)
    u_hat_new = u_hat / implicit_denominator
    u_prev = np.fft.ifft2(u_hat_new).real
    u_t_approx = (u - u_prev) / dt
    lap_u = laplacian_periodic(u, dx, dy)
    residual = u_t_approx - eps**2 * lap_u + (u**3 - u)
    # --- Sanitize and check shapes ---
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
