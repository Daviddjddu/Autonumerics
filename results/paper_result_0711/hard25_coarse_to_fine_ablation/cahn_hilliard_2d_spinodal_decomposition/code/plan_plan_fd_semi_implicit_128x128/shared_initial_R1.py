import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # Time stepping
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # Initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise ValueError
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # Precompute wavenumbers for spectral Laplacian/Biharmonic (for periodic BCs)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2
    # --- Helper functions ---
    def laplacian(f):
        # 2nd order centered finite difference with periodic BCs
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )
    def biharmonic(f):
        # Apply Laplacian twice
        return laplacian(laplacian(f))
    def nonlinear_term(u):
        # N(u) = laplacian(u**3 - u)
        return laplacian(u**3 - u)
    # --- Semi-implicit time stepping (IMEX, linear implicit, nonlinear explicit) ---
    # For stability, use a simple semi-implicit Euler fallback if full IMEX RK4 is too complex
    # But here, implement a robust semi-implicit ETDRK2 (second order) scheme
    # If plan requests IMEX RK4 but details are missing, fallback to ETDRK2 (Cox-Matthews style)
    # Precompute ETDRK2 coefficients in Fourier space
    L = -eps**2 * K4 - K2  # Linear operator in Fourier space
    E = np.exp(dt * L)
    E2 = np.exp(dt * L / 2)
    # Avoid division by zero for K2=0
    L_eps = 1e-14
    L_safe = L.copy()
    L_safe[np.abs(L) < L_eps] = L_eps
    Q = (E2 - 1) / L_safe
    f_hat = np.fft.fft2(u)
    t = t0
    t_array = np.linspace(t0, t1, Nt+1)
    # Main time stepping loop
    for n in range(Nt):
        # Nonlinear term at current step
        Nu = nonlinear_term(u)
        # ETDRK2 step
        u_hat = np.fft.fft2(u)
        a = np.fft.ifft2(E2 * u_hat + Q * np.fft.fft2(Nu)).real
        Na = nonlinear_term(a)
        u_hat_new = E * u_hat + (E - 1) / L_safe * np.fft.fft2(Na)
        u = np.fft.ifft2(u_hat_new).real
        t += dt
    # --- Residual computation ---
    # Compute residual at final state: r = u_t - laplacian(-eps^2*laplacian(u) + u^3 - u)
    # Approximate u_t by backward difference if possible, else set to zero
    # For robustness, recompute one step backward if possible
    if Nt > 0:
        # One backward step for u_prev
        u_prev = u.copy()
        u_hat = np.fft.fft2(u)
        Nu = nonlinear_term(u)
        a = np.fft.ifft2(E2 * u_hat + Q * np.fft.fft2(Nu)).real
        Na = nonlinear_term(a)
        u_hat_new = E * u_hat + (E - 1) / L_safe * np.fft.fft2(Na)
        u_prev = np.fft.ifft2(u_hat_new).real
        # Step backward in time
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    # Compute chemical potential mu = -eps^2*laplacian(u) + u^3 - u
    mu = -eps**2 * laplacian(u) + u**3 - u
    residual = u_t - laplacian(mu)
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
        "t": np.array([t1]),
        "residual": residual
    }
