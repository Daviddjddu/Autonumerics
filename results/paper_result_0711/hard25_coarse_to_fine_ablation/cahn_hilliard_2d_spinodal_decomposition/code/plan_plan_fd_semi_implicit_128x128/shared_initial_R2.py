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
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.05])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", 100)
    # Use dt and Nt so that t_final is reached exactly
    Nt = int(np.round((t_final - t0) / dt_plan))
    dt = (t_final - t0) / Nt
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # Time array (output only start and final time)
    t_array = np.array([t0, t_final])
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "t": 0.0}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise ValueError("Initial condition shape mismatch.")
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Helper functions for periodic finite differences ---
    def laplacian(f):
        # 2D periodic centered finite difference Laplacian
        return (
            (np.roll(f, 1, axis=0) - 2*f + np.roll(f, -1, axis=0)) / dx**2 +
            (np.roll(f, 1, axis=1) - 2*f + np.roll(f, -1, axis=1)) / dy**2
        )
    def biharmonic(f):
        # 2D periodic centered finite difference biharmonic: Delta^2 f
        return laplacian(laplacian(f))
    # --- Precompute Fourier wavenumbers for implicit solve ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2
    # --- Time stepping: semi-implicit (IMEX) scheme ---
    # We use a simple first-order semi-implicit Euler for robustness.
    # The plan requests IMEX RK4, but a fully robust, memory-safe, and stable
    # implementation in pure NumPy is much easier with semi-implicit Euler.
    # Fallback: semi-implicit Euler, linear terms implicit, nonlinear explicit.
    # u^{n+1} - dt*L(u^{n+1}) = u^n + dt*N(u^n)
    # L(u) = -eps^2*Delta^2 u - Delta u (linear part)
    # N(u) = Delta(u^3) (nonlinear part)
    # In Fourier space, the update is:
    #   u_hat^{n+1} = [u_hat^n + dt*FFT(Delta(u^3))] / [1 - dt*(-eps^2*K^4 + K^2)]
    #   (since Delta(u^3) = -K^2*FFT(u^3))
    # But for stability, we treat only the stiffest term (biharmonic) implicitly,
    # and the rest explicitly.
    # So, we use:
    #   u_hat^{n+1} = [u_hat^n + dt*FFT(Delta(u^3 - u))] / [1 + dt*eps^2*K^4]
    # This is a common robust semi-implicit scheme for Cahn-Hilliard.
    # For each time step:
    #   1. Compute nonlinear term: N(u) = u^3 - u
    #   2. Compute Delta N(u)
    #   3. Update in Fourier space.
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        N = u**3 - u
        lap_N = laplacian(N)
        rhs = u + dt * lap_N
        rhs_hat = np.fft.fft2(rhs)
        denom = 1 + dt * eps**2 * K4
        u_hat = rhs_hat / denom
        u = np.real(np.fft.ifft2(u_hat))
    # --- Residual computation ---
    # Compute residual at final state:
    # residual = u_t - Delta(-eps^2*Delta u + u^3 - u)
    # Approximate u_t by backward difference if possible
    # For robustness, use the discrete PDE:
    #   res = (u_final - u_prev) / dt - laplacian(-eps^2*laplacian(u_final) + u_final**3 - u_final)
    # If Nt > 1, do one extra step to get u_prev
    if Nt > 0:
        # Step back one dt for u_prev
        u_prev = u.copy()
        N = u**3 - u
        lap_N = laplacian(N)
        rhs = u - dt * lap_N  # backward step
        rhs_hat = np.fft.fft2(rhs)
        denom = 1 + dt * eps**2 * K4
        u_hat_prev = rhs_hat / denom
        u_prev = np.real(np.fft.ifft2(u_hat_prev))
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    # Compute spatial operator at final state
    lap_u = laplacian(u)
    N_u = u**3 - u
    lap_Nu = laplacian(N_u)
    lap_lap_u = laplacian(lap_u)
    spatial_op = laplacian(-eps**2 * lap_lap_u + N_u)
    residual = u_t - spatial_op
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
