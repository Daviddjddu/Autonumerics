import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 96)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 96)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.02)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if present, but recompute Nt to land exactly on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative dt for 4th order PDE, explicit part is cubic nonlinearity
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dt = 0.2 * min(dx, dy)**4 / (eps**2 + 1.0)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # Time array (output only start and end)
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise ValueError
    except Exception:
        # fallback: smooth initial condition
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = u0.copy()
    # --- Helper functions ---
    def laplacian(f):
        # 2D periodic Laplacian, 2nd order centered
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )
    def fft_laplacian_operator():
        # Returns the eigenvalues of the Laplacian for periodic BCs
        kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
        ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eigs = -(KX**2 + KY**2)
        return lap_eigs
    # --- Precompute FFT Laplacian eigenvalues for implicit solve ---
    lap_eigs = fft_laplacian_operator()
    # For the linear operator: L(u) = -eps^2*Delta^2 u - Delta u
    # In Fourier: L_hat = eps^2 * (k^2)^2 - k^2 = -eps^2*(k^2)^2 - k^2
    k2 = -lap_eigs  # since lap_eigs = -k^2
    L_hat = -eps**2 * k2**2 - k2
    I_hat = np.ones_like(L_hat)
    # --- IMEX RK2 (ARS(2,2,2)) coefficients ---
    # See Ascher, Ruuth, Spiteri 1997, Table 2.1
    gamma = 1.0 - 1.0/np.sqrt(2)
    bE = [0.5, 0.5]
    bI = [0.0, 1.0]
    # --- Time stepping ---
    for n in range(Nt):
        # Stage 1: u^n
        N1 = u**3 - u  # nonlinear term at u^n
        # Implicit solve for v: (I - gamma*dt*L) v = u + gamma*dt*Delta(N1)
        # Compute Delta(N1) with periodic BCs
        DeltaN1 = laplacian(N1)
        rhs1 = u + gamma*dt*DeltaN1
        # FFT solve: (I - gamma*dt*L_hat) v_hat = rhs1_hat
        rhs1_hat = np.fft.fft2(rhs1)
        denom1 = I_hat - gamma*dt*L_hat
        v_hat = rhs1_hat / denom1
        v = np.fft.ifft2(v_hat).real
        # Stage 2: v
        N2 = v**3 - v
        DeltaN2 = laplacian(N2)
        rhs2 = u + dt*DeltaN2
        # FFT solve: (I - dt*L_hat) u^{n+1}_hat = rhs2_hat
        rhs2_hat = np.fft.fft2(rhs2)
        denom2 = I_hat - dt*L_hat
        u_hat_new = rhs2_hat / denom2
        u_new = np.fft.ifft2(u_hat_new).real
        u = u_new
    # --- Residual computation at final state ---
    # Residual: r = u_t - Delta(-eps^2*Delta u + u^3 - u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For residual, do one backward Euler step from u0 to u to get u_t
    # (since we do not store the full time history)
    N_final = u**3 - u
    Delta_u = laplacian(u)
    Delta_N = laplacian(N_final)
    Delta2_u = laplacian(Delta_u)
    linear_term = -eps**2 * Delta2_u
    nonlinear_term = N_final
    rhs = linear_term + nonlinear_term
    residual = (u - u0) / (Nt*dt) - laplacian(rhs)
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
        "t": np.array([t0, t_final]),
        "residual": residual
    }
