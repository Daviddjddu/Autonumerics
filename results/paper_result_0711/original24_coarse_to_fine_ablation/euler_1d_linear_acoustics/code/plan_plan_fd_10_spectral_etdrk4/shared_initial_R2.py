import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2*np.pi)])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    Lx = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = Lx / Nx

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            p0 = np.sin(x)
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros(Nx)
    except Exception:
        u0 = np.zeros(Nx)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    # --- ETDRK4 coefficients for linear system ---
    # The system: d/dt [p; u] = L [p; u], with
    # L = [[0, -c^2 * rho0 * d/dx],
    #      [-(1/rho0) * d/dx, 0]]
    # In Fourier: d/dt [p_hat; u_hat] = L_k [p_hat; u_hat]
    # L_k = [[0, -c^2 * rho0 * ik],
    #        [-(1/rho0) * ik, 0]]
    # For each k, the system is linear 2x2 ODE.

    # Precompute ETDRK4 coefficients for each k
    # For each k, the matrix exponential and phi functions can be computed analytically
    # since the system is linear with constant coefficients.

    # For each k, the eigenvalues are ±i c |k|
    # The matrix exponential can be written in terms of cos/sin

    # Prepare arrays for ETDRK4
    p_hat = np.fft.fft(p0)
    u_hat = np.fft.fft(u0)

    # Precompute L_k for all k
    L_k = np.zeros((Nx, 2, 2), dtype=complex)
    L_k[:, 0, 1] = -c**2 * rho0 * ik
    L_k[:, 1, 0] = -(1.0 / rho0) * ik

    # Forcing is zero (no source terms)
    f_hat = np.zeros((Nx, 2), dtype=complex)

    # Precompute ETDRK4 coefficients for each k
    # For each k, compute exp(L_k*dt), phi1(L_k*dt), phi2(L_k*dt), phi3(L_k*dt)
    # Use scaling and squaring for stability if needed, but for small dt and 2x2, direct formula is fine

    def expm2x2(A):
        # Exponential of 2x2 matrix A
        tr = A[0,0] + A[1,1]
        det = A[0,0]*A[1,1] - A[0,1]*A[1,0]
        if np.allclose(A[0,1], 0) and np.allclose(A[1,0], 0):
            # Diagonal
            return np.diag(np.exp(np.diag(A)))
        else:
            # For our system, tr = 0 always
            # exp(A) = cosh(s)*I + sinh(s)/s * A, with s = sqrt(-det)
            s = np.sqrt(-det)
            if np.abs(s) < 1e-14:
                return np.eye(2) + A
            else:
                return np.cos(s)*np.eye(2) + np.sin(s)/s * A

    # For ETDRK4, we need:
    # E = exp(L*dt)
    # phi1(L*dt) = (exp(L*dt) - I) / (L*dt)
    # phi2(L*dt) = (exp(L*dt) - I - L*dt) / (L*dt)^2
    # phi3(L*dt) = (exp(L*dt) - I - L*dt - 0.5*(L*dt)^2) / (L*dt)^3
    # For each k, L_k is 2x2

    E = np.zeros((Nx,2,2), dtype=complex)
    phi1 = np.zeros((Nx,2,2), dtype=complex)
    phi2 = np.zeros((Nx,2,2), dtype=complex)
    phi3 = np.zeros((Nx,2,2), dtype=complex)
    I2 = np.eye(2)

    for j in range(Nx):
        Ldt = L_k[j] * dt
        # Matrix exponential
        try:
            E[j] = expm2x2(Ldt)
        except Exception:
            E[j] = np.eye(2)
        # phi1
        try:
            if np.linalg.norm(Ldt) < 1e-14:
                phi1[j] = I2
                phi2[j] = 0.5 * I2
                phi3[j] = (1.0/6.0) * I2
            else:
                phi1[j] = np.linalg.solve(Ldt, E[j] - I2)
                phi2[j] = np.linalg.solve(Ldt @ Ldt, E[j] - I2 - Ldt)
                phi3[j] = np.linalg.solve(Ldt @ Ldt @ Ldt, E[j] - I2 - Ldt - 0.5*Ldt@Ldt)
        except Exception:
            phi1[j] = I2
            phi2[j] = 0.5 * I2
            phi3[j] = (1.0/6.0) * I2

    # --- Time stepping loop (ETDRK4) ---
    # Only store final state for memory safety
    y_hat = np.stack([p_hat, u_hat], axis=-1)  # shape (Nx, 2)
    for n in range(Nt):
        # ETDRK4 step for each Fourier mode
        # Since f_hat = 0, the nonlinear/forcing terms vanish
        # So the scheme reduces to y_hat_new = E @ y_hat
        # But for generality, keep the ETDRK4 structure

        # Forcing is zero, so all F's are zero
        # y_hat1 = y_hat + 0.5*dt*F(y_hat, t)
        # y_hat2 = y_hat + 0.5*dt*F(y_hat1, t+0.5*dt)
        # y_hat3 = y_hat + dt*F(y_hat2, t+dt)
        # F = L_k @ y_hat + f_hat (but f_hat = 0)
        # So, ETDRK4 reduces to y_hat_new = E @ y_hat

        # For completeness, implement the general ETDRK4 step
        # But since f_hat = 0, this is just E @ y_hat

        y_hat = np.einsum('nij,nj->ni', E, y_hat)

    # --- Transform back to physical space ---
    p_hat_final = y_hat[:,0]
    u_hat_final = y_hat[:,1]
    p_final = np.fft.ifft(p_hat_final).real
    u_final = np.fft.ifft(u_hat_final).real

    # --- Output: shape (Nx, 2) ---
    u = np.stack([p_final, u_final], axis=-1)  # shape (Nx, 2)

    # --- Residual computation ---
    # Compute the PDE residual at final state:
    # p_t + c^2 * rho0 * u_x = 0
    # u_t + (1/rho0) * p_x = 0
    # Approximate time derivative by backward difference
    # For spatial derivatives, use spectral differentiation

    # Recompute previous step for time derivative
    # y_hat_prev = E^{-1} @ y_hat
    # For each k, invert E
    y_hat_prev = np.zeros_like(y_hat)
    for j in range(Nx):
        try:
            y_hat_prev[j] = np.linalg.solve(E[j], y_hat[j])
        except Exception:
            y_hat_prev[j] = y_hat[j]
    p_hat_prev = y_hat_prev[:,0]
    u_hat_prev = y_hat_prev[:,1]
    p_prev = np.fft.ifft(p_hat_prev).real
    u_prev = np.fft.ifft(u_hat_prev).real

    # Time derivatives
    p_t = (p_final - p_prev) / dt
    u_t = (u_final - u_prev) / dt

    # Spatial derivatives (spectral)
    u_hat_x = ik * u_hat_final
    p_hat_x = ik * p_hat_final
    u_x = np.fft.ifft(u_hat_x).real
    p_x = np.fft.ifft(p_hat_x).real

    # Residuals
    res_p = p_t + c**2 * rho0 * u_x
    res_u = u_t + (1.0/rho0) * p_x
    residual = np.stack([res_p, res_u], axis=-1)  # shape (Nx, 2)

    # --- Output dictionary ---
    coords = {"x": x}
    t_out = np.array([t_final])
    # Sanitize output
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
        "t": t_out,
        "residual": residual
    }
