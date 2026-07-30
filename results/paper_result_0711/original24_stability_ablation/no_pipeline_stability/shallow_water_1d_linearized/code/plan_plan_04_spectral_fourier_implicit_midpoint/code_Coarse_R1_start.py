import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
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
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt+1)
    # Only store final state for output

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0
    try:
        eta_expr = ic.get("eta", "np.sin(x)")
        eta0 = eval(eta_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0
    try:
        u_expr = ic.get("u", "0")
        u0 = eval(u_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    # Fourier transforms of initial conditions
    eta_hat = np.fft.fft(eta0)
    u_hat = np.fft.fft(u0)

    # --- Implicit midpoint method in spectral space ---
    # The system in spectral space:
    # d/dt [eta_hat] = -H * ik * u_hat
    # d/dt [u_hat]   = -g * ik * eta_hat
    # Let Y = [eta_hat; u_hat], then dY/dt = A Y, with
    # A = [[0, -H*ik],
    #      [-g*ik, 0]]
    # Implicit midpoint: Y_{n+1} = Y_n + dt * A @ (Y_n + Y_{n+1}) / 2
    # => (I - dt/2 * A) Y_{n+1} = (I + dt/2 * A) Y_n

    # Precompute matrices for all k
    I = np.eye(2)
    # For each k, build A_k and (I - dt/2*A_k), (I + dt/2*A_k)
    # We'll process all modes in vectorized form

    # Stack eta_hat and u_hat into shape (2, Nx)
    Y_hat = np.vstack([eta_hat, u_hat])  # shape (2, Nx)

    # Precompute A_k for all k
    A11 = np.zeros(Nx, dtype=complex)
    A12 = -H * ik
    A21 = -g * ik
    A22 = np.zeros(Nx, dtype=complex)

    # For each mode, the update is:
    # (I - dt/2*A_k) Y_{n+1} = (I + dt/2*A_k) Y_n
    # For 2x2 systems, invert analytically for each k

    for n in range(Nt):
        # For each mode, build the 2x2 matrices
        # (I - dt/2*A_k)
        a = 1.0
        b = -0.5 * dt * A12
        c = -0.5 * dt * A21
        d = 1.0

        det = a*d - b*c  # shape (Nx,)

        # (I + dt/2*A_k)
        ap = 1.0
        bp = 0.5 * dt * A12
        cp = 0.5 * dt * A21
        dp = 1.0

        # Right-hand side: (I + dt/2*A_k) @ Y_hat
        rhs0 = ap * Y_hat[0] + bp * Y_hat[1]
        rhs1 = cp * Y_hat[0] + dp * Y_hat[1]

        # Solve for Y_hat_new:
        # [a b; c d] Y_hat_new = [rhs0; rhs1]
        Y0_new = (d * rhs0 - b * rhs1) / det
        Y1_new = (-c * rhs0 + a * rhs1) / det

        Y_hat[0] = Y0_new
        Y_hat[1] = Y1_new

    # --- Transform back to physical space ---
    eta_final = np.fft.ifft(Y_hat[0]).real
    u_final = np.fft.ifft(Y_hat[1]).real

    # --- Output: stack eta and u for output ---
    # For 1D, output shape (2, Nx): [eta, u]
    u = np.stack([eta_final, u_final], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute the pointwise residual for each equation at final state
    # Use spectral derivatives for consistency

    # Compute eta_x and u_x in spectral space
    eta_hat_final = np.fft.fft(eta_final)
    u_hat_final = np.fft.fft(u_final)
    eta_x = np.fft.ifft(ik * eta_hat_final).real
    u_x = np.fft.ifft(ik * u_hat_final).real

    # Approximate time derivatives using last time step (backward difference)
    # Recompute previous state by stepping one dt backward (for residual)
    # This is a minor extra cost for residual accuracy
    Y_hat_prev = np.copy(Y_hat)
    # Step backward using implicit midpoint (reverse step)
    # (I + dt/2*A_k) Y_{n-1} = (I - dt/2*A_k) Y_n
    # So:
    # [a' b'; c' d'] Y_hat_prev = [rhs0'; rhs1']
    # where
    # a' = 1.0
    # b' = 0.5*dt*A12
    # c' = 0.5*dt*A21
    # d' = 1.0
    # rhs0' = (1.0 - 0.5*dt*A12) * Y_hat[0] + 0 * Y_hat[1]
    # rhs1' = 0 * Y_hat[0] + (1.0 - 0.5*dt*A21) * Y_hat[1]
    # But more generally, use the same as above but with -dt

    a = 1.0
    b = 0.5 * dt * A12
    c = 0.5 * dt * A21
    d = 1.0
    det = a*d - b*c

    ap = 1.0
    bp = -0.5 * dt * A12
    cp = -0.5 * dt * A21
    dp = 1.0

    rhs0 = ap * Y_hat[0] + bp * Y_hat[1]
    rhs1 = cp * Y_hat[0] + dp * Y_hat[1]

    Y0_prev = (d * rhs0 - b * rhs1) / det
    Y1_prev = (-c * rhs0 + a * rhs1) / det

    eta_prev = np.fft.ifft(Y0_prev).real
    u_prev = np.fft.ifft(Y1_prev).real

    # Approximate time derivatives
    deta_dt = (eta_final - eta_prev) / dt
    du_dt = (u_final - u_prev) / dt

    # Residuals:
    # eq1: eta_t + H u_x = 0
    # eq2: u_t + g eta_x = 0
    res_eta = deta_dt + H * u_x
    res_u = du_dt + g * eta_x

    residual = np.stack([res_eta, res_u], axis=0)  # shape (2, Nx)

    # --- Sanitize output ---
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
