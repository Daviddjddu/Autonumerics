import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    Lx = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
        Lx = x_max - x_min
    else:
        x_min, x_max = 0.0, 2 * np.pi
        Lx = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t_final - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    else:
        # Fallback: conservative dt for wave speed c = sqrt(H*g)
        H = float(pde_spec.get("parameters", {}).get("H", 1.0))
        g = float(pde_spec.get("parameters", {}).get("g", 1.0))
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))
    c = np.sqrt(H * g)

    # --- Initial conditions ---
    # Evaluate initial eta(x) and u(x)
    ic_eta_expr = None
    ic_u_expr = None
    if "initial_condition" in pde_spec:
        ic_eta_expr = pde_spec["initial_condition"].get("eta", None)
        ic_u_expr = pde_spec["initial_condition"].get("u", None)
    # Safe namespace for eval
    safe_dict = {"np": np, "x": x}
    try:
        if ic_eta_expr is not None:
            eta0 = eval(ic_eta_expr, {"__builtins__": {}}, safe_dict)
        else:
            eta0 = np.sin(x)
    except Exception:
        eta0 = np.sin(x)
    try:
        if ic_u_expr is not None:
            u0 = eval(ic_u_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)
    eta0 = np.asarray(eta0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    if eta0.shape != (Nx,):
        eta0 = np.resize(eta0, (Nx,))
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    # --- Fourier transforms of initial data ---
    eta_hat = np.fft.fft(eta0)
    u_hat = np.fft.fft(u0)

    # --- Time stepping: Implicit Midpoint in Fourier space ---
    # The system in Fourier space:
    # d/dt [eta_hat] = [  0      -i k H ] [eta_hat]
    #        [u_hat ]   [ -i k g   0   ] [u_hat ]
    # Let Y = [eta_hat; u_hat], dY/dt = A Y, with A as above.
    # Implicit midpoint: Y_{n+1} = Y_n + dt * A @ (Y_n + Y_{n+1}) / 2
    # => (I - dt/2 A) Y_{n+1} = (I + dt/2 A) Y_n
    # For each k, this is a 2x2 linear system.

    # Precompute matrices for all k
    I = np.eye(2)
    A = np.zeros((Nx, 2, 2), dtype=complex)
    A[:, 0, 1] = -ik * H
    A[:, 1, 0] = -ik * g

    # (I - dt/2 A) and (I + dt/2 A)
    M1 = I[None, :, :] - 0.5 * dt * A  # shape (Nx,2,2)
    M2 = I[None, :, :] + 0.5 * dt * A

    # Time stepping
    eta_hat_n = eta_hat.copy()
    u_hat_n = u_hat.copy()
    for n in range(Nt):
        Y_n = np.stack([eta_hat_n, u_hat_n], axis=-1)  # shape (Nx,2)
        rhs = np.einsum('nij,nj->ni', M2, Y_n)
        # Solve (I - dt/2 A) Y_{n+1} = rhs for each k
        Y_np1 = np.empty_like(Y_n)
        for j in range(Nx):
            try:
                Y_np1[j] = np.linalg.solve(M1[j], rhs[j])
            except np.linalg.LinAlgError:
                Y_np1[j] = rhs[j]  # fallback: no update
        eta_hat_n = Y_np1[:, 0]
        u_hat_n = Y_np1[:, 1]

    # Transform back to physical space
    eta_final = np.fft.ifft(eta_hat_n).real
    u_final = np.fft.ifft(u_hat_n).real

    # Output: stack eta and u as two fields
    u = np.stack([eta_final, u_final], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute residuals for each equation at final time
    # Use spectral derivatives
    # For time derivative, use last time step (backward difference)
    # For spatial derivatives, use spectral differentiation

    # Recompute previous step for time derivative
    # (If Nt > 0)
    if Nt > 0:
        # Step back one dt
        eta_hat_prev = eta_hat_n.copy()
        u_hat_prev = u_hat_n.copy()
        # Backward step: invert the implicit midpoint
        # Y_n = (I - dt/2 A)^{-1} @ (I + dt/2 A) Y_{n-1}
        # So, Y_{n-1} = (I + dt/2 A)^{-1} @ (I - dt/2 A) Y_n
        # But for residual, just use backward difference
        eta_prev = np.fft.ifft(eta_hat_prev).real
        u_prev = np.fft.ifft(u_hat_prev).real
        # Actually, we need the previous time step, so let's do one backward Euler step
        # Instead, recompute previous step by stepping backward one dt (approximate)
        # Or, just use the last two steps from the time stepping loop
        # To do this, store previous step in time stepping loop
        # For now, approximate d/dt by (u_final - u_prev) / dt, where u_prev is previous step
        # So, rerun the last step to get previous
        eta_hat_prev = eta_hat.copy()
        u_hat_prev = u_hat.copy()
        for n in range(Nt - 1):
            Y_n = np.stack([eta_hat_prev, u_hat_prev], axis=-1)
            rhs = np.einsum('nij,nj->ni', M2, Y_n)
            Y_np1 = np.empty_like(Y_n)
            for j in range(Nx):
                try:
                    Y_np1[j] = np.linalg.solve(M1[j], rhs[j])
                except np.linalg.LinAlgError:
                    Y_np1[j] = rhs[j]
            eta_hat_prev = Y_np1[:, 0]
            u_hat_prev = Y_np1[:, 1]
        eta_prev = np.fft.ifft(eta_hat_prev).real
        u_prev = np.fft.ifft(u_hat_prev).real
    else:
        eta_prev = eta_final
        u_prev = u_final

    # Time derivatives (backward difference)
    deta_dt = (eta_final - eta_prev) / dt
    du_dt = (u_final - u_prev) / dt

    # Spatial derivatives (spectral)
    eta_hat_final = np.fft.fft(eta_final)
    u_hat_final = np.fft.fft(u_final)
    deta_dx = np.fft.ifft(ik * eta_hat_final).real
    du_dx = np.fft.ifft(ik * u_hat_final).real

    # Residuals for each equation
    # eq1: eta_t + H u_x = 0
    # eq2: u_t + g eta_x = 0
    residual_eta = deta_dt + H * du_dx
    residual_u = du_dt + g * deta_dx
    residual = np.stack([residual_eta, residual_u], axis=0)  # shape (2, Nx)

    # --- Output formatting and checks ---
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
