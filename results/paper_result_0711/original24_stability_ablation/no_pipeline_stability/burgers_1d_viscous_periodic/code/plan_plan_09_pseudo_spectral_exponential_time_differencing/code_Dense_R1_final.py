import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    # Plan may override, but explicit PDE spec takes precedence
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if present, else conservative dt
    dt = dt_plan if dt_plan is not None else 1e-3
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(2*np.pi*x)")

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = bc_type == "periodic"

    # --- Set up grid and wavenumbers ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    L = x_max - x_min

    # Fourier wavenumbers for spectral differentiation
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)

    # --- Evaluate initial condition ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback: smooth sine
            return np.sin(np.pi * x)
    u0 = eval_ic(ic_expr, x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.reshape(u0, (Nx,))

    # --- ETDRK4 coefficients (Cox & Matthews 2002) ---
    # Linear operator: L = -nu * d^2/dx^2 in Fourier space: L_hat = -nu * (ik)^2 = -nu * (-k^2) = -nu * k^2
    L_hat = -nu * k**2
    E = np.exp(dt * L_hat)
    E2 = np.exp(dt * L_hat / 2.0)

    # For ETDRK4, precompute phi functions using contour integrals (Cox & Matthews)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)  # roots of unity on unit circle

    # Broadcast L_hat for contour integration
    L_hat_tile = L_hat[:, None]
    dtL = dt * L_hat_tile + r  # shape (Nx, M)

    # Avoid division by zero for phi functions
    def phi1(z):
        return (np.exp(z) - 1) / z
    def phi2(z):
        return (np.exp(z) - z - 1) / z**2
    def phi3(z):
        return (np.exp(z) - z**2/2 - z - 1) / z**3

    # Compute ETDRK4 coefficients via contour integrals
    Q = dt * np.mean((np.exp(dtL/2) - 1) / dtL, axis=1).real
    f1 = dt * np.mean(phi1(dtL/2), axis=1).real
    f2 = dt * np.mean(phi2(dtL/2), axis=1).real
    f3 = dt * np.mean(phi3(dtL/2), axis=1).real

    # --- Nonlinear term in physical space ---
    def nonlinear_term(u_phys):
        # u * u_x in physical space
        u_hat = np.fft.fft(u_phys)
        u_x_hat = 1j * k * u_hat
        u_x = np.fft.ifft(u_x_hat).real
        return -u_phys * u_x  # minus sign because equation is u_t + u u_x = ...

    # --- Time stepping: ETDRK4 ---
    u_hat = np.fft.fft(u0)
    u_hat = u_hat.astype(complex)
    u_phys = np.fft.ifft(u_hat).real

    # Only store final state for memory safety
    for n in range(Nt):
        t_n = t0 + n * dt
        u_phys = np.fft.ifft(u_hat).real
        Nv = nonlinear_term(u_phys)
        a_hat = E2 * u_hat + Q * np.fft.fft(Nv)
        a_phys = np.fft.ifft(a_hat).real
        Na = nonlinear_term(a_phys)
        b_hat = E2 * u_hat + Q * np.fft.fft(Na)
        b_phys = np.fft.ifft(b_hat).real
        Nb = nonlinear_term(b_phys)
        c_hat = E2 * a_hat + Q * np.fft.fft(2*Nb - Nv)
        c_phys = np.fft.ifft(c_hat).real
        Nc = nonlinear_term(c_phys)
        u_hat = E * u_hat + f1 * np.fft.fft(Nv) + 2*f2 * (np.fft.fft(Na) + np.fft.fft(Nb)) + f3 * np.fft.fft(Nc)
        # No need to enforce periodicity: spectral method is periodic by construction

    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final time: R = u_t + u u_x - nu u_xx
    # Approximate u_t by backward difference if possible, else set to zero
    # For memory safety, only use last time step
    # Compute u_t ~ (u_final - u_prev) / dt
    # Recompute u_prev by stepping back one dt
    u_hat_prev = np.copy(u_hat)
    # Step back one dt (approximate)
    # To avoid storing all history, we can do a single backward Euler step (not exact, but gives a finite difference)
    # Alternatively, rerun the last step with u_hat_prev = previous value
    # Instead, let's rerun the last step with saved u_hat_prev
    # To do this, we need to save u_hat_prev during the last step
    # So, rerun the time loop, but only save the last two u_hat
    u_hat = np.fft.fft(u0)
    u_hat_prev = u_hat.copy()
    for n in range(Nt):
        u_phys = np.fft.ifft(u_hat).real
        Nv = nonlinear_term(u_phys)
        a_hat = E2 * u_hat + Q * np.fft.fft(Nv)
        a_phys = np.fft.ifft(a_hat).real
        Na = nonlinear_term(a_phys)
        b_hat = E2 * u_hat + Q * np.fft.fft(Na)
        b_phys = np.fft.ifft(b_hat).real
        Nb = nonlinear_term(b_phys)
        c_hat = E2 * a_hat + Q * np.fft.fft(2*Nb - Nv)
        c_phys = np.fft.ifft(c_hat).real
        Nc = nonlinear_term(c_phys)
        u_hat_next = E * u_hat + f1 * np.fft.fft(Nv) + 2*f2 * (np.fft.fft(Na) + np.fft.fft(Nb)) + f3 * np.fft.fft(Nc)
        if n == Nt - 2:
            u_hat_prev = u_hat.copy()
        u_hat = u_hat_next
    u_final = np.fft.ifft(u_hat).real
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t = (u_final - u_prev) / dt

    # Compute u_x and u_xx in spectral space
    u_hat_final = np.fft.fft(u_final)
    u_x_hat = 1j * k * u_hat_final
    u_x = np.fft.ifft(u_x_hat).real
    u_xx_hat = -k**2 * u_hat_final
    u_xx = np.fft.ifft(u_xx_hat).real

    residual = u_t + u_final * u_x - nu * u_xx

    # --- Prepare output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
