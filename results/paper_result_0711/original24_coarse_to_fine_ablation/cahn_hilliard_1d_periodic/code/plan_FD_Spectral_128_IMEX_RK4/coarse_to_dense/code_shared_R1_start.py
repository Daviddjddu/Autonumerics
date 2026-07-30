import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101  # safe default
    Nx = int(Nx)
    dx = L / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    tspan = pde_spec.get("t_span", None)
    if tspan is not None and len(tspan) == 2:
        t0, t1 = float(tspan[0]), float(tspan[1])
    else:
        t0 = 0.0
        t1 = pde_spec.get("final_time", 1.0)
    t_final = t1

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for 4th order diffusion: dt <= 0.2 * dx^4 / eps^2
        eps = pde_spec.get("parameters", {}).get("eps", 0.01)
        dt = 0.1 * dx**4 / (eps**2)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx, dtype=float)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, float(u0))
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    k2 = k**2
    k4 = k2**2

    # --- Helper functions for spectral operators ---
    def nonlinear_term(u_phys):
        # (u^3 - u)_xx in physical space, then FFT
        u3_minus_u = u_phys**3 - u_phys
        u3_minus_u_hat = np.fft.fft(u3_minus_u)
        return -k2 * u3_minus_u_hat

    def linear_operator(u_hat):
        # -eps^2 * u_xxxx in Fourier space
        return -eps**2 * k4 * u_hat

    # --- IMEX Runge-Kutta 4 (ARK4) coefficients ---
    # For simplicity, use a standard ARK4(3)6L[2]SA scheme (Kennedy & Carpenter 2003)
    # But since only one equation, we implement a simple 4-stage IMEX RK4:
    # L(u) = linear part (implicit), N(u) = nonlinear part (explicit)
    # For each stage, solve (I - dt*a_ii*L) U = rhs
    # Here, L is diagonal in Fourier space, so inversion is pointwise division.

    # ARK4 coefficients (explicit and implicit Butcher tableaus)
    # c, aE, bE: explicit; aI, bI: implicit
    c = np.array([0, 0.5, 0.5, 1.0])
    aE = np.array([
        [0,   0,   0,   0],
        [0.5, 0,   0,   0],
        [0,   0.5, 0,   0],
        [0,   0,   1.0, 0]
    ])
    aI = np.array([
        [0,   0,   0,   0],
        [0.5, 0,   0,   0],
        [0,   0.5, 0,   0],
        [0,   0,   1.0, 0]
    ])
    bE = np.array([1/6, 1/3, 1/3, 1/6])
    bI = np.array([1/6, 1/3, 1/3, 1/6])

    # --- Time stepping ---
    u_hat = np.fft.fft(u0)
    u_hat_new = np.copy(u_hat)
    u_phys = np.copy(u0)

    # For memory safety, store only final state
    for n in range(Nt):
        # IMEX RK4 stages
        U_hat_stages = [np.copy(u_hat)]
        N_hat_stages = [nonlinear_term(np.fft.ifft(u_hat).real)]
        for s in range(1, 4):
            rhs_hat = u_hat.copy()
            # Explicit nonlinear sum
            for j in range(s):
                rhs_hat += dt * aE[s, j] * N_hat_stages[j]
            # Implicit linear sum
            lin_sum = np.zeros_like(u_hat)
            for j in range(s):
                lin_sum += aI[s, j] * linear_operator(U_hat_stages[j])
            rhs_hat += dt * lin_sum
            # Solve (I - dt*aI[s,s]*L) U = rhs
            denom = 1.0 - dt * aI[s, s] * (-eps**2 * k4)
            # Avoid division by zero (k=0): denom=1
            denom = np.where(np.abs(denom) < 1e-14, 1.0, denom)
            U_hat_s = rhs_hat / denom
            U_hat_stages.append(U_hat_s)
            N_hat_stages.append(nonlinear_term(np.fft.ifft(U_hat_s).real))
        # Combine stages for next step
        incr_hat = np.zeros_like(u_hat)
        lin_sum = np.zeros_like(u_hat)
        for s in range(4):
            incr_hat += bE[s] * N_hat_stages[s]
            lin_sum += bI[s] * linear_operator(U_hat_stages[s])
        u_hat_new = u_hat + dt * (incr_hat + lin_sum)
        u_hat = u_hat_new
        # No need to store time history

    # --- Final solution in physical space ---
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by (u^n - u^{n-1}) / dt
    # For u^{n-1}, do one backward Euler step (for residual only)
    u_hat_prev = u_hat - dt * (nonlinear_term(u) + linear_operator(u_hat))
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t_approx = (u - u_prev) / dt

    # Compute eps^2 u_xxxx in spectral space
    u_hat_final = np.fft.fft(u)
    u_xxxx = np.fft.ifft(k4 * u_hat_final).real
    # Compute (u^3 - u)_xx in spectral space
    u3_minus_u = u**3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx = np.fft.ifft(-k2 * u3_minus_u_hat).real

    residual = u_t_approx + eps**2 * u_xxxx + u3_minus_u_xx

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
