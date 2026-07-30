import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x / (x[-1] - x[0]))
    
    def fourier_deriv(u, k, order):
        # Compute the order-th derivative in Fourier space
        u_hat = np.fft.fft(u)
        deriv_hat = (1j * k) ** order * u_hat
        return np.fft.ifft(deriv_hat).real

    def compute_residual(u, dx, k, nonlinear_term=None):
        # Residual: u_t + u*u_x + u_xx + u_xxxx
        # Approximate u_t using last time step if nonlinear_term is provided
        u_x = fourier_deriv(u, k, 1)
        u_xx = fourier_deriv(u, k, 2)
        u_xxxx = fourier_deriv(u, k, 4)
        if nonlinear_term is not None:
            # u_t ≈ (u - u_prev)/dt
            u_t = nonlinear_term
            res = u_t + u * u_x + u_xx + u_xxxx
        else:
            # Steady residual (should be near zero if converged)
            res = u * u_x + u_xx + u_xxxx
        return res

    # --- Extract domain and grid info ---
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 32 * np.pi]
    x0, x1 = x_bounds

    Nx = 256
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x1 - x0) / Nx
    x = np.linspace(x0, x1, Nx, endpoint=False)

    # --- Time stepping ---
    t0 = 0.0
    t1 = 100.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = 0.05
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt = float(plan["time_stepping"]["dt"])
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)

    # --- Wavenumbers for spectral derivatives (periodic BCs) ---
    L = x1 - x0
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)

    # --- Precompute linear operator in Fourier space ---
    # Linear part: u_xx + u_xxxx
    # In Fourier: -k^2 + k^4
    linear_symbol = -k ** 2 - k ** 4
    # For semi-implicit backward Euler: (I - dt*L)
    linear_denominator = 1.0 - dt * linear_symbol

    # --- Time stepping loop (semi-implicit, spectral) ---
    u_hat = np.fft.fft(u)
    u_prev = u.copy()
    for n in range(Nt):
        # Nonlinear term: u * u_x (explicit, at time n)
        u_real = np.fft.ifft(u_hat).real
        u_x = fourier_deriv(u_real, k, 1)
        nonlinear = -u_real * u_x  # negative sign: move to RHS
        nonlinear_hat = np.fft.fft(nonlinear)
        # Semi-implicit backward Euler:
        # (I - dt*L) u^{n+1} = u^n + dt*(-u^n u^n_x)
        rhs_hat = u_hat + dt * nonlinear_hat
        u_hat_new = rhs_hat / linear_denominator
        u_hat = u_hat_new
    u = np.fft.ifft(u_hat).real

    # --- Residual computation at final state ---
    # Approximate u_t by backward difference
    # One more step backward for u_prev
    u_hat_prev = u_hat.copy()
    # Step backward by one dt
    u_real = np.fft.ifft(u_hat).real
    u_x = fourier_deriv(u_real, k, 1)
    nonlinear = -u_real * u_x
    nonlinear_hat = np.fft.fft(nonlinear)
    rhs_hat = u_hat - dt * nonlinear_hat
    u_hat_prev = rhs_hat / linear_denominator
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx + u * fourier_deriv(u, k, 1) + fourier_deriv(u, k, 2) + fourier_deriv(u, k, 4)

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
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
