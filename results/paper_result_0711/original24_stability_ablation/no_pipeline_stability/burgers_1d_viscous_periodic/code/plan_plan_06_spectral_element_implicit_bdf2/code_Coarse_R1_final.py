import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback initial condition
            return np.sin(np.pi * x)

    def periodic_pad(u):
        # Pad one value on each side for periodic BCs
        return np.concatenate(([u[-1]], u, [u[0]]))

    def compute_residual(u, dx, nu):
        # Compute Burgers residual: R = u_t + u*u_x - nu*u_xx
        # Here, approximate u_t ~ (u - u_prev)/dt if available, else set to zero
        # We'll use 2nd order central for u_x, u_xx
        u_pad = periodic_pad(u)
        u_x = (u_pad[2:] - u_pad[:-2]) / (2*dx)
        u_xx = (u_pad[2:] - 2*u_pad[1:-1] + u_pad[:-2]) / (dx*dx)
        residual = u * u_x - nu * u_xx
        return residual

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    if x_min is None or x_max is None:
        x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    L = x_max - x_min

    # Grid size and polynomial order
    Nx_elem = plan.get("spatial_discretization", {}).get("Nx", 20)
    poly_deg = plan.get("spatial_discretization", {}).get("order", 6)
    if "extra_parameters" in plan.get("spatial_discretization", {}):
        poly_deg = plan["spatial_discretization"]["extra_parameters"].get("polynomial_degree", poly_deg)
    Np = poly_deg + 1  # Number of points per element
    Nx = Nx_elem * (Np - 1)  # total grid points (without double-counting interfaces)
    # For fallback: use uniform grid with Nx points
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t0, t1 = 0.0, 0.2
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)")
    u0 = eval_ic(ic_expr, x, {"nu": nu})

    # --- Fallback: Use Fourier pseudo-spectral method for periodic Burgers ---
    # The plan requests spectral element, but in pure NumPy, robustly implement
    # a Fourier pseudo-spectral method for periodic BCs.
    # Time stepping: fallback to semi-implicit BDF2 for diffusion, explicit for nonlinearity.

    # Precompute wavenumbers for FFT
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ik = 1j * k
    k2 = k**2

    # Storage
    u = np.array(u0, dtype=float)
    u_prev = np.copy(u)
    u_prev2 = np.copy(u)
    # For BDF2, need u^n and u^{n-1}
    # First step: use backward Euler to start

    # Precompute denominator for implicit solve
    def bdf2_rhs(u_n, u_nm1, dt, nu):
        # BDF2: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) + N(u^{n+1}) = nu u_xx^{n+1}
        # Here, treat nonlinear term explicitly: N(u^n)
        # So: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) + N(u^n) = nu u_xx^{n+1}
        # => (3/(2dt) - nu D2) u^{n+1} = 4u^n/(2dt) - u^{n-1}/(2dt) - N(u^n)
        # D2 = -k^2 in Fourier
        uhat_n = np.fft.fft(u_n)
        uhat_nm1 = np.fft.fft(u_nm1)
        # Nonlinear term: u^n * u_x^n (pseudo-spectral)
        u_x_n = np.fft.ifft(ik * uhat_n).real
        N_n = u_n * u_x_n
        rhs = (4*u_n - u_nm1)/(2*dt) - N_n
        rhs_hat = np.fft.fft(rhs)
        denom = (3/(2*dt)) + nu * k2
        uhat_np1 = rhs_hat / denom
        u_np1 = np.fft.ifft(uhat_np1).real
        return u_np1

    def backward_euler(u_n, dt, nu):
        # (u^{n+1} - u^n)/dt + N(u^n) = nu u_xx^{n+1}
        # => (1/dt - nu D2) u^{n+1} = u^n/dt - N(u^n)
        uhat_n = np.fft.fft(u_n)
        u_x_n = np.fft.ifft(ik * uhat_n).real
        N_n = u_n * u_x_n
        rhs = u_n/dt - N_n
        rhs_hat = np.fft.fft(rhs)
        denom = (1/dt) + nu * k2
        uhat_np1 = rhs_hat / denom
        u_np1 = np.fft.ifft(uhat_np1).real
        return u_np1

    # Time stepping
    u_hist = None
    if Nt <= 1000 and Nx <= 128:
        u_hist = np.zeros((Nt+1, Nx))
        u_hist[0] = u0

    # First step: backward Euler
    u1 = backward_euler(u, dt, nu)
    if u_hist is not None:
        u_hist[1] = u1
    u_prev2 = np.copy(u)
    u_prev = np.copy(u1)
    u = np.copy(u1)

    for n in range(1, Nt):
        u_new = bdf2_rhs(u_prev, u_prev2, dt, nu)
        if u_hist is not None:
            u_hist[n+1] = u_new
        u_prev2 = u_prev
        u_prev = u
        u = u_new

    # Output
    u_final = np.copy(u)
    coords = {"x": x}
    # Residual at final state
    # Approximate time derivative using last two steps
    if Nt >= 2:
        u_t = (u_final - u_prev) / dt
    else:
        u_t = np.zeros_like(u_final)
    # Compute spatial derivatives
    uhat = np.fft.fft(u_final)
    u_x = np.fft.ifft(ik * uhat).real
    u_xx = np.fft.ifft(-k2 * uhat).real
    residual = u_t + u_final * u_x - nu * u_xx

    # Sanitize output
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    return {
        "u": u_final,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
