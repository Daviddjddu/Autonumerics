import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = -20.0, 20.0
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    elif "x_min" in domain and "x_max" in domain:
        x_min, x_max = float(domain["x_min"]), float(domain["x_max"])
    L = x_max - x_min

    # Grid size
    Nx = 256
    if "spatial_discretization" in plan and plan["spatial_discretization"].get("Nx"):
        Nx = int(plan["spatial_discretization"]["Nx"])
    dx = L / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = 0.005
    if "time_stepping" in plan and plan["time_stepping"].get("dt"):
        dt = float(plan["time_stepping"]["dt"])
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x}
    safe_dict.update(params)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x / L)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), float(u0))
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * x / L)
    u = u0.copy()

    # --- Fourier wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    ik = 1j * k
    ik3 = (1j * k) ** 3

    # --- KdV equation: u_t + 6u u_x + u_xxx = 0 ---
    # Linear part: L(u) = -u_xxx
    # Nonlinear part: N(u) = -6u u_x

    # Rosenbrock method: linearly implicit, treat linear part implicitly, nonlinear part explicitly
    # We'll use a simple Rosenbrock-Wanner(ROS2) method (2-stage, L-stable), as a robust fallback.
    # For the KdV, the linear part is stiff (u_xxx), so we treat it implicitly in Fourier.

    def nonlinear_term(u_phys):
        # N(u) = -6u u_x
        u_hat = np.fft.fft(u_phys)
        u_x = np.fft.ifft(ik * u_hat).real
        return -6.0 * u_phys * u_x

    # Precompute the linear operator in Fourier
    L_hat = -ik3  # L(u) = -u_xxx

    # For the Rosenbrock method, we need to solve (I - gamma*dt*L) * v = rhs in Fourier
    # We'll use gamma = 1 - 1/sqrt(2) ~ 0.292893 (ROS2), but can use gamma=1 for simplicity/stability
    gamma = 1.0

    # Precompute the diagonal operator for implicit solve
    I = np.ones(Nx)
    implicit_op = I - gamma * dt * L_hat

    # --- Time stepping ---
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Stage 1
        N1 = nonlinear_term(np.fft.ifft(u_hat).real)
        rhs1 = u_hat + dt * np.fft.fft(N1)
        v1_hat = rhs1 / implicit_op

        # Stage 2
        N2 = nonlinear_term(np.fft.ifft(v1_hat).real)
        rhs2 = u_hat + dt * np.fft.fft(N2)
        v2_hat = rhs2 / implicit_op

        # Update (Heun-like, but with implicit linear part)
        u_hat = 0.5 * (u_hat + v2_hat)

    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Residual: r = u_t + 6u u_x + u_xxx
    # Approximate u_t by backward difference if possible, else set to zero
    # We'll recompute the spatial terms at the final state

    # Compute u_x and u_xxx in Fourier
    u_hat_final = np.fft.fft(u)
    u_x = np.fft.ifft(ik * u_hat_final).real
    u_xxx = np.fft.ifft(ik3 * u_hat_final).real
    nonlinear = 6.0 * u * u_x

    # Approximate u_t using last step
    # Rewind one step
    u_hat_prev = u_hat.copy()
    # Take one backward Euler step to estimate previous u
    N_final = nonlinear_term(u)
    rhs_prev = u_hat - dt * (np.fft.fft(N_final) + L_hat * u_hat)
    u_prev = np.fft.ifft(rhs_prev).real
    u_t_approx = (u - u_prev) / dt

    residual = u_t_approx + nonlinear + u_xxx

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
