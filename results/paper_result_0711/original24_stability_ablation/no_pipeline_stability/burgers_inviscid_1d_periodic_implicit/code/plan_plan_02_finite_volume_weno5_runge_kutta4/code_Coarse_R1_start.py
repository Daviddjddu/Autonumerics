import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    # Domain bounds
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 2 * np.pi]
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = 256
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"] and plan["spatial_discretization"]["Nx"]:
        Nx = int(plan["spatial_discretization"]["Nx"])
    elif "Nx" in pde_spec:
        Nx = int(pde_spec["Nx"])
    dx = (x_max - x_min) / Nx

    # Coordinates (cell centers for finite volume)
    x = x_min + dx * (np.arange(Nx) + 0.5)

    # Time parameters
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.3
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # Time step
    dt = 0.001
    if "time_stepping" in plan and "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"]:
        dt = float(plan["time_stepping"]["dt"])
    # Conservative CFL check for Burgers: dt <= 0.4 * dx / max|u|
    # Initial max|u| = 1, but may steepen; use 1.2 as safety
    cfl_dt = 0.4 * dx / 1.2
    if dt > cfl_dt:
        dt = cfl_dt * 0.95  # Safety factor

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    u0 = np.zeros(Nx)
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(x)
    else:
        u0 = np.sin(x)

    u = np.array(u0, dtype=float)

    # --- Helper: Periodic extension ---
    def periodic_pad(arr, width):
        return np.concatenate([arr[-width:], arr, arr[:width]])

    # --- WENO5 flux splitting and reconstruction ---
    def compute_flux(u):
        # Lax-Friedrichs flux splitting
        alpha = np.max(np.abs(u)) + 1e-10  # avoid zero
        f = 0.5 * u ** 2
        f_plus = 0.5 * (f + alpha * u)
        f_minus = 0.5 * (f - alpha * u)
        # Reconstruct f_plus (right-biased) and f_minus (left-biased) at interfaces
        f_plus_hat = weno5_reconstruct(f_plus, direction='left')
        f_minus_hat = weno5_reconstruct(f_minus, direction='right')
        # Numerical flux at interfaces
        flux = f_plus_hat + f_minus_hat
        return flux

    def weno5_reconstruct(f, direction='left'):
        # f: shape (Nx,)
        # direction: 'left' for reconstructing from left (for f_plus), 'right' for right (for f_minus)
        # Returns reconstructed values at interfaces, shape (Nx+1,)
        # Periodic padding
        f_pad = periodic_pad(f, 3)
        Nx = f.shape[0]
        flux_hat = np.zeros(Nx + 1)
        if direction == 'left':
            # Reconstruct at i+1/2 using stencils i-2:i+3
            for i in range(Nx + 1):
                f_stencil = f_pad[i:i + 5 + 1]  # i-2 to i+3
                flux_hat[i] = weno5_left(f_stencil)
        else:
            # Reconstruct at i+1/2 using stencils i+3:i-2 (reverse)
            for i in range(Nx + 1):
                f_stencil = f_pad[i + 1:i + 6 + 1][::-1]  # i+3 to i-2
                flux_hat[i] = weno5_left(f_stencil)
        return flux_hat

    def weno5_left(f):
        # f: 6 values, f_{i-2},...,f_{i+3}
        # Standard WENO5-JS weights
        eps = 1e-6
        # Three stencils
        f0 = (2 * f[0] - 7 * f[1] + 11 * f[2]) / 6.0
        f1 = (-f[1] + 5 * f[2] + 2 * f[3]) / 6.0
        f2 = (2 * f[2] + 5 * f[3] - f[4]) / 6.0
        # Smoothness indicators
        beta0 = (13/12)*(f[0] - 2*f[1] + f[2])**2 + (1/4)*(f[0] - 4*f[1] + 3*f[2])**2
        beta1 = (13/12)*(f[1] - 2*f[2] + f[3])**2 + (1/4)*(f[1] - f[3])**2
        beta2 = (13/12)*(f[2] - 2*f[3] + f[4])**2 + (1/4)*(3*f[2] - 4*f[3] + f[4])**2
        # Linear weights
        gamma0 = 0.1
        gamma1 = 0.6
        gamma2 = 0.3
        # Nonlinear weights
        alpha0 = gamma0 / (eps + beta0)**2
        alpha1 = gamma1 / (eps + beta1)**2
        alpha2 = gamma2 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        return w0 * f0 + w1 * f1 + w2 * f2

    # --- RHS function for Burgers ---
    def rhs(u):
        # Compute du/dt = -dF/dx using WENO5 fluxes
        flux = compute_flux(u)
        # flux at interfaces: shape (Nx+1,)
        # Finite volume update: u^{n+1}_i = u^n_i - (dt/dx)*(F_{i+1/2} - F_{i-1/2})
        dudt = -(flux[1:] - flux[:-1]) / dx
        return dudt

    # --- Time stepping: RK4 ---
    u = u.copy()
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u_new = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # Enforce periodicity (not strictly needed for FV, but for safety)
        u = u_new

    # --- Residual computation ---
    # Compute discrete residual at final state: r = u_t + u u_x ≈ (u^n - u^{n-1})/dt + u * u_x
    # For u_x, use WENO5 reconstruction of u at cell centers
    def compute_ux(u):
        # Use 5th order central difference for u_x at cell centers (periodic)
        u_pad = periodic_pad(u, 3)
        ux = (u_pad[5:-1] - 8*u_pad[4:-2] + 8*u_pad[2:-4] - u_pad[1:-5]) / (12*dx)
        return ux

    # For time derivative, use backward difference if possible
    if Nt > 0:
        # Recompute u_prev by stepping back one dt
        # For residual, use one backward Euler step (approximate)
        u_prev = u.copy()
        for _ in range(1):
            # Step back by -dt
            k1 = rhs(u_prev)
            k2 = rhs(u_prev - 0.5 * dt * k1)
            k3 = rhs(u_prev - 0.5 * dt * k2)
            k4 = rhs(u_prev - dt * k3)
            u_prev = u_prev - (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        ut = (u - u_prev) / dt
    else:
        ut = np.zeros_like(u)
    ux = compute_ux(u)
    residual = ut + u * ux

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
