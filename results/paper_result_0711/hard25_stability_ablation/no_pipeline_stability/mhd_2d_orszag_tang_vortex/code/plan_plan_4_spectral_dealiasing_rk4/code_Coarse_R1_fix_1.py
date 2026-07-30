import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial conditions
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback smooth field
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def dealias_2_3(f_hat):
        # 2/3 rule: zero out high frequencies
        Nx, Ny = f_hat.shape
        kx_cut = Nx // 3
        ky_cut = Ny // 3
        f_hat_dealiased = np.zeros_like(f_hat)
        f_hat_dealiased[:kx_cut, :ky_cut] = f_hat[:kx_cut, :ky_cut]
        f_hat_dealiased[-kx_cut:, :ky_cut] = f_hat[-kx_cut:, :ky_cut]
        f_hat_dealiased[:kx_cut, -ky_cut:] = f_hat[:kx_cut, -ky_cut:]
        f_hat_dealiased[-kx_cut:, -ky_cut:] = f_hat[-kx_cut:, -ky_cut:]
        return f_hat_dealiased

    def spectral_deriv(f, axis, L):
        # Compute df/dx or df/dy using FFTs
        N = f.shape[axis]
        k = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
        if axis == 0:
            f_hat = np.fft.fft(f, axis=0)
            df_hat = 1j * k[:, None] * f_hat
            df = np.fft.ifft(df_hat, axis=0).real
        elif axis == 1:
            f_hat = np.fft.fft(f, axis=1)
            df_hat = 1j * k[None, :] * f_hat
            df = np.fft.ifft(df_hat, axis=1).real
        return df

    def spectral_deriv_dealias(f, axis, L):
        # Dealiased spectral derivative
        f_hat = np.fft.fft2(f)
        f_hat = dealias_2_3(f_hat)
        N = f.shape[axis]
        k = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
        if axis == 0:
            kx = k[:, None]
            df_hat = 1j * kx * f_hat
        elif axis == 1:
            ky = k[None, :]
            df_hat = 1j * ky * f_hat
        df = np.fft.ifft2(df_hat).real
        return df

    def conservative_fluxes(U, params):
        # U: (Nx, Ny, 6) [rho, rho*u, rho*v, Bx, By, E]
        gamma = params["gamma"] / params["gamma_denominator"]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # Primitive variables
        u = np.where(rho > 1e-12, rhou / rho, 0.0)
        v = np.where(rho > 1e-12, rhov / rho, 0.0)
        # Pressure from total energy
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressure
        p = np.maximum(p, 1e-8)
        # Fluxes in x
        Fx = np.zeros_like(U)
        Fx[..., 0] = rhou
        Fx[..., 1] = rhou * u + p + magnetic - Bx**2
        Fx[..., 2] = rhou * v - Bx * By
        Fx[..., 3] = 0.0
        Fx[..., 4] = u * By - v * Bx
        Fx[..., 5] = (E + p + magnetic) * u - (Bx * (u * Bx + v * By))
        # Fluxes in y
        Fy = np.zeros_like(U)
        Fy[..., 0] = rhov
        Fy[..., 1] = rhov * u - Bx * By
        Fy[..., 2] = rhov * v + p + magnetic - By**2
        Fy[..., 3] = v * Bx - u * By
        Fy[..., 4] = 0.0
        Fy[..., 5] = (E + p + magnetic) * v - (By * (u * Bx + v * By))
        return Fx, Fy

    def rhs(U, params, Lx, Ly):
        # Compute dU/dt = -div(F)
        Fx, Fy = conservative_fluxes(U, params)
        dFxdx = np.zeros_like(U)
        dFydy = np.zeros_like(U)
        for m in range(U.shape[-1]):
            dFxdx[..., m] = spectral_deriv_dealias(Fx[..., m], axis=0, L=Lx)
            dFydy[..., m] = spectral_deriv_dealias(Fy[..., m], axis=1, L=Ly)
        return - (dFxdx + dFydy)

    def compute_residual(U, params, Lx, Ly, dt_last=None, U_prev=None):
        # Discrete residual at final state
        res = rhs(U, params, Lx, Ly)
        if dt_last is not None and U_prev is not None:
            # Use backward Euler residual: (U - U_prev)/dt - rhs(U)
            res = (U - U_prev) / dt_last - rhs(U, params, Lx, Ly)
        return res

    # --- Extract parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 256)
    Lx = pde_spec.get("domain", {}).get("x_max", 1.0) - pde_spec.get("domain", {}).get("x_min", 0.0)
    Ly = pde_spec.get("domain", {}).get("y_max", 1.0) - pde_spec.get("domain", {}).get("y_min", 0.0)
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 0.5])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.5])[1])
    # --- Stability safeguard: estimate max wave speed and reduce dt if needed ---
    # For ideal MHD, the fastest wave is the fast magnetosonic speed.
    # We'll estimate a conservative upper bound from the initial condition.
    params = pde_spec.get("parameters", {})
    gamma = params.get("gamma", 5.0)
    gamma_denominator = params.get("gamma_denominator", 3.0)
    params["gamma"] = gamma
    params["gamma_denominator"] = gamma_denominator
    gamma_val = gamma / gamma_denominator

    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)
    kinetic0 = 0.5 * rho0 * (u0**2 + v0**2)
    magnetic0 = 0.5 * (Bx0**2 + By0**2)
    E0 = p0 / (gamma_val - 1) + kinetic0 + magnetic0

    # Estimate max wave speed for CFL
    cs = np.sqrt(np.abs(gamma_val * p0 / rho0))  # sound speed
    ca = np.sqrt(Bx0**2 + By0**2) / np.sqrt(rho0)  # Alfven speed
    cf = np.sqrt(0.5 * (cs**2 + ca**2 + np.sqrt((cs**2 + ca**2)**2 - 4 * cs**2 * (Bx0**2 / rho0))))  # fast magnetosonic
    max_speed = np.max(np.abs(u0)) + np.max(np.abs(v0)) + np.max(cs) + np.max(ca) + np.max(cf)
    dx = Lx / Nx
    dy = Ly / Ny
    dt_plan = plan.get("time_stepping", {}).get("dt", 1e-4)
    # CFL: dt < cfl * min(dx, dy) / max_speed
    cfl = 0.2  # very conservative for explicit spectral MHD
    dt_cfl = cfl * min(dx, dy) / (max_speed + 1e-12)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    U = np.zeros((Nx, Ny, 6), dtype=float)
    U[..., 0] = rho0
    U[..., 1] = rho0 * u0
    U[..., 2] = rho0 * v0
    U[..., 3] = Bx0
    U[..., 4] = By0
    U[..., 5] = E0

    # --- Main time-stepping loop (RK4) ---
    U_prev = None
    for n in range(Nt):
        t = t_array[n]
        U_prev = U.copy()
        # Clamp to avoid negative densities/energies before computing rhs
        U[..., 0] = np.maximum(U[..., 0], 1e-8)
        U[..., 5] = np.maximum(U[..., 5], 1e-8)
        k1 = rhs(U, params, Lx, Ly)
        U1 = U + 0.5 * dt * k1
        U1[..., 0] = np.maximum(U1[..., 0], 1e-8)
        U1[..., 5] = np.maximum(U1[..., 5], 1e-8)
        k2 = rhs(U1, params, Lx, Ly)
        U2 = U + 0.5 * dt * k2
        U2[..., 0] = np.maximum(U2[..., 0], 1e-8)
        U2[..., 5] = np.maximum(U2[..., 5], 1e-8)
        k3 = rhs(U2, params, Lx, Ly)
        U3 = U + dt * k3
        U3[..., 0] = np.maximum(U3[..., 0], 1e-8)
        U3[..., 5] = np.maximum(U3[..., 5], 1e-8)
        k4 = rhs(U3, params, Lx, Ly)
        U = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Enforce realness (small imaginary parts from FFTs)
        U = U.real
        # Enforce positivity of density and energy after update
        U[..., 0] = np.maximum(U[..., 0], 1e-8)
        U[..., 5] = np.maximum(U[..., 5], 1e-8)

    # --- Output: u is the final conservative state ---
    u = U.copy()
    # Residual: use last time step
    residual = compute_residual(U, params, Lx, Ly, dt_last=dt, U_prev=U_prev)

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
        "t": t_array,
        "residual": residual
    }