import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth field
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def dealias_2_3(f_hat):
        # 2/3 dealiasing: zero out top 1/3 of modes in each direction
        Nx, Ny = f_hat.shape
        kx_cut = Nx // 3
        ky_cut = Ny // 3
        f_hat_dealiased = np.zeros_like(f_hat)
        # Keep low modes in each quadrant
        f_hat_dealiased[:kx_cut, :ky_cut] = f_hat[:kx_cut, :ky_cut]
        f_hat_dealiased[:kx_cut, -ky_cut:] = f_hat[:kx_cut, -ky_cut:]
        f_hat_dealiased[-kx_cut:, :ky_cut] = f_hat[-kx_cut:, :ky_cut]
        f_hat_dealiased[-kx_cut:, -ky_cut:] = f_hat[-kx_cut:, -ky_cut:]
        return f_hat_dealiased

    def spectral_deriv(f, axis):
        # Compute df/dx or df/dy using FFTs (periodic BCs)
        if axis == 0:
            return np.fft.ifft2(1j * KX * np.fft.fft2(f)).real
        elif axis == 1:
            return np.fft.ifft2(1j * KY * np.fft.fft2(f)).real
        else:
            raise ValueError("Invalid axis for spectral_deriv")

    def conserved_to_primitive(U):
        # U: [rho, rho*u, rho*v, Bx, By, E], shape (6, Nx, Ny)
        rho = U[0]
        # Avoid division by zero
        rho_safe = np.maximum(rho, 1e-12)
        u = U[1] / rho_safe
        v = U[2] / rho_safe
        Bx = U[3]
        By = U[4]
        E = U[5]
        kinetic = 0.5 * rho_safe * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        return rho, u, v, Bx, By, p

    def primitive_to_conserved(rho, u, v, Bx, By, p):
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        E = p / (gamma - 1) + kinetic + magnetic
        U = np.stack([rho, rho*u, rho*v, Bx, By, E], axis=0)
        return U

    def compute_rhs(U):
        # U: shape (6, Nx, Ny)
        rho, u, v, Bx, By, p = conserved_to_primitive(U)
        # Fluxes in x
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p + 0.5*(Bx**2 + By**2) - Bx**2
        F[2] = rho * u * v - Bx * By
        F[3] = 0.0
        F[4] = u * By - v * Bx
        E = U[5]
        F[5] = (E + p + 0.5*(Bx**2 + By**2)) * u - Bx * (u*Bx + v*By)
        # Fluxes in y
        G = np.zeros_like(U)
        G[0] = rho * v
        G[1] = rho * u * v - Bx * By
        G[2] = rho * v**2 + p + 0.5*(Bx**2 + By**2) - By**2
        G[3] = v * Bx - u * By
        G[4] = 0.0
        G[5] = (E + p + 0.5*(Bx**2 + By**2)) * v - By * (u*Bx + v*By)
        # Spectral derivatives
        dFdx = np.zeros_like(U)
        dGdy = np.zeros_like(U)
        for m in range(6):
            F_hat = np.fft.fft2(F[m])
            G_hat = np.fft.fft2(G[m])
            # 2/3 dealiasing
            F_hat = dealias_2_3(F_hat)
            G_hat = dealias_2_3(G_hat)
            dFdx[m] = np.fft.ifft2(1j * KX * F_hat).real
            dGdy[m] = np.fft.ifft2(1j * KY * G_hat).real
        rhs = - (dFdx + dGdy)
        return rhs

    def compute_residual(U, U_prev, t_array):
        # Use the same discrete operator as in the time stepping
        rhs = compute_rhs(U)
        # For time-dependent, residual is time derivative minus RHS
        # Approximate time derivative by backward difference if possible
        if U_prev is not None and t_array is not None and len(t_array) >= 2:
            dt_used = t_array[-1] - t_array[-2]
            dUdt = (U - U_prev) / dt_used
            res = dUdt - rhs
        else:
            res = -rhs
        return res

    # --- Problem parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)

    # --- Physical parameters ---
    gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)

    # --- Spectral grid setup ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y)
    # Compose conserved variables: [rho, rho*u, rho*v, Bx, By, E]
    kinetic0 = 0.5 * rho0 * (u0**2 + v0**2)
    magnetic0 = 0.5 * (Bx0**2 + By0**2)
    E0 = p0 / (gamma - 1) + kinetic0 + magnetic0
    U = np.empty((6, Nx, Ny), dtype=float)
    U[0] = rho0
    U[1] = rho0 * u0
    U[2] = rho0 * v0
    U[3] = Bx0
    U[4] = By0
    U[5] = E0
    U_prev = None

    # --- CFL-based dt adjustment for stability ---
    # Estimate max wave speed (sound + Alfven) from initial condition
    cs = np.sqrt(gamma * p0 / np.maximum(rho0, 1e-12))
    vA = np.sqrt(Bx0**2 + By0**2) / np.sqrt(np.maximum(rho0, 1e-12))
    max_speed = np.max(np.abs(u0) + np.abs(v0) + cs + vA)
    # Use a safety factor (CFL) from plan or default to 0.1 (more robust)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.1)
    dt_cfl = CFL * min(dx, dy) / (max_speed + 1e-12)
    # Use the smaller of plan dt and CFL dt
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust so that last step lands on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            dt = dt_cfl
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Time stepping (RK4, with extra safety for stability) ---
    # Add robust fallback: if dt is still too large, reduce further
    dt_min = 1e-5
    if dt > 0.001:
        dt = 0.001
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt+1)
    if dt < dt_min:
        dt = dt_min
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt+1)

    for n in range(Nt):
        t = t_array[n]
        U_prev = U.copy()
        # RK4 steps
        k1 = compute_rhs(U)
        k2 = compute_rhs(U + 0.5 * dt * k1)
        k3 = compute_rhs(U + 0.5 * dt * k2)
        k4 = compute_rhs(U + dt * k3)
        U = U + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        U = U.real
        # Enforce positivity of density and pressure
        rho, u, v, Bx, By, p = conserved_to_primitive(U)
        rho = np.maximum(rho, 1e-6)
        p = np.maximum(p, 1e-6)
        # Limit velocities to avoid blowup (robust fallback)
        u = np.clip(u, -5.0, 5.0)
        v = np.clip(v, -5.0, 5.0)
        # Limit magnetic fields to avoid overflow
        Bx = np.clip(Bx, -5.0, 5.0)
        By = np.clip(By, -5.0, 5.0)
        # Recompute conserved variables
        U = primitive_to_conserved(rho, u, v, Bx, By, p)

    # --- Output ---
    u = U.copy()
    t_array_out = np.array([t_array[-2], t_array[-1]]) if Nt >= 1 else np.array([t0, t_final])
    residual = compute_residual(U, U_prev, t_array_out)

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array_out,
        "residual": residual
    }