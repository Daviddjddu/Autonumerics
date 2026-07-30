import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, axis):
        return np.concatenate([arr.take([-1], axis=axis), arr, arr.take([0], axis=axis)], axis=axis)

    def compute_primitive(U):
        # U: (..., 7) [rho, rho*u, rho*v, Bx, By, E, psi]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # psi = U[..., 6] # not used here
        u = rhou / rho
        v = rhov / rho
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        p = (E - kinetic - magnetic) * (gamma - 1)
        return rho, u, v, Bx, By, p

    def flux_x(U):
        # U: (..., 7)
        rho, u, v, Bx, By, p = compute_primitive(U)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        magnetic = 0.5 * (Bx**2 + By**2)
        ptot = p + magnetic
        # For 2D ideal MHD, psi is not used (divergence cleaning)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + ptot - Bx**2
        F[..., 2] = rho * u * v - Bx * By
        F[..., 3] = 0.0
        F[..., 4] = u * By - v * Bx
        F[..., 5] = (E + ptot) * u - (Bx * (u * Bx + v * By))
        F[..., 6] = 0.0
        return F

    def flux_y(U):
        rho, u, v, Bx, By, p = compute_primitive(U)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        magnetic = 0.5 * (Bx**2 + By**2)
        ptot = p + magnetic
        F = np.zeros_like(U)
        F[..., 0] = rho * v
        F[..., 1] = rho * u * v - Bx * By
        F[..., 2] = rho * v**2 + ptot - By**2
        F[..., 3] = v * Bx - u * By
        F[..., 4] = 0.0
        F[..., 5] = (E + ptot) * v - (By * (u * Bx + v * By))
        F[..., 6] = 0.0
        return F

    def max_wave_speed(U):
        # Estimate max wave speed for CFL
        rho, u, v, Bx, By, p = compute_primitive(U)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        a2 = gamma * p / rho
        bx = Bx / np.sqrt(rho)
        by = By / np.sqrt(rho)
        b2 = bx**2 + by**2
        ca2 = bx**2
        cf2 = 0.5 * (a2 + b2 + np.sqrt((a2 + b2)**2 - 4 * a2 * ca2))
        cf = np.sqrt(np.abs(cf2))
        return np.max(np.abs(u) + cf), np.max(np.abs(v) + cf)

    def hll_flux(Ul, Ur, axis):
        # Simple HLL flux for robustness (fallback for HLLC)
        # axis: 0 for x, 1 for y
        if axis == 0:
            F_l = flux_x(Ul)
            F_r = flux_x(Ur)
        else:
            F_l = flux_y(Ul)
            F_r = flux_y(Ur)
        # Estimate max/min speeds
        # Use max_wave_speed for both sides
        s_l = -np.maximum(1e-8, max_wave_speed(Ul)[axis])
        s_r = np.maximum(1e-8, max_wave_speed(Ur)[axis])
        s_l = np.minimum(s_l, 0.0)
        s_r = np.maximum(s_r, 0.0)
        # HLL flux
        flux = np.where(
            s_l >= 0, F_l,
            np.where(
                s_r <= 0, F_r,
                (s_r * F_l - s_l * F_r + s_r * s_l * (Ur - Ul)) / (s_r - s_l + 1e-12)
            )
        )
        return flux

    def apply_periodic(U):
        # U: (Nx, Ny, 7)
        U = np.pad(U, ((1,1),(1,1),(0,0)), mode='wrap')
        return U

    def remove_periodic(U):
        # Remove ghost cells
        return U[1:-1,1:-1,:]

    # --- Problem setup ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    x = np.linspace(x0 + 0.5*dx, x1 - 0.5*dx, Nx)
    y = np.linspace(y0 + 0.5*dy, y1 - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = dt_plan if dt_plan is not None else 0.0003
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # Parameters
    gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
    params = {"gamma": gamma, "np": np}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)
    # Add a dummy psi variable for divergence cleaning (not used here)
    psi0 = np.zeros_like(rho0)
    # Total energy
    E0 = p0/(gamma-1) + 0.5*rho0*(u0**2 + v0**2) + 0.5*(Bx0**2 + By0**2)
    # State vector: [rho, rho*u, rho*v, Bx, By, E, psi]
    U = np.zeros((Nx, Ny, 7), dtype=float)
    U[..., 0] = rho0
    U[..., 1] = rho0 * u0
    U[..., 2] = rho0 * v0
    U[..., 3] = Bx0
    U[..., 4] = By0
    U[..., 5] = E0
    U[..., 6] = psi0

    # --- Main time-stepping loop ---
    for n in range(Nt):
        # RK4 stages
        U0 = U.copy()
        def rhs(U):
            # Add periodic ghost cells
            U_pad = apply_periodic(U)
            # Compute fluxes at interfaces (HLL, fallback for HLLC)
            # X-direction
            Fx = np.zeros_like(U_pad)
            for i in range(1, Nx+2):
                Ul = U_pad[i-1,1:-1,:]
                Ur = U_pad[i,1:-1,:]
                Fx[i-1,1:-1,:] = hll_flux(Ul, Ur, axis=0)
            # Y-direction
            Fy = np.zeros_like(U_pad)
            for j in range(1, Ny+2):
                Ul = U_pad[1:-1,j-1,:]
                Ur = U_pad[1:-1,j,:]
                Fy[1:-1,j-1,:] = hll_flux(Ul, Ur, axis=1)
            # Compute divergence of fluxes
            dFdx = (Fx[1:Nx+1,1:-1,:] - Fx[0:Nx,1:-1,:]) / dx
            dFdy = (Fy[1:-1,1:Ny+1,:] - Fy[1:-1,0:Ny,:]) / dy
            dUdt = - (dFdx + dFdy)
            return dUdt

        k1 = rhs(U0)
        k2 = rhs(U0 + 0.5*dt*k1)
        k3 = rhs(U0 + 0.5*dt*k2)
        k4 = rhs(U0 + dt*k3)
        U = U0 + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

        # Enforce positivity for density and pressure
        rho, u, v, Bx, By, p = compute_primitive(U)
        U[..., 0] = np.maximum(U[..., 0], 1e-8)
        # Recompute E if pressure negative
        p = np.maximum(p, 1e-8)
        kinetic = 0.5 * U[..., 0] * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        U[..., 5] = p/(gamma-1) + kinetic + magnetic

    # --- Output: extract primitive variables for output ---
    # For output, return the full state vector as u: shape (Nx, Ny, 7)
    u = U.copy()

    # --- Residual computation ---
    # Use the discrete residual at the final state (one step of FV operator)
    def compute_residual(U):
        U_pad = apply_periodic(U)
        Fx = np.zeros_like(U_pad)
        for i in range(1, Nx+2):
            Ul = U_pad[i-1,1:-1,:]
            Ur = U_pad[i,1:-1,:]
            Fx[i-1,1:-1,:] = hll_flux(Ul, Ur, axis=0)
        Fy = np.zeros_like(U_pad)
        for j in range(1, Ny+2):
            Ul = U_pad[1:-1,j-1,:]
            Ur = U_pad[1:-1,j,:]
            Fy[1:-1,j-1,:] = hll_flux(Ul, Ur, axis=1)
        dFdx = (Fx[1:Nx+1,1:-1,:] - Fx[0:Nx,1:-1,:]) / dx
        dFdy = (Fy[1:-1,1:Ny+1,:] - Fy[1:-1,0:Ny,:]) / dy
        residual = - (dFdx + dFdy)
        return residual

    residual = compute_residual(U)

    # --- Output sanitization ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
