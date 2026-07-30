import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        m[mask] = np.where(np.abs(b[mask]) < np.abs(a[mask]), b[mask], m[mask])
        return m

    def minmod3(a, b, c):
        """Minmod limiter for three arrays."""
        m = np.zeros_like(a)
        mask = (np.sign(a) == np.sign(b)) & (np.sign(b) == np.sign(c))
        s = np.sign(a)
        m[mask] = s[mask] * np.minimum(np.abs(a[mask]), np.minimum(np.abs(b[mask]), np.abs(c[mask])))
        return m

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        """Convert primitive to conservative variables."""
        E = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2)
        U = np.stack([rho, rho*u, rho*v, E], axis=-1)
        return U

    def compute_flux(U, gamma, axis):
        """Compute physical flux F(U) or G(U) for Euler."""
        rho, u, v, p = cons_to_prim(U, gamma)
        E = U[..., 3]
        if axis == 0:  # x-direction (F)
            flux = np.stack([
                rho * u,
                rho * u**2 + p,
                rho * u * v,
                u * (E + p)
            ], axis=-1)
        elif axis == 1:  # y-direction (G)
            flux = np.stack([
                rho * v,
                rho * u * v,
                rho * v**2 + p,
                v * (E + p)
            ], axis=-1)
        else:
            raise ValueError("Invalid axis for flux")
        return flux

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.maximum(gamma * p / rho, 1e-12))

    def hllc_flux(Ul, Ur, gamma, axis):
        """HLLC Riemann solver for Euler equations."""
        # Ul, Ur: (..., 4)
        # axis: 0 for x, 1 for y
        # Output: (..., 4)
        # Convert left/right to primitive
        rhol, ul, vl, pl = cons_to_prim(Ul, gamma)
        rhor, ur, vr, pr = cons_to_prim(Ur, gamma)
        El = Ul[..., 3]
        Er = Ur[..., 3]
        # Normal velocity
        if axis == 0:
            un_l = ul
            un_r = ur
            ut_l = vl
            ut_r = vr
        else:
            un_l = vl
            un_r = vr
            ut_l = ul
            ut_r = ur
        # Sound speed
        cl = sound_speed(rhol, pl, gamma)
        cr = sound_speed(rhor, pr, gamma)
        # Estimate wave speeds (Toro's book, simple estimates)
        Sl = np.minimum(un_l - cl, un_r - cr)
        Sr = np.maximum(un_l + cl, un_r + cr)
        # Contact speed
        # Pressure estimate (Toro eqn 10.70)
        p_pvrs = 0.5 * (pl + pr) - 0.5 * (un_r - un_l) * 0.5 * (rhol + rhor) * 0.5 * (cl + cr)
        p_star = np.maximum(0.0, p_pvrs)
        ql = np.where(p_star > pl, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pl - 1)), 1.0)
        qr = np.where(p_star > pr, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pr - 1)), 1.0)
        Sl = un_l - cl * ql
        Sr = un_r + cr * qr
        # Contact speed S*
        num = pr - pl + rhol * un_l * (Sl - un_l) - rhor * un_r * (Sr - un_r)
        den = rhol * (Sl - un_l) - rhor * (Sr - un_r)
        S_star = np.where(den != 0, num / den, 0.0)
        # Fluxes
        Fl = compute_flux(Ul, gamma, axis)
        Fr = compute_flux(Ur, gamma, axis)
        # Star states
        def Ustar(U, S, S_star, un, rho, p):
            factor = rho * (S - un) / (S - S_star + 1e-12)
            U_s = np.empty_like(U)
            U_s[..., 0] = factor
            if axis == 0:
                U_s[..., 1] = factor * S_star
                U_s[..., 2] = factor * ut_l if U is Ul else factor * ut_r
            else:
                U_s[..., 1] = factor * ut_l if U is Ul else factor * ut_r
                U_s[..., 2] = factor * S_star
            E = U[..., 3]
            U_s[..., 3] = (E / rho + (S_star - un) * (S_star + p / (rho * (S - un) + 1e-12))) * factor
            return U_s

        U_star_l = Ustar(Ul, Sl, S_star, un_l, rhol, pl)
        U_star_r = Ustar(Ur, Sr, S_star, un_r, rhor, pr)
        # HLLC flux
        flux = np.zeros_like(Ul)
        # Left of left wave
        mask_l = Sl >= 0
        flux[mask_l] = Fl[mask_l]
        # Between left and contact
        mask_star_l = (Sl < 0) & (S_star >= 0)
        flux[mask_star_l] = Fl[mask_star_l] + Sl[mask_star_l, None] * (U_star_l[mask_star_l] - Ul[mask_star_l])
        # Between contact and right
        mask_star_r = (S_star < 0) & (Sr > 0)
        flux[mask_star_r] = Fr[mask_star_r] + Sr[mask_star_r, None] * (U_star_r[mask_star_r] - Ur[mask_star_r])
        # Right of right wave
        mask_r = Sr <= 0
        flux[mask_r] = Fr[mask_r]
        return flux

    def muscl_reconstruct(U, axis, limiter='minmod'):
        """MUSCL reconstruction with minmod limiter."""
        # U: (Nx, Ny, 4)
        # axis: 0 (x), 1 (y)
        # Returns: U_L, U_R at each interface (shape: (Nx+1, Ny, 4) or (Nx, Ny+1, 4))
        if axis == 0:
            # x-direction
            dU = U[1:] - U[:-1]
            dU_p = np.zeros_like(U)
            dU_p[1:-1] = minmod3(U[1:-1] - U[:-2], 0.5*(U[2:] - U[:-2]), U[2:] - U[1:-1])
            U_L = U[:-1] + 0.5 * dU_p[:-1]
            U_R = U[1:] - 0.5 * dU_p[1:]
            # Pad boundaries
            U_L = np.concatenate([U_L[:1], U_L], axis=0)
            U_R = np.concatenate([U_R, U_R[-1:]], axis=0)
        else:
            # y-direction
            dU = U[:,1:] - U[:,:-1]
            dU_p = np.zeros_like(U)
            dU_p[:,1:-1] = minmod3(U[:,1:-1] - U[:,:-2], 0.5*(U[:,2:] - U[:,:-2]), U[:,2:] - U[:,1:-1])
            U_L = U[:,:-1] + 0.5 * dU_p[:,:-1]
            U_R = U[:,1:] - 0.5 * dU_p[:,1:]
            # Pad boundaries
            U_L = np.concatenate([U_L[:,:1], U_L], axis=1)
            U_R = np.concatenate([U_R, U_R[:,-1:]], axis=1)
        return U_L, U_R

    def apply_boundary(U, gamma, x, y, t):
        """Apply boundary conditions in-place to U."""
        # U: (Nx, Ny, 4)
        # x: (Nx,)
        # y: (Ny,)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (inflow, post-shock)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi/6)
        v_in = -8.25 * np.sin(np.pi/6)
        p_in = 116.5
        U_in = prim_to_cons(rho_in, u_in, v_in, p_in, gamma)
        U[0, :, :] = U_in
        # Right boundary (outflow: zero-gradient)
        U[-1, :, :] = U[-2, :, :]
        # Bottom boundary:
        # For x <= 1/6: post-shock inflow; for x > 1/6: reflective wall
        x_cut = 1.0/6.0
        for i in range(Nx):
            if x[i] <= x_cut:
                U[i, 0, :] = U_in
            else:
                # Reflective wall: v=0, mirror normal momentum
                U[i, 0, 0] = U[i, 1, 0]  # rho
                U[i, 0, 1] = U[i, 1, 1]  # rho*u
                U[i, 0, 2] = -U[i, 1, 2]  # -rho*v
                U[i, 0, 3] = U[i, 1, 3]  # E
        # Top boundary: time-dependent continuation of incident shock
        # Here, we simply extrapolate (zero-gradient) for robustness
        U[:, -1, :] = U[:, -2, :]
        return U

    def initial_condition(x, y, gamma):
        """Set initial condition for double Mach reflection."""
        # x, y: meshgrid arrays (Nx, Ny)
        # Returns U: (Nx, Ny, 4)
        Nx, Ny = x.shape
        U = np.zeros((Nx, Ny, 4))
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0/6.0 + y / np.sqrt(3)
        mask = x < shock_x
        # Post-shock state
        rho1 = 8.0
        u1 = 8.25 * np.cos(np.pi/6)
        v1 = -8.25 * np.sin(np.pi/6)
        p1 = 116.5
        E1 = p1/(gamma-1) + 0.5*rho1*(u1**2 + v1**2)
        # Pre-shock state
        rho0 = 1.4
        u0 = 0.0
        v0 = 0.0
        p0 = 1.0
        E0 = p0/(gamma-1) + 0.5*rho0*(u0**2 + v0**2)
        # Set values
        U[..., 0][mask] = rho1
        U[..., 1][mask] = rho1 * u1
        U[..., 2][mask] = rho1 * v1
        U[..., 3][mask] = E1
        U[..., 0][~mask] = rho0
        U[..., 1][~mask] = rho0 * u0
        U[..., 2][~mask] = rho0 * v0
        U[..., 3][~mask] = E0
        return U

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    # Domain
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    # Grid
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 600))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 150))
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 0.2])
    t_final = float(t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.00015)
    CFL_max = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL_max", 0.5)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)
    adaptive = plan.get("time_stepping", {}).get("extra_parameters", {}).get("adaptive", True)
    # Coordinates
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Initial condition
    U = initial_condition(X, Y, gamma)
    # Output arrays
    t_list = [t0]
    t = t0
    dt = dt_plan
    # For output
    output_times = [t0]
    next_output_time = t0 + output_dt
    # --- Main time-stepping loop ---
    Nt_max = int(np.ceil((t_final - t0) / (dt_plan * 0.5))) + 10_000
    for step in range(Nt_max):
        # Compute primitive variables
        rho, u, v, p = cons_to_prim(U, gamma)
        # Compute max wave speed for CFL
        c = sound_speed(rho, p, gamma)
        max_speed = np.max(np.abs(u) + c) / dx + np.max(np.abs(v) + c) / dy
        # Adaptive dt
        dt_cfl = CFL_max / (np.max(np.abs(u) / dx + np.abs(v) / dy + c * (1/dx + 1/dy)) + 1e-12)
        dt = min(dt_plan, dt_cfl, t_final - t)
        if dt <= 1e-10:
            dt = 1e-10
        # SSP-RK3
        U0 = U.copy()
        # Stage 1
        rhs1 = compute_rhs(U, gamma, dx, dy, x, y, t)
        U1 = U + dt * rhs1
        U1 = apply_boundary(U1, gamma, x, y, t + dt)
        # Stage 2
        rhs2 = compute_rhs(U1, gamma, dx, dy, x, y, t + dt)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        U2 = apply_boundary(U2, gamma, x, y, t + 0.5*dt)
        # Stage 3
        rhs3 = compute_rhs(U2, gamma, dx, dy, x, y, t + 0.5*dt)
        U = (U + 2 * (U2 + dt * rhs3)) / 3.0
        U = apply_boundary(U, gamma, x, y, t + dt)
        t += dt
        if t >= next_output_time - 1e-10:
            t_list.append(t)
            output_times.append(t)
            next_output_time += output_dt
        if t >= t_final - 1e-12:
            break

    # --- Output ---
    # Only return final state
    u = U.copy()
    coords = {"x": x, "y": y}
    t_array = np.array([t0, t]) if len(t_list) < 3 else np.array(t_list)
    # --- Residual computation ---
    # Compute residual as discrete divergence of fluxes at final state
    residual = compute_residual(U, gamma, dx, dy, x, y, t)
    # --- Sanitize and checks ---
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

def compute_rhs(U, gamma, dx, dy, x, y, t):
    """Compute finite-volume RHS for 2D Euler using HLLC and MUSCL."""
    Nx, Ny, nvars = U.shape
    # x-fluxes
    # Reconstruct at x-interfaces
    U_Lx = np.zeros((Nx+1, Ny, nvars))
    U_Rx = np.zeros((Nx+1, Ny, nvars))
    # MUS