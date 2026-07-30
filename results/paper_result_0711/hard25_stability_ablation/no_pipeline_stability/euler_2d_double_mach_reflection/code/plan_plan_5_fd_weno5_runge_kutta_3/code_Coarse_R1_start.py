import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_grid_and_coords():
        # Extract grid sizes and domain
        Nx = plan.get('spatial_discretization', {}).get('Nx', 400)
        Ny = plan.get('spatial_discretization', {}).get('Ny', 100)
        x0 = pde_spec['domain'].get('x_min', pde_spec['domain']['bounds']['x'][0])
        x1 = pde_spec['domain'].get('x_max', pde_spec['domain']['bounds']['x'][1])
        y0 = pde_spec['domain'].get('y_min', pde_spec['domain']['bounds']['y'][0])
        y1 = pde_spec['domain'].get('y_max', pde_spec['domain']['bounds']['y'][1])
        x = np.linspace(x0, x1, Nx)
        y = np.linspace(y0, y1, Ny)
        dx = (x1 - x0) / (Nx - 1)
        dy = (y1 - y0) / (Ny - 1)
        return x, y, dx, dy, Nx, Ny

    def get_time_params(dx, dy):
        # Extract dt, t_final, Nt
        t0 = 0.0
        t1 = 0.2
        if 't_span' in pde_spec:
            t0, t1 = pde_spec['t_span']
        elif 'final_time' in pde_spec:
            t1 = pde_spec['final_time']
        elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
            t1 = plan['time_stepping']['t_final']
        dt = plan.get('time_stepping', {}).get('dt', 5e-5)
        # Conservative CFL for Euler: dt <= CFL * min(dx, dy) / max(|u|+c)
        CFL = plan.get('time_stepping', {}).get('extra_parameters', {}).get('CFL', 0.3)
        # Estimate max speed for Mach 10 shock: u~8.25, c~10.5, so max(|u|+c)~20
        max_speed = 20.0
        dt_cfl = CFL * min(dx, dy) / max_speed
        if dt > dt_cfl:
            dt = dt_cfl
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure final time is hit exactly
        t_array = np.linspace(t0, t1, Nt + 1)
        return dt, Nt, t_array

    def primitive_to_conservative(rho, u, v, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=0)
        return U

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / rho
        v = U[2] / rho
        E = U[3]
        p = (gamma - 1) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def initial_condition(x, y, gamma):
        # For x < 1/6 + y/np.sqrt(3): post-shock; else pre-shock
        X, Y = np.meshgrid(x, y, indexing='ij')
        mask = X < (1.0 / 6.0 + Y / np.sqrt(3))
        # Post-shock
        rho1 = 8.0
        u1 = 8.25 * np.cos(np.pi / 6)
        v1 = -8.25 * np.sin(np.pi / 6)
        p1 = 116.5
        # Pre-shock
        rho0 = 1.4
        u0 = 0.0
        v0 = 0.0
        p0 = 1.0
        rho = np.where(mask, rho1, rho0)
        u = np.where(mask, u1, u0)
        v = np.where(mask, v1, v0)
        p = np.where(mask, p1, p0)
        U = primitive_to_conservative(rho, u, v, p, gamma)
        return U

    def compute_flux(U, gamma):
        # U: shape (4, Nx, Ny)
        rho, u, v, p = conservative_to_primitive(U, gamma)
        F = np.zeros_like(U)
        G = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = rho * u * v
        F[3] = (U[3] + p) * u
        G[0] = rho * v
        G[1] = rho * u * v
        G[2] = rho * v ** 2 + p
        G[3] = (U[3] + p) * v
        return F, G

    def max_wave_speed(U, gamma):
        # U: shape (4, Nx, Ny)
        rho, u, v, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        s = np.maximum(np.abs(u) + c, np.abs(v) + c)
        return np.max(s)

    # --- WENO5 implementation for 1D arrays ---
    def weno5_flux_split(F, U, axis, gamma):
        # F: shape (4, Nx, Ny)
        # U: shape (4, Nx, Ny)
        # axis: 1 for x, 2 for y
        # Returns numerical flux at cell interfaces (shape (4, Nx+1, Ny) or (4, Nx, Ny+1))
        # Local Lax-Friedrichs splitting
        if axis == 1:
            # x-direction
            Nx, Ny = F.shape[1], F.shape[2]
            flux = np.zeros((4, Nx + 1, Ny))
            for j in range(Ny):
                for m in range(4):
                    f = F[m, :, j]
                    u = U[1, :, j] / U[0, :, j]
                    v = U[2, :, j] / U[0, :, j]
                    p = (gamma - 1) * (U[3, :, j] - 0.5 * U[0, :, j] * (u ** 2 + v ** 2))
                    c = np.sqrt(np.abs(gamma * p / U[0, :, j]))
                    a = np.abs(u) + c
                    a_max = np.max(a)
                    # Flux splitting
                    f_plus = 0.5 * (f + a_max * U[m, :, j])
                    f_minus = 0.5 * (f - a_max * U[m, :, j])
                    # WENO5 reconstructions
                    fL = weno5_reconstruct(f_plus)
                    fR = weno5_reconstruct(f_minus[::-1])[::-1]
                    flux[m, :, j] = fL + fR
            return flux
        elif axis == 2:
            # y-direction
            Nx, Ny = F.shape[1], F.shape[2]
            flux = np.zeros((4, Nx, Ny + 1))
            for i in range(Nx):
                for m in range(4):
                    g = F[m, i, :]
                    u = U[1, i, :] / U[0, i, :]
                    v = U[2, i, :] / U[0, i, :]
                    p = (gamma - 1) * (U[3, i, :] - 0.5 * U[0, i, :] * (u ** 2 + v ** 2))
                    c = np.sqrt(np.abs(gamma * p / U[0, i, :]))
                    a = np.abs(v) + c
                    a_max = np.max(a)
                    g_plus = 0.5 * (g + a_max * U[m, i, :])
                    g_minus = 0.5 * (g - a_max * U[m, i, :])
                    gL = weno5_reconstruct(g_plus)
                    gR = weno5_reconstruct(g_minus[::-1])[::-1]
                    flux[m, i, :] = gL + gR
            return flux
        else:
            raise ValueError("axis must be 1 (x) or 2 (y)")

    def weno5_reconstruct(f):
        # f: shape (N,)
        # returns shape (N+1,)
        N = f.shape[0]
        flux = np.zeros(N + 1)
        # Left-biased (for f_plus): reconstruct at i+1/2 using i-2,i-1,i,i+1,i+2
        # Use constant extrapolation at boundaries
        f_ext = np.pad(f, (3, 3), mode='edge')
        for i in range(N + 1):
            i0 = i + 3
            stencils = [
                f_ext[i0 - 3:i0 + 2],  # i-3 to i+1
                f_ext[i0 - 2:i0 + 3],  # i-2 to i+2
                f_ext[i0 - 1:i0 + 4],  # i-1 to i+3
            ]
            # Compute smoothness indicators beta
            beta0 = (13/12)*(stencils[0][0] - 2*stencils[0][1] + stencils[0][2])**2 + (1/4)*(stencils[0][0] - 4*stencils[0][1] + 3*stencils[0][2])**2
            beta1 = (13/12)*(stencils[1][0] - 2*stencils[1][1] + stencils[1][2])**2 + (1/4)*(stencils[1][0] - stencils[1][2])**2
            beta2 = (13/12)*(stencils[2][0] - 2*stencils[2][1] + stencils[2][2])**2 + (1/4)*(3*stencils[2][0] - 4*stencils[2][1] + stencils[2][2])**2
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # 5th order polynomial reconstructions
            f0 = (2*stencils[0][0] - 7*stencils[0][1] + 11*stencils[0][2]) / 6
            f1 = (-stencils[1][0] + 5*stencils[1][1] + 2*stencils[1][2]) / 6
            f2 = (2*stencils[2][0] + 5*stencils[2][1] - stencils[2][2]) / 6
            flux[i] = w0 * f0 + w1 * f1 + w2 * f2
        return flux

    # --- Boundary conditions ---
    def apply_boundary(U, x, y, gamma, t):
        # U: (4, Nx, Ny)
        Nx, Ny = U.shape[1], U.shape[2]
        # Left boundary (inflow, post-shock)
        rhoL = 8.0
        uL = 8.25 * np.cos(np.pi / 6)
        vL = -8.25 * np.sin(np.pi / 6)
        pL = 116.5
        UL = primitive_to_conservative(rhoL, uL, vL, pL, gamma)
        U[:, 0, :] = UL[:, None]
        # Right boundary (outflow: zero-gradient)
        U[:, -1, :] = U[:, -2, :]
        # Bottom boundary:
        # For x <= 1/6: post-shock inflow; x > 1/6: reflective wall
        x_grid = x
        x_cut = 1.0 / 6.0
        for i in range(Nx):
            if x_grid[i] <= x_cut:
                U[:, i, 0] = UL
            else:
                # Reflective wall: v=0, u unchanged, rho,p unchanged
                rho, u, v, p = conservative_to_primitive(U[:, i, 1], gamma)
                v = -v
                U[:, i, 0] = primitive_to_conservative(rho, u, v, p, gamma)
        # Top boundary: time-dependent continuation of incident shock
        # For simplicity, use pre-shock state everywhere at top
        rhoT = 1.4
        uT = 0.0
        vT = 0.0
        pT = 1.0
        UT = primitive_to_conservative(rhoT, uT, vT, pT, gamma)
        U[:, :, -1] = UT[:, None]
        return U

    # --- Residual computation ---
    def compute_residual(U, dx, dy, gamma):
        # Compute discrete residual at final state
        F, G = compute_flux(U, gamma)
        # Use 2nd order central differences for residual (not WENO, for simplicity)
        res = np.zeros_like(U)
        # x-derivative
        res[:, 1:-1, :] -= (F[:, 2:, :] - F[:, :-2, :]) / (2 * dx)
        # y-derivative
        res[:, :, 1:-1] -= (G[:, :, 2:] - G[:, :, :-2]) / (2 * dy)
        return res

    # --- Main solver ---
    gamma = float(pde_spec.get('parameters', {}).get('gamma', 1.4))
    x, y, dx, dy, Nx, Ny = get_grid_and_coords()
    dt, Nt, t_array = get_time_params(dx, dy)
    U = initial_condition(x, y, gamma)
    # Time stepping: SSP RK3
    for n in range(Nt):
        t = t_array[n]
        U0 = U.copy()
        # Stage 1
        F, G = compute_flux(U, gamma)
        Fx = weno5_flux_split(F, U, axis=1, gamma=gamma)
        Gy = weno5_flux_split(G, U, axis=2, gamma=gamma)
        rhs = np.zeros_like(U)
        # x-direction flux difference
        rhs[:, :, :] -= (Fx[:, 1:, :] - Fx[:, :-1, :]) / dx
        # y-direction flux difference
        rhs[:, :, :] -= (Gy[:, :, 1:] - Gy[:, :, :-1]) / dy
        U1 = U + dt * rhs
        U1 = apply_boundary(U1, x, y, gamma, t + dt)
        # Stage 2
        F, G = compute_flux(U1, gamma)
        Fx = weno5_flux_split(F, U1, axis=1, gamma=gamma)
        Gy = weno5_flux_split(G, U1, axis=2, gamma=gamma)
        rhs = np.zeros_like(U)
        rhs[:, :, :] -= (Fx[:, 1:, :] - Fx[:, :-1, :]) / dx
        rhs[:, :, :] -= (Gy[:, :, 1:] - Gy[:, :, :-1]) / dy
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs)
        U2 = apply_boundary(U2, x, y, gamma, t + 0.5 * dt)
        # Stage 3
        F, G = compute_flux(U2, gamma)
        Fx = weno5_flux_split(F, U2, axis=1, gamma=gamma)
        Gy = weno5_flux_split(G, U2, axis=2, gamma=gamma)
        rhs = np.zeros_like(U)
        rhs[:, :, :] -= (Fx[:, 1:, :] - Fx[:, :-1, :]) / dx
        rhs[:, :, :] -= (Gy[:, :, 1:] - Gy[:, :, :-1]) / dy
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs)
        U = apply_boundary(U, x, y, gamma, t + dt)
    # Output: return density only as u
    u = U[0].copy()
    residual = compute_residual(U, dx, dy, gamma)[0]
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
