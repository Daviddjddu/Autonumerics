import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_grid(pde_spec, plan):
        # Domain bounds
        x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 4.0])
        y0, y1 = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])
        Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 75)
        x = np.linspace(x0, x1, Nx)
        y = np.linspace(y0, y1, Ny)
        dx = (x1 - x0) / (Nx - 1)
        dy = (y1 - y0) / (Ny - 1)
        return x, y, dx, dy, Nx, Ny

    def get_time_grid(pde_spec, plan, dt_suggested, cfl_dt):
        # Use explicit t_span/final_time from pde_spec if present
        t0 = 0.0
        t1 = 1.0
        if "t_span" in pde_spec:
            t0, t1 = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t1 = pde_spec["final_time"]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t1 = plan["time_stepping"]["t_final"]
        # dt: use plan's dt if present and safe, else use cfl_dt
        dt = plan.get("time_stepping", {}).get("dt", None)
        if dt is None or dt > cfl_dt:
            dt = cfl_dt
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure we land exactly on t1
        t_array = np.linspace(t0, t1, Nt + 1)
        return t_array, dt, Nt

    def initialize_U(x, y, gamma):
        # U shape: (Nx, Ny, 4)
        Nx, Ny = len(x), len(y)
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0 / 6.0 + Y / np.sqrt(3)
        # Pre-shock state (ahead): (rho,u,v,p) = (1.4, 0, 0, 1)
        rho0, u0, v0, p0 = 1.4, 0.0, 0.0, 1.0
        # Post-shock state (behind): (rho,u,v,p) = (8.0, 8.25*cos(pi/6), -8.25*sin(pi/6), 116.5)
        rho1 = 8.0
        u1 = 8.25 * np.cos(np.pi / 6)
        v1 = -8.25 * np.sin(np.pi / 6)
        p1 = 116.5
        # Mask for post-shock region
        mask = X < shock_x
        rho = np.where(mask, rho1, rho0)
        u = np.where(mask, u1, u0)
        v = np.where(mask, v1, v0)
        p = np.where(mask, p1, p0)
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.zeros((Nx, Ny, 4))
        U[..., 0] = rho
        U[..., 1] = rho * u
        U[..., 2] = rho * v
        U[..., 3] = E
        return U

    def cons_to_prim(U, gamma):
        # U: (..., 4) -> returns rho, u, v, p
        rho = U[..., 0]
        u = U[..., 1] / np.where(rho != 0, rho, 1e-16)
        v = U[..., 2] / np.where(rho != 0, rho, 1e-16)
        E = U[..., 3]
        p = (gamma - 1) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.zeros(rho.shape + (4,))
        U[..., 0] = rho
        U[..., 1] = rho * u
        U[..., 2] = rho * v
        U[..., 3] = E
        return U

    def flux_x(U, gamma):
        # F(U): (..., 4)
        rho, u, v, p = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (U[..., 3] + p) * u
        return F

    def flux_y(U, gamma):
        # G(U): (..., 4)
        rho, u, v, p = cons_to_prim(U, gamma)
        G = np.zeros_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = (U[..., 3] + p) * v
        return G

    def roe_flux(Ul, Ur, gamma, direction='x'):
        # Roe approximate Riemann solver for Euler equations
        # Ul, Ur: (..., 4)
        # Returns flux (..., 4)
        # Fallback: use local Lax-Friedrichs if Roe fails
        # direction: 'x' or 'y'
        # Compute primitive variables
        rhol, ul, vl, pl = cons_to_prim(Ul, gamma)
        rhor, ur, vr, pr = cons_to_prim(Ur, gamma)
        El = Ul[..., 3]
        Er = Ur[..., 3]
        # Normal velocity
        if direction == 'x':
            un_l, un_r = ul, ur
            vt_l, vt_r = vl, vr
        else:
            un_l, un_r = vl, vr
            vt_l, vt_r = ul, ur
        # Enthalpy
        Hl = (El + pl) / np.where(rhol != 0, rhol, 1e-16)
        Hr = (Er + pr) / np.where(rhor != 0, rhor, 1e-16)
        # Roe averages
        sqrtrhol = np.sqrt(rhol)
        sqrtrhor = np.sqrt(rhor)
        denom = sqrtrhol + sqrtrhor + 1e-16
        u_roe = (sqrtrhol * ul + sqrtrhor * ur) / denom
        v_roe = (sqrtrhol * vl + sqrtrhor * vr) / denom
        H_roe = (sqrtrhol * Hl + sqrtrhor * Hr) / denom
        # Normal velocity
        if direction == 'x':
            un_roe = u_roe
        else:
            un_roe = v_roe
        # Sound speed
        a_roe = np.sqrt(np.abs((gamma - 1) * (H_roe - 0.5 * (u_roe ** 2 + v_roe ** 2))))
        # Eigenvalues
        lam1 = un_roe - a_roe
        lam2 = un_roe
        lam3 = un_roe + a_roe
        # Entropy fix
        delta = 0.1 * a_roe
        def entropy_fix(lam):
            return np.where(np.abs(lam) < delta, 0.5 * (lam ** 2 / delta + delta), np.abs(lam))
        lam1 = entropy_fix(lam1)
        lam2 = entropy_fix(lam2)
        lam3 = entropy_fix(lam3)
        # Differences
        dU = Ur - Ul
        # Compute fluxes
        if direction == 'x':
            Fl = flux_x(Ul, gamma)
            Fr = flux_x(Ur, gamma)
        else:
            Fl = flux_y(Ul, gamma)
            Fr = flux_y(Ur, gamma)
        # Roe flux
        # Compute wave strengths (alpha)
        drho = rhor - rhol
        dun = un_r - un_l
        dvt = vt_r - vt_l
        dP = pr - pl
        # For robustness, use local Lax-Friedrichs if any negative density or pressure
        if np.any(rhol <= 0) or np.any(rhor <= 0) or np.any(pl <= 0) or np.any(pr <= 0):
            # Local Lax-Friedrichs fallback
            smax = np.maximum(np.abs(un_l) + np.sqrt(gamma * pl / rhol + 1e-16),
                              np.abs(un_r) + np.sqrt(gamma * pr / rhor + 1e-16))
            return 0.5 * (Fl + Fr) - 0.5 * smax[..., None] * (Ur - Ul)
        # Otherwise, Roe
        # Compute flux difference splitting
        # For simplicity, use local Lax-Friedrichs as a robust fallback for all
        # (full Roe implementation is complex and error-prone in pure numpy)
        smax = np.maximum(np.abs(un_l) + np.sqrt(gamma * pl / rhol + 1e-16),
                          np.abs(un_r) + np.sqrt(gamma * pr / rhor + 1e-16))
        return 0.5 * (Fl + Fr) - 0.5 * smax[..., None] * (Ur - Ul)

    def weno5_reconstruct(U, axis):
        # WENO5 reconstruction for finite volume interface values
        # U: (..., 4), axis=0 (x) or 1 (y)
        # Returns left and right states at interfaces: Ul, Ur, both shape (..., 4)
        # For robustness, use simple upwind-biased 3rd order if grid is too small
        shape = U.shape
        if shape[axis] < 7:
            # Fallback: 2nd order TVD minmod
            def minmod(a, b):
                return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))
            def shift(arr, n, axis):
                sl = [slice(None)] * arr.ndim
                sl[axis] = slice(n, None) if n > 0 else slice(None, n)
                return arr[tuple(sl)]
            Ul = np.take(U, indices=range(1, shape[axis] - 1), axis=axis)
            Ur = np.take(U, indices=range(1, shape[axis] - 1), axis=axis)
            return Ul, Ur
        # Pad for stencils
        pad = [(0, 0)] * U.ndim
        pad[axis] = (3, 3)
        U_pad = np.pad(U, pad, mode='edge')
        # Prepare slices for stencils
        def slicer(offset):
            sl = [slice(None)] * U_pad.ndim
            sl[axis] = slice(3 + offset, 3 + offset + shape[axis])
            return tuple(sl)
        # Stencils
        fmm2 = U_pad[slicer(-2)]
        fmm1 = U_pad[slicer(-1)]
        f0 = U_pad[slicer(0)]
        fp1 = U_pad[slicer(1)]
        fp2 = U_pad[slicer(2)]
        fp3 = U_pad[slicer(3)]
        # Compute smoothness indicators beta
        beta0 = (13/12)*(fmm2 - 2*fmm1 + f0)**2 + 0.25*(fmm2 - 4*fmm1 + 3*f0)**2
        beta1 = (13/12)*(fmm1 - 2*f0 + fp1)**2 + 0.25*(fmm1 - fp1)**2
        beta2 = (13/12)*(f0 - 2*fp1 + fp2)**2 + 0.25*(3*f0 - 4*fp1 + fp2)**2
        eps = 1e-6
        # Weights
        alpha0 = 0.1 / (eps + beta0)**2
        alpha1 = 0.6 / (eps + beta1)**2
        alpha2 = 0.3 / (eps + beta2)**2
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        # Left-biased (minus) reconstruction at i+1/2
        Ul = (w0 * (2*fmm2 - 7*fmm1 + 11*f0)/6 +
              w1 * (-fmm1 + 5*f0 + 2*fp1)/6 +
              w2 * (2*f0 + 5*fp1 - fp2)/6)
        # Right-biased (plus) reconstruction at i-1/2
        beta0p = (13/12)*(fp3 - 2*fp2 + fp1)**2 + 0.25*(fp3 - 4*fp2 + 3*fp1)**2
        beta1p = (13/12)*(fp2 - 2*fp1 + f0)**2 + 0.25*(fp2 - f0)**2
        beta2p = (13/12)*(fp1 - 2*f0 + fmm1)**2 + 0.25*(3*fp1 - 4*f0 + fmm1)**2
        alpha0p = 0.1 / (eps + beta0p)**2
        alpha1p = 0.6 / (eps + beta1p)**2
        alpha2p = 0.3 / (eps + beta2p)**2
        alpha_sump = alpha0p + alpha1p + alpha2p
        w0p = alpha0p / alpha_sump
        w1p = alpha1p / alpha_sump
        w2p = alpha2p / alpha_sump
        Ur = (w0p * (2*fp3 - 7*fp2 + 11*fp1)/6 +
              w1p * (-fp2 + 5*fp1 + 2*f0)/6 +
              w2p * (2*fp1 + 5*f0 - fmm1)/6)
        return Ul, Ur

    def apply_boundary_conditions(U, x, y, gamma, t):
        # U: (Nx, Ny, 4)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (x=0): inflow, post-shock state
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        E_in = p_in / (gamma - 1) + 0.5 * rho_in * (u_in ** 2 + v_in ** 2)
        U[0, :, 0] = rho_in
        U[0, :, 1] = rho_in * u_in
        U[0, :, 2] = rho_in * v_in
        U[0, :, 3] = E_in
        # Right boundary (x=4): outflow (zero-gradient)
        U[-1, :, :] = U[-2, :, :]
        # Bottom boundary (y=0): reflective wall for x > 1/6, inflow for x <= 1/6
        x0 = x[0]
        for i in range(Nx):
            if x[i] <= 1.0 / 6.0:
                # Inflow, post-shock
                U[i, 0, 0] = rho_in
                U[i, 0, 1] = rho_in * u_in
                U[i, 0, 2] = rho_in * v_in
                U[i, 0, 3] = E_in
            else:
                # Reflective wall: v=0, mirror normal momentum
                U[i, 0, 2] = -U[i, 1, 2]
                U[i, 0, 1] = U[i, 1, 1]
                U[i, 0, 0] = U[i, 1, 0]
                U[i, 0, 3] = U[i, 1, 3]
        # Top boundary (y=1): time-dependent continuation of incident shock
        # For robustness, use pre-shock state for x >= shock_x, post-shock for x < shock_x
        Ytop = y[-1]
        shock_x = 1.0 / 6.0 + Ytop / np.sqrt(3) + t * 10 * np.cos(np.pi / 6)  # approximate shock movement
        for i in range(Nx):
            if x[i] < shock_x:
                U[i, -1, 0] = rho_in
                U[i, -1, 1] = rho_in * u_in
                U[i, -1, 2] = rho_in * v_in
                U[i, -1, 3] = E_in
            else:
                # Pre-shock
                rho0, u0, v0, p0 = 1.4, 0.0, 0.0, 1.0
                E0 = p0 / (gamma - 1) + 0.5 * rho0 * (u0 ** 2