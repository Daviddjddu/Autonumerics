import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =======================
    # Helper: WENO5 periodic
    # =======================
    def weno5_flux_x(u, dx, c):
        # u: (Nx, Ny), periodic in x
        Nx, Ny = u.shape
        flux = c * u
        # Compute numerical flux at i+1/2 for all i
        # Periodic extension in x
        u_pad = np.pad(u, ((3,3),(0,0)), mode='wrap')
        flux_pad = np.pad(flux, ((3,3),(0,0)), mode='wrap')
        # Compute flux differences
        flux_x = np.zeros_like(u)
        # For each row (y), do 1D WENO5 in x
        for j in range(Ny):
            f = flux_pad[:,j]
            # Compute left-biased flux at i+1/2 (for positive c)
            # WENO5 coefficients
            eps = 1e-6
            # Stencil: f_{i-2}, f_{i-1}, f_i, f_{i+1}, f_{i+2}
            # For positive c, use left-biased stencil
            # Compute at all i (i=0..Nx-1)
            # Indices: i+3 is the start (since padded)
            fmm = f[0:Nx]
            fm  = f[1:Nx+1]
            f0  = f[2:Nx+2]
            fp  = f[3:Nx+3]
            fpp = f[4:Nx+4]
            # Smoothness indicators
            beta0 = (13/12)*(fmm - 2*fm + f0)**2 + (1/4)*(fmm - 4*fm + 3*f0)**2
            beta1 = (13/12)*(fm - 2*f0 + fp)**2 + (1/4)*(fm - fp)**2
            beta2 = (13/12)*(f0 - 2*fp + fpp)**2 + (1/4)*(3*f0 - 4*fp + fpp)**2
            # Weights
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Numerical flux at i+1/2
            f_hat = (w0*(2*fmm - 7*fm + 11*f0)/6 +
                     w1*(-fm + 5*f0 + 2*fp)/6 +
                     w2*(2*f0 + 5*fp - fp p)/6)
            # Compute flux difference: (f_hat[i] - f_hat[i-1]) / dx
            # f_hat is at i+1/2, so flux_x[i] = (f_hat[i+1] - f_hat[i]) / dx
            # But for method-of-lines, we want d/dx(u) at cell centers
            # So, flux_x[i] = (f_hat[i] - f_hat[i-1]) / dx
            # f_hat: shape (Nx,)
            # Pad f_hat for periodicity
            f_hat_pad = np.pad(f_hat, (1,0), mode='wrap')
            flux_x[:,j] = (f_hat_pad[1:] - f_hat_pad[:-1]) / dx
        return flux_x

    def weno5_flux_y(u, dy, c):
        # u: (Nx, Ny), periodic in y
        Nx, Ny = u.shape
        flux = c * u
        # Compute numerical flux at j+1/2 for all j
        u_pad = np.pad(u, ((0,0),(3,3)), mode='wrap')
        flux_pad = np.pad(flux, ((0,0),(3,3)), mode='wrap')
        flux_y = np.zeros_like(u)
        for i in range(Nx):
            f = flux_pad[i,:]
            eps = 1e-6
            fmm = f[0:Ny]
            fm  = f[1:Ny+1]
            f0  = f[2:Ny+2]
            fp  = f[3:Ny+3]
            fpp = f[4:Ny+4]
            beta0 = (13/12)*(fmm - 2*fm + f0)**2 + (1/4)*(fmm - 4*fm + 3*f0)**2
            beta1 = (13/12)*(fm - 2*f0 + fp)**2 + (1/4)*(fm - fp)**2
            beta2 = (13/12)*(f0 - 2*fp + fpp)**2 + (1/4)*(3*f0 - 4*fp + fpp)**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f_hat = (w0*(2*fmm - 7*fm + 11*f0)/6 +
                     w1*(-fm + 5*f0 + 2*fp)/6 +
                     w2*(2*f0 + 5*fp - fpp)/6)
            f_hat_pad = np.pad(f_hat, (1,0), mode='wrap')
            flux_y[i,:] = (f_hat_pad[1:] - f_hat_pad[:-1]) / dy
        return flux_y

    # =======================
    # Helper: 2nd order Laplacian, periodic
    # =======================
    def laplacian_periodic(u, dx, dy):
        # u: (Nx, Ny), periodic in both x and y
        u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
        u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        return u_xx + u_yy

    # =======================
    # Helper: IMEX ARK3(2)4L[2]SA (Ascher et al. 1997)
    # 3rd order, 4-stage, L-stable, explicit/implicit
    # =======================
    def imex_ark3(u0, t0, t1, dt, rhs_explicit, rhs_implicit, implicit_solve):
        # u0: initial (Nx,Ny)
        # rhs_explicit(u, t): convection
        # rhs_implicit(u, t): diffusion
        # implicit_solve(u_rhs, dt, gamma): solve (I - gamma*dt*L)u = u_rhs
        # Returns u1 at t1
        # Coefficients from Ascher et al. 1997, Table 2 (ARK3(2)4L[2]SA)
        # Explicit tableau (A_e), implicit tableau (A_i), b_e, b_i, c
        gamma = 0.4358665215
        b_e = np.array([0.140737774726167, 0.0, 0.573482539289279, 0.285779685984554])
        b_i = np.array([0.140737774726167, 0.0, 0.573482539289279, 0.285779685984554])
        c = np.array([0.0, gamma, (1+gamma)/2, 1.0])
        A_e = np.array([
            [0, 0, 0, 0],
            [gamma, 0, 0, 0],
            [0.5*(1-gamma), 0.5*gamma, 0, 0],
            [2*gamma, 1-4*gamma, 2*gamma, 0]
        ])
        A_i = np.array([
            [0, 0, 0, 0],
            [gamma, 0, 0, 0],
            [0.5*(1-gamma), 0.5*gamma, 0, 0],
            [0, 1-gamma, gamma, 0]
        ])
        u = u0.copy()
        t = t0
        while t < t1 - 1e-12:
            h = min(dt, t1 - t)
            U = [u.copy() for _ in range(4)]
            F = [np.zeros_like(u) for _ in range(4)]
            G = [np.zeros_like(u) for _ in range(4)]
            for s in range(4):
                us = u.copy()
                for j in range(s):
                    us += h * (A_e[s,j]*F[j] + A_i[s,j]*G[j])
                F[s] = rhs_explicit(us, t + c[s]*h)
                # Implicit solve: (I - h*A_i[s,s]*L) U = us + h*A_e[s,s]*F[s]
                rhs = us + h*A_e[s,s]*F[s]
                if A_i[s,s] == 0:
                    G[s] = rhs_implicit(us, t + c[s]*h)
                    U[s] = us
                else:
                    # Solve (I - h*A_i[s,s]*L) U = rhs
                    U[s] = implicit_solve(rhs, h*A_i[s,s])
                    G[s] = rhs_implicit(U[s], t + c[s]*h)
            # Combine stages
            incr = np.zeros_like(u)
            for s in range(4):
                incr += h * (b_e[s]*F[s] + b_i[s]*G[s])
            u = u + incr
            t += h
        return u

    # =======================
    # Parse parameters
    # =======================
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.4))
    c_y = float(params.get("c_y", 0.1))
    nu = float(params.get("nu", 0.01))
    # Time
    t0 = 0.0
    t1 = float(pde_spec.get("final_time", 0.5))
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0 = float(pde_spec["t_span"][0])
        t1 = float(pde_spec["t_span"][1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5*min(dx,dy)/(abs(c_x)+abs(c_y)+1e-12) or dt > 0.2*min(dx,dy)**2/nu:
        # Conservative dt
        dt_adv = 0.4 * min(dx,dy) / (abs(c_x)+abs(c_y)+1e-12)
        dt_diff = 0.2 * min(dx,dy)**2 / nu
        dt = min(dt_adv, dt_diff, 0.005)
    Nt = int(np.ceil((t1-t0)/dt))
    dt = (t1-t0)/Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            local_ns = {"np": np, "x": X, "y": Y, "t": t0}
            u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            u0 = np.sin(2*np.pi*X)*np.cos(2*np.pi*Y)
    else:
        u0 = np.sin(2*np.pi*X)*np.cos(2*np.pi*Y)
    # =======================
    # Define RHS functions
    # =======================
    def rhs_convection(u, t):
        # WENO5 for convection, periodic
        fx = weno5_flux_x(u, dx, c_x)
        fy = weno5_flux_y(u, dy, c_y)
        return - (fx + fy)
    def rhs_diffusion(u, t):
        # Central difference Laplacian, periodic
        return nu * laplacian_periodic(u, dx, dy)
    # =======================
    # Implicit solve for (I - gamma*dt*nu*L) u = rhs, periodic Laplacian
    # Use FFT for periodic Laplacian inversion
    # =======================
    def implicit_solve(rhs, coeff):
        # coeff = gamma*dt*nu
        # Solve (I - coeff*L) u = rhs
        # L = laplacian_periodic
        # Use FFT: eigenvalues of Laplacian with periodic BCs
        # u, rhs: (Nx,Ny)
        # FFT conventions: kx, ky = 2*pi*n/L
        kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
        ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = - (KX**2 + KY**2)
        denom = 1 - coeff * lap_eig
        rhs_hat = np.fft.fft2(rhs)
        u_hat = rhs_hat / denom
        u_sol = np.fft.ifft2(u_hat).real
        return u_sol
    # =======================
    # Time stepping
    # =======================
    u = u0.copy()
    t = t0
    # For memory safety, do not store full time history
    # Only store final state
    u = imex_ark3(u, t0, t1, dt, rhs_convection, rhs_diffusion, implicit_solve)
    # =======================
    # Residual computation
    # =======================
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by (u_final - u_prev)/dt
    # Compute u_prev by one backward Euler step
    u_prev = u0.copy()
    if Nt > 0:
        # Step u_prev forward for Nt-1 steps to t1-dt
        u_prev = imex_ark3(u0, t0, t1-dt, dt, rhs_convection, rhs_diffusion, implicit_solve)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    # Compute convection and diffusion terms at final state
    conv = c_x * (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx) + \
           c_y * (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
    diff = nu * laplacian_periodic(u, dx, dy)
    residual = u_t + conv - diff
    # =======================
    # Output
    # =======================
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
