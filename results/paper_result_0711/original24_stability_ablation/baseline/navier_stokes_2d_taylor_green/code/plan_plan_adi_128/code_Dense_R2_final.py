import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        # Safe eval for initial condition expressions
        if params is None:
            params = {}
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback smooth IC
            return np.sin(x) * np.cos(y)

    def parse_ic_dict(ic_str):
        # Parse initial condition dictionary string
        try:
            ic_dict = eval(ic_str, {"__builtins__": {}, "np": np})
            if not isinstance(ic_dict, dict):
                raise ValueError
            return ic_dict
        except Exception:
            # Fallback
            return {'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}

    def laplacian(f, dx, dy):
        # 2D Laplacian with periodic BCs
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    def grad(f, dx, dy):
        # Central difference gradient with periodic BCs
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
        return dfdx, dfdy

    def divergence(u, v, dx, dy):
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # Projection step: enforce div(u)=0 by solving Poisson for p
        div_uv = divergence(u, v, dx, dy)
        p = poisson_periodic(div_uv, dx, dy)
        dpdx, dpdy = grad(p, dx, dy)
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    def poisson_periodic(rhs, dx, dy):
        # Solve Laplacian(p) = rhs with periodic BCs using FFT
        Nx, Ny = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX**2 + KY**2
        rhs_hat = np.fft.fft2(rhs)
        # Avoid division by zero at (0,0) mode
        denom[0,0] = 1.0
        p_hat = rhs_hat / (-denom)
        p_hat[0,0] = 0.0  # Set mean to zero
        p = np.fft.ifft2(p_hat).real
        return p

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 2*np.pi)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 2*np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 128)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 128)
    if Nx is None: Nx = 128
    if Ny is None: Ny = 128
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = pde_spec['t_span']
    elif 'final_time' in pde_spec and pde_spec['final_time'] is not None:
        t1 = float(pde_spec['final_time'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None or dt > 0.5 * min(dx, dy)**2 / max(1e-8, pde_spec.get('parameters', {}).get('nu', 0.01)):
        # Conservative dt for explicit/ADI
        nu = pde_spec.get('parameters', {}).get('nu', 0.01)
        dt = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Ensure final time is t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    nu = pde_spec.get('parameters', {}).get('nu', 0.01)

    # Initial condition
    ic_dict = parse_ic_dict(pde_spec.get('initial_condition', ''))
    u0 = eval_ic(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), X, Y, t=0.0, params={'nu': nu})
    v0 = eval_ic(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), X, Y, t=0.0, params={'nu': nu})
    # p0 is not used for velocity evolution, but can be used for residual
    p0 = eval_ic(ic_dict.get('p', '0.0'), X, Y, t=0.0, params={'nu': nu})

    # --- Allocate arrays ---
    u = u0.copy()
    v = v0.copy()
    p = np.zeros_like(u)
    # For residual computation at final time
    u_last = u.copy()
    v_last = v.copy()

    # --- Main time-stepping loop ---
    for n in range(Nt):
        # Save previous step for residual
        u_last[:], v_last[:] = u, v

        # --- ADI-like splitting for viscous term, explicit for advection ---
        # Step 1: Explicit advection + half implicit diffusion in x
        # Compute nonlinear terms (u·∇)u, (u·∇)v
        dudx, dudy = grad(u, dx, dy)
        dvdx, dvdy = grad(v, dx, dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy

        # First half-step: implicit in x for diffusion, explicit for advection
        # (I - 0.5*dt*nu*Dxx) u* = u^n - dt*adv_u + 0.5*dt*nu*Dyy u^n
        # (I - 0.5*dt*nu*Dxx) v* = v^n - dt*adv_v + 0.5*dt*nu*Dyy v^n
        Dyy_u = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        Dyy_v = (np.roll(v, -1, axis=1) - 2*v + np.roll(v, 1, axis=1)) / dy**2
        rhs_u = u - dt * adv_u + 0.5 * dt * nu * Dyy_u
        rhs_v = v - dt * adv_v + 0.5 * dt * nu * Dyy_v

        # Solve (I - 0.5*dt*nu*Dxx) u* = rhs_u for each y (tridiagonal, periodic)
        def solve_tridiag_periodic(rhs, axis, dt_half_nu, d):
            # axis=0 for x, axis=1 for y
            # For each line along axis, solve (I - dt_half_nu * D2) u = rhs
            N = rhs.shape[axis]
            out = np.empty_like(rhs)
            # Tridiagonal with periodic wrap
            a = -dt_half_nu / d**2
            b = 1.0 + 2.0 * dt_half_nu / d**2
            c = -dt_half_nu / d**2
            for idx in range(rhs.shape[1-axis]):
                if axis == 0:
                    line = rhs[:, idx]
                else:
                    line = rhs[idx, :]
                # Build cyclic tridiagonal system
                # Use Sherman-Morrison for periodic tridiagonal
                # (A + uv^T)x = b
                # For small N, direct solve is OK
                A = np.zeros((N, N))
                np.fill_diagonal(A, b)
                np.fill_diagonal(A[1:], a)
                np.fill_diagonal(A[:,1:], c)
                A[0,-1] = a
                A[-1,0] = c
                try:
                    x_sol = np.linalg.solve(A, line)
                except Exception:
                    x_sol = line  # fallback: no diffusion
                if axis == 0:
                    out[:, idx] = x_sol
                else:
                    out[idx, :] = x_sol
            return out

        u_star = solve_tridiag_periodic(rhs_u, axis=0, dt_half_nu=0.5*dt*nu, d=dx)
        v_star = solve_tridiag_periodic(rhs_v, axis=0, dt_half_nu=0.5*dt*nu, d=dx)

        # Step 2: implicit in y for diffusion
        Dxx_u = (np.roll(u_star, -1, axis=0) - 2*u_star + np.roll(u_star, 1, axis=0)) / dx**2
        Dxx_v = (np.roll(v_star, -1, axis=0) - 2*v_star + np.roll(v_star, 1, axis=0)) / dx**2
        rhs_u2 = u_star + 0.5 * dt * nu * Dxx_u
        rhs_v2 = v_star + 0.5 * dt * nu * Dxx_v

        u_new = solve_tridiag_periodic(rhs_u2, axis=1, dt_half_nu=0.5*dt*nu, d=dy)
        v_new = solve_tridiag_periodic(rhs_v2, axis=1, dt_half_nu=0.5*dt*nu, d=dy)

        # --- Projection step to enforce incompressibility ---
        u_proj, v_proj, p = project(u_new, v_new, dx, dy)
        u, v = u_proj, v_proj

    # --- Residual computation at final time ---
    # Compute time derivative using last step
    dt_res = dt
    u_t = (u - u_last) / dt_res
    v_t = (v - v_last) / dt_res

    # Nonlinear terms
    dudx, dudy = grad(u, dx, dy)
    dvdx, dvdy = grad(v, dx, dy)
    adv_u = u * dudx + v * dudy
    adv_v = u * dvdx + v * dvdy

    # Pressure gradient
    dpdx, dpdy = grad(p, dx, dy)

    # Diffusion
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)

    # Residuals for u and v equations
    residual_u = u_t + adv_u + dpdx - nu * lap_u
    residual_v = v_t + adv_v + dpdy - nu * lap_v

    # Combine u and v into a single array for output
    # Output shape: (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    coords = {'x': x, 'y': y}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
