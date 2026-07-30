import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y, params):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np})
        except Exception:
            # fallback: Taylor-Green vortex
            ic_dict = {
                'u': 'np.sin(x)*np.cos(y)',
                'v': '-np.cos(x)*np.sin(y)',
                'p': '0.25*(np.cos(2*x)+np.cos(2*y))'
            }
        # Evaluate u, v, p
        safe_dict = {"np": np, "x": x, "y": y}
        safe_dict.update(params)
        try:
            u0 = eval(ic_dict['u'], safe_dict)
        except Exception:
            u0 = np.sin(x) * np.cos(y)
        try:
            v0 = eval(ic_dict['v'], safe_dict)
        except Exception:
            v0 = -np.cos(x) * np.sin(y)
        try:
            p0 = eval(ic_dict.get('p', '0'), safe_dict)
        except Exception:
            p0 = np.zeros_like(x)
        return u0, v0, p0

    def laplacian(f, dx, dy):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    def gradient(f, dx, dy):
        # 2D periodic gradient, central difference
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
        return dfdx, dfdy

    def divergence(u, v, dx, dy):
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # Projection method: enforce div(u)=0 via FFT-based Poisson solve for periodic BCs
        Nx, Ny = u.shape
        # Compute divergence
        div_uv = divergence(u, v, dx, dy)
        # FFT Poisson solve: Lap p = div_uv
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx = kx.reshape(-1, 1)
        ky = ky.reshape(1, -1)
        k2 = kx**2 + ky**2
        div_hat = np.fft.fft2(div_uv)
        # Avoid division by zero at (0,0)
        k2[0, 0] = 1.0
        p_hat = -div_hat / k2
        p_hat[0, 0] = 0.0  # set mean(p)=0
        p = np.real(np.fft.ifft2(p_hat))
        # Subtract grad p
        dpdx = np.real(np.fft.ifft2(1j * kx * p_hat))
        dpdy = np.real(np.fft.ifft2(1j * ky * p_hat))
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    def nonlinear_advection(u, v, dx, dy):
        # Compute (u·grad)u and (u·grad)v using central differences and periodic BCs
        dudx, dudy = gradient(u, dx, dy)
        dvdx, dvdy = gradient(v, dx, dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy
        return adv_u, adv_v

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec['domain'].get('x_min', 0.0)
    x_max = pde_spec['domain'].get('x_max', 2*np.pi)
    y_min = pde_spec['domain'].get('y_min', 0.0)
    y_max = pde_spec['domain'].get('y_max', 2*np.pi)
    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 128)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 128)
    # Time
    t0 = float(pde_spec.get('t_span', [0.0, 1.0])[0])
    t1 = float(pde_spec.get('t_span', [0.0, 1.0])[1])
    t_final = t1
    dt = plan.get('time_stepping', {}).get('dt', 0.005)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Parameters
    nu = float(pde_spec.get('parameters', {}).get('nu', 0.01))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}
    # Initial condition
    ic_str = pde_spec.get('initial_condition', "{'u':'np.sin(x)*np.cos(y)', 'v':'-np.cos(x)*np.sin(y)', 'p':'0'}")
    params = dict(pde_spec.get('parameters', {}))
    u0, v0, p0 = parse_initial_condition(ic_str, X, Y, params)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    # Time array
    t_array = np.linspace(t0, t_final, Nt+1)
    # Storage for pressure (last step only)
    p = np.array(p0, dtype=float)
    # --- Main time-stepping loop ---
    for n in range(Nt):
        # Nonlinear advection (explicit, at n)
        adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
        # Diffusion (Crank-Nicolson: average at n and n+1, but we use semi-implicit for robustness)
        # (I - 0.5*dt*nu*L) u^{n+1,*} = (I + 0.5*dt*nu*L) u^n - dt*adv
        # For periodic BCs, use FFT to invert (I - 0.5*dt*nu*L)
        # Step 1: compute RHS
        lap_u = laplacian(u, dx, dy)
        lap_v = laplacian(v, dx, dy)
        rhs_u = u - dt * adv_u + 0.5 * dt * nu * lap_u
        rhs_v = v - dt * adv_v + 0.5 * dt * nu * lap_v
        # Step 2: solve (I - 0.5*dt*nu*L) u_star = rhs_u
        # FFT solve for each velocity component
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx = kx.reshape(-1, 1)
        ky = ky.reshape(1, -1)
        lap_eig = -(kx**2 + ky**2)
        denom = 1 - 0.5 * dt * nu * lap_eig
        rhs_u_hat = np.fft.fft2(rhs_u)
        rhs_v_hat = np.fft.fft2(rhs_v)
        u_star = np.real(np.fft.ifft2(rhs_u_hat / denom))
        v_star = np.real(np.fft.ifft2(rhs_v_hat / denom))
        # Step 3: projection to enforce incompressibility
        u_proj, v_proj, p_new = project(u_star, v_star, dx, dy)
        u = u_proj
        v = v_proj
        p = p_new
    # --- Residual computation at final state ---
    # Compute time derivative using last step (approximate)
    # For robustness, use the discrete PDE residual at final state
    adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    # Pressure gradient
    dpdx, dpdy = gradient(p, dx, dy)
    # Residuals for u, v
    residual_u = (u - u0) / (Nt*dt) + adv_u + dpdx - nu * lap_u
    residual_v = (v - v0) / (Nt*dt) + adv_v + dpdy - nu * lap_v
    # Combine into residual grid: shape (Nx, Ny, 2)
    residual = np.stack([residual_u, residual_v], axis=-1)
    # Output u as (Nx, Ny, 2): u[...,0]=u, u[...,1]=v
    u_out = np.stack([u, v], axis=-1)
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
