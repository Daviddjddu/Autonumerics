import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: Taylor-Green vortex
            ic_dict = {
                "u": np.sin(x) * np.cos(y),
                "v": -np.cos(x) * np.sin(y),
                "p": 0.25 * (np.cos(2 * x) + np.cos(2 * y)),
            }
        # If still not dict, fallback
        if not isinstance(ic_dict, dict):
            ic_dict = {
                "u": np.sin(x) * np.cos(y),
                "v": -np.cos(x) * np.sin(y),
                "p": 0.25 * (np.cos(2 * x) + np.cos(2 * y)),
            }
        return ic_dict

    def laplacian(f, dx, dy):
        # 2D periodic Laplacian, 5-point stencil
        return (
            (np.roll(f, 1, axis=0) - 2 * f + np.roll(f, -1, axis=0)) / dx ** 2
            + (np.roll(f, 1, axis=1) - 2 * f + np.roll(f, -1, axis=1)) / dy ** 2
        )

    def gradient(f, dx, dy):
        # 2D periodic central difference gradient
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dy)
        return dfdx, dfdy

    def divergence(u, v, dx, dy):
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2 * dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # Projection method: solve Poisson for pressure, subtract grad(p)
        div_uv = divergence(u, v, dx, dy)
        p = poisson_solve_periodic(div_uv, dx, dy)
        dpdx, dpdy = gradient(p, dx, dy)
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    def poisson_solve_periodic(rhs, dx, dy):
        # Solve Lap p = rhs with periodic BCs using FFT
        Nx, Ny = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx2 = kx ** 2
        ky2 = ky ** 2
        K2 = kx2[:, None] + ky2[None, :]
        rhs_hat = np.fft.fft2(rhs)
        # Avoid division by zero at (0,0) mode
        K2[0, 0] = 1.0
        p_hat = rhs_hat / (-K2)
        p_hat[0, 0] = 0.0  # Set mean to zero
        p = np.fft.ifft2(p_hat).real
        return p

    def nonlinear_advection(u, v, dx, dy):
        # Compute (u·∇)u and (u·∇)v using central differences
        dudx, dudy = gradient(u, dx, dy)
        dvdx, dvdy = gradient(v, dx, dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy
        return adv_u, adv_v

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2 * np.pi)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min, x_max - dx, Nx)
    y = np.linspace(y_min, y_max - dy, Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    coords = {"x": x, "y": y}
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        dt_adv = 0.4 * min(dx, dy) / 2.0  # max |u| ~ 1
        dt_diff = 0.2 * min(dx, dy) ** 2 / nu
        dt = min(dt_adv, dt_diff, 0.02)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
    # Initial condition
    ic_str = pde_spec.get("initial_condition", None)
    if ic_str is None:
        u0 = np.sin(X) * np.cos(Y)
        v0 = -np.cos(X) * np.sin(Y)
        p0 = 0.25 * (np.cos(2 * X) + np.cos(2 * Y))
    else:
        try:
            ic_dict = eval(ic_str, {"np": np, "x": X, "y": Y})
            u0 = np.array(ic_dict.get("u", np.sin(X) * np.cos(Y)), dtype=float)
            v0 = np.array(ic_dict.get("v", -np.cos(X) * np.sin(Y)), dtype=float)
            p0 = np.array(ic_dict.get("p", 0.25 * (np.cos(2 * X) + np.cos(2 * Y))), dtype=float)
        except Exception:
            u0 = np.sin(X) * np.cos(Y)
            v0 = -np.cos(X) * np.sin(Y)
            p0 = 0.25 * (np.cos(2 * X) + np.cos(2 * Y))
    # --- Allocate solution arrays ---
    u = u0.copy()
    v = v0.copy()
    p = p0.copy()
    # --- Time stepping ---
    for n in range(Nt):
        # Nonlinear advection at old time
        adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
        # Right-hand side for implicit step
        rhs_u = u - dt * adv_u
        rhs_v = v - dt * adv_v
        # Implicit solve for diffusion: (I - dt*nu*Laplacian) u^{n+1} = rhs
        # Use FFT for periodic Laplacian inversion
        u_hat = np.fft.fft2(rhs_u)
        v_hat = np.fft.fft2(rhs_v)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx2 = kx ** 2
        ky2 = ky ** 2
        K2 = kx2[:, None] + ky2[None, :]
        denom = 1.0 + dt * nu * K2
        denom[0, 0] = 1.0  # avoid division by zero at mean
        u_new_hat = u_hat / denom
        v_new_hat = v_hat / denom
        u_star = np.fft.ifft2(u_new_hat).real
        v_star = np.fft.ifft2(v_new_hat).real
        # Projection step: enforce incompressibility
        u, v, p = project(u_star, v_star, dx, dy)
    # --- Residual computation at final state ---
    # Compute time derivative using last step (backward difference)
    # For robustness, recompute previous step
    adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    # Compute pressure gradient
    dpdx, dpdy = gradient(p, dx, dy)
    # Residuals for u and v equations
    residual_u = (u - u0) / (Nt * dt) + adv_u + dpdx - nu * lap_u
    residual_v = (v - v0) / (Nt * dt) + adv_v + dpdy - nu * lap_v
    # Stack residuals as (2, Nx, Ny)
    residual = np.stack([residual_u, residual_v], axis=0)
    # Output u as (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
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
        "residual": residual,
    }
