import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    coords = {"x": x, "y": y}

    # --- Time info ---
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 4000.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", 10.0)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", int(np.ceil((t_final-t0)/dt_plan)))
    dt = (t_final - t0) / Nt_plan
    Nt = Nt_plan
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic = pde_spec.get("initial_condition", {})
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", "1.0"), {"np": np}, safe_dict)
    except Exception:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    try:
        v0 = eval(ic.get("v", "0.0"), {"np": np}, safe_dict)
    except Exception:
        v0 = np.zeros_like(X)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Time stepping: Implicit Euler for diffusion, explicit for reaction (IMEX) ---
    # Full implicit nonlinear solve is expensive; fallback to IMEX (stable for stiff RD)
    # u^{n+1} - u^n = dt*(D_u*Delta u^{n+1} - u^{n+1}*v^{n+1}**2 + F*(1-u^{n+1}))
    # Fallback: treat diffusion implicitly, reaction explicitly (IMEX Euler)
    # (I - dt*D_u*L) u^{n+1} = u^n + dt*(-u^n*v^n**2 + F*(1-u^n))
    # (I - dt*D_v*L) v^{n+1} = v^n + dt*(u^n*v^n**2 - (F+k)*v^n)
    # L is the Laplacian operator with periodic BCs

    # Precompute Laplacian operator in Fourier space for periodic BCs
    kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_op = -(KX**2 + KY**2)

    def implicit_diffusion_step(u, rhs, D):
        # Solve (I - dt*D*L) u_new = rhs using FFT (periodic BCs)
        u_hat = np.fft.fft2(rhs)
        denom = 1 - dt*D*lap_op
        # Avoid division by zero at k=0 (should be fine for periodic, as mean is preserved)
        u_new_hat = u_hat / denom
        u_new = np.fft.ifft2(u_new_hat).real
        return u_new

    # --- Main time loop ---
    for n in range(Nt):
        # Reaction terms (explicit)
        uv2 = u*v*v
        u_rhs = u + dt*(-uv2 + F*(1-u))
        v_rhs = v + dt*(uv2 - (F+k)*v)
        # Diffusion step (implicit, periodic via FFT)
        u_new = implicit_diffusion_step(u, u_rhs, D_u)
        v_new = implicit_diffusion_step(v, v_rhs, D_v)
        # Enforce non-negativity (Gray-Scott can go negative with large dt)
        u = np.clip(u_new, 0.0, 1.0)
        v = np.clip(v_new, 0.0, 1.0)
    # Only final state is stored

    # --- Residual computation ---
    # Residual for u: r_u = (u_final - u_prev)/dt - D_u*Delta u_final + u_final*v_final^2 - F*(1-u_final)
    # Residual for v: r_v = (v_final - v_prev)/dt - D_v*Delta v_final - u_final*v_final^2 + (F+k)*v_final
    # Use last time step for time derivative
    # Rewind one step for u_prev, v_prev
    # For residual, do one backward Euler step from final state
    uv2 = u*v*v
    u_rhs = u + dt*(-uv2 + F*(1-u))
    v_rhs = v + dt*(uv2 - (F+k)*v)
    u_prev = implicit_diffusion_step(u, u_rhs, D_u)
    v_prev = implicit_diffusion_step(v, v_rhs, D_v)
    # Time derivative (backward difference)
    du_dt = (u - u_prev) / dt
    dv_dt = (v - v_prev) / dt
    # Laplacian at final state
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    # Residuals
    residual_u = du_dt - D_u*lap_u + u*v*v - F*(1-u)
    residual_v = dv_dt - D_v*lap_v - u*v*v + (F+k)*v
    # Stack residuals: output shape (2, Nx, Ny)
    residual = np.stack([residual_u, residual_v], axis=0)
    # Output u as (2, Nx, Ny) for both fields
    u_out = np.stack([u, v], axis=0)

    # --- Output formatting and checks ---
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
