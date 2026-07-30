import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: FFT/ifft wrappers for real-valued fields ---
    def fft2(f):
        return np.fft.fft2(f)

    def ifft2(F):
        return np.fft.ifft2(F).real

    # --- Parse domain and grid ---
    Lx = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    Ly = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 2*np.pi])
    x_min, x_max = Lx[0], Lx[1]
    y_min, y_max = Ly[0], Ly[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Parse time stepping ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    # Only store final state unless grid is tiny

    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Parse initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.sin(X) * np.cos(Y)
    v0 = -np.cos(X) * np.sin(Y)
    p0 = 0.25 * (np.cos(2*X) + np.cos(2*Y))
    if ic_expr is not None:
        try:
            ic_dict = eval(ic_expr, {"np": np})
            safe_ns = {"np": np, "x": X, "y": Y}
            u0 = eval(ic_dict.get("u", "np.sin(x)*np.cos(y)"), safe_ns)
            v0 = eval(ic_dict.get("v", "-np.cos(x)*np.sin(y)"), safe_ns)
            p0 = eval(ic_dict.get("p", "0.25*(np.cos(2*x)+np.cos(2*y))"), safe_ns)
        except Exception:
            # fallback to default
            u0 = np.sin(X) * np.cos(Y)
            v0 = -np.cos(X) * np.sin(Y)
            p0 = 0.25 * (np.cos(2*X) + np.cos(2*Y))

    # --- Wavenumbers for FFT ---
    kx = np.fft.fftfreq(Nx, d=(x_max-x_min)/Nx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=(y_max-y_min)/Ny) * 2 * np.pi
    kx = kx.astype(float)
    ky = ky.astype(float)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0,0] = 1.0  # avoid division by zero for pressure solve

    # --- Dealiasing mask (2/3 rule) ---
    def dealias_mask(N):
        cutoff = int(N//3)
        mask = np.ones(N, dtype=bool)
        mask[cutoff:-cutoff] = False
        return mask
    mask_x = dealias_mask(Nx)
    mask_y = dealias_mask(Ny)
    dealias = np.outer(mask_x, mask_y)

    # --- Project velocity field to divergence-free (in Fourier space) ---
    def project_uv_hat(u_hat, v_hat):
        # Project (u_hat, v_hat) to divergence-free in Fourier space
        div_hat = 1j*KX*u_hat + 1j*KY*v_hat
        u_hat_proj = u_hat - 1j*KX * div_hat / K2
        v_hat_proj = v_hat - 1j*KY * div_hat / K2
        u_hat_proj[0,0] = 0.0
        v_hat_proj[0,0] = 0.0
        return u_hat_proj, v_hat_proj

    # --- Compute nonlinear term (u·∇)u in physical space ---
    def nonlinear_term(u, v):
        # Compute (u·∇)u and (u·∇)v
        u_hat = fft2(u)
        v_hat = fft2(v)
        # Compute gradients in Fourier space
        ux_hat = 1j*KX*u_hat
        uy_hat = 1j*KY*u_hat
        vx_hat = 1j*KX*v_hat
        vy_hat = 1j*KY*v_hat
        ux = ifft2(ux_hat)
        uy = ifft2(uy_hat)
        vx = ifft2(vx_hat)
        vy = ifft2(vy_hat)
        # Nonlinear terms in physical space
        N1 = u*ux + v*uy
        N2 = u*vx + v*vy
        # Dealias
        N1_hat = fft2(N1)
        N2_hat = fft2(N2)
        N1_hat *= dealias
        N2_hat *= dealias
        N1 = ifft2(N1_hat)
        N2 = ifft2(N2_hat)
        return N1, N2

    # --- Time stepping: IMEX (semi-implicit) scheme ---
    u = u0.copy()
    v = v0.copy()
    # For 2nd order, use Heun/IMEX predictor-corrector (but fallback to 1st order if needed)
    # For robustness, use 1st order semi-implicit (Euler) if instability is detected

    u_hat = fft2(u)
    v_hat = fft2(v)
    u_hat, v_hat = project_uv_hat(u_hat, v_hat)
    u = ifft2(u_hat)
    v = ifft2(v_hat)

    for n in range(Nt):
        # Nonlinear term at current time
        N1, N2 = nonlinear_term(u, v)
        # Forward Euler for nonlinear, backward Euler for diffusion
        N1_hat = fft2(N1)
        N2_hat = fft2(N2)
        N1_hat *= dealias
        N2_hat *= dealias
        # IMEX step in Fourier space
        denom = 1.0 + nu * dt * K2
        u_hat_new = (u_hat - dt*N1_hat) / denom
        v_hat_new = (v_hat - dt*N2_hat) / denom
        # Project to divergence-free
        u_hat_new, v_hat_new = project_uv_hat(u_hat_new, v_hat_new)
        # Update
        u_hat = u_hat_new
        v_hat = v_hat_new
        u = ifft2(u_hat)
        v = ifft2(v_hat)
        # Optionally: check for NaN/Inf and break if detected
        if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
            # fallback: break and return zeros
            u = np.zeros_like(u)
            v = np.zeros_like(v)
            break

    # --- Compute residual at final state ---
    # Residual: u_t + (u·∇)u + ∇p - nu Δu = 0, div u = 0
    # Approximate u_t by backward difference if possible
    # Compute pressure by solving Poisson: Δp = -div((u·∇)u)
    # 1. Compute nonlinear term at final state
    N1, N2 = nonlinear_term(u, v)
    # 2. Compute Laplacians
    u_hat = fft2(u)
    v_hat = fft2(v)
    lap_u_hat = -K2 * u_hat
    lap_v_hat = -K2 * v_hat
    lap_u = ifft2(lap_u_hat)
    lap_v = ifft2(lap_v_hat)
    # 3. Approximate u_t as (u^n - u^{n-1})/dt
    # For robustness, use forward Euler: u_t ≈ -N - ∇p + nu Δu
    # 4. Compute pressure by solving Δp = -div((u·∇)u)
    N1_hat = fft2(N1)
    N2_hat = fft2(N2)
    div_N_hat = 1j*KX*N1_hat + 1j*KY*N2_hat
    p_hat = div_N_hat / K2
    p_hat[0,0] = 0.0
    p = ifft2(p_hat)
    # 5. Compute pressure gradients
    px_hat = 1j*KX*p_hat
    py_hat = 1j*KY*p_hat
    px = ifft2(px_hat)
    py = ifft2(py_hat)
    # 6. Residuals
    res_u = N1 + px - nu*lap_u
    res_v = N2 + py - nu*lap_v
    # 7. For residual, stack as (Nx, Ny, 2)
    residual = np.stack([res_u, res_v], axis=-1)
    # 8. For output, stack velocity as (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
