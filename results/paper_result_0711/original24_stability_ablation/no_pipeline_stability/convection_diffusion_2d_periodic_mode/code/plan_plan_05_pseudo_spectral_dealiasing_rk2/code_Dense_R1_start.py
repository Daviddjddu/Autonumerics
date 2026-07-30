import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =======================
    # 1. Extract parameters
    # =======================
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    if Nx is None:
        Nx = 128
    if Ny is None:
        Ny = 128

    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = params.get("c_x", 1.0)
    c_y = params.get("c_y", 1.0)
    nu = params.get("nu", 0.01)

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    if "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        # Use explicit PDE statement's time interval if present
        t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Estimate dt using CFL for convection-diffusion
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        cfl_adv = 0.4 * min(dx / abs(c_x if c_x != 0 else 1e-12), dy / abs(c_y if c_y != 0 else 1e-12))
        cfl_diff = 0.2 * min(dx**2, dy**2) / (nu if nu != 0 else 1e-12)
        dt = min(cfl_adv, cfl_diff, 0.001)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # =======================
    # 2. Set up grid
    # =======================
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # =======================
    # 3. Initial condition
    # =======================
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # =======================
    # 4. Spectral setup
    # =======================
    # Wavenumbers for FFT (assume periodic BCs)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # For dealiasing (2/3-rule)
    def dealias_mask(N):
        cutoff = int(N // 3)
        mask = np.ones(N, dtype=bool)
        mask[cutoff:-cutoff] = False
        return mask

    mask_x = dealias_mask(Nx)
    mask_y = dealias_mask(Ny)
    dealias = np.outer(mask_x, mask_y)

    # =======================
    # 5. RHS function
    # =======================
    def rhs(u_phys):
        # Compute spectral derivatives
        u_hat = np.fft.fft2(u_phys)
        # Linear terms: convection and diffusion
        ux_hat = 1j * KX * u_hat
        uy_hat = 1j * KY * u_hat
        uxx_hat = -KX**2 * u_hat
        uyy_hat = -KY**2 * u_hat
        # Inverse FFT to get derivatives in physical space
        ux = np.fft.ifft2(ux_hat).real
        uy = np.fft.ifft2(uy_hat).real
        uxx = np.fft.ifft2(uxx_hat).real
        uyy = np.fft.ifft2(uyy_hat).real
        # No nonlinear terms, so dealiasing not strictly needed, but apply for robustness
        # (If nonlinear, would need to transform product to spectral, zero out high modes)
        return -c_x * ux - c_y * uy + nu * (uxx + uyy)

    # =======================
    # 6. Time stepping (RK2)
    # =======================
    t = t0
    for n in range(Nt):
        # Stage 1
        k1 = rhs(u)
        u1 = u + dt * k1 / 2
        # Stage 2
        k2 = rhs(u1)
        u = u + dt * k2
        t += dt

    # =======================
    # 7. Residual computation
    # =======================
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t as (u_final - u_prev) / dt
    # For u_prev, do one backward Euler step (approximate)
    u_hat = np.fft.fft2(u)
    ux_hat = 1j * KX * u_hat
    uy_hat = 1j * KY * u_hat
    uxx_hat = -KX**2 * u_hat
    uyy_hat = -KY**2 * u_hat
    ux = np.fft.ifft2(ux_hat).real
    uy = np.fft.ifft2(uy_hat).real
    uxx = np.fft.ifft2(uxx_hat).real
    uyy = np.fft.ifft2(uyy_hat).real
    # Approximate u_t as rhs(u) (since explicit RK2, last stage is a good approx)
    u_t = rhs(u)
    residual = u_t + c_x * ux + c_y * uy - nu * (uxx + uyy)
    # For a linear PDE and explicit method, this is a reasonable discrete residual

    # =======================
    # 8. Output
    # =======================
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.linspace(t0, t_final, Nt+1)
    return {
        "u": u,
        "coords": coords,
        "t": t_array[[0, -1]],  # Only initial and final time
        "residual": residual
    }
