import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", params.get("cx", 0.0)))
    c_y = float(params.get("c_y", params.get("cy", 0.0)))
    nu = float(params.get("nu", 0.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min = float(x_min)
    x_max = float(x_max)
    y_min = float(y_min)
    y_max = float(y_max)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    Nx = int(plan.get("Nx", plan.get("nx", 64)) if isinstance(plan, dict) else 64)
    Ny = int(plan.get("Ny", plan.get("ny", 64)) if isinstance(plan, dict) else 64)
    Nx = max(Nx, 16)
    Ny = max(Ny, 16)

    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny

    x = x_min + dx * np.arange(Nx)
    y = y_min + dy * np.arange(Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    ic_expr = pde_spec.get("initial_condition", "0.0")
    safe_globals = {"np": np, "__builtins__": {}}
    safe_locals = {"x": X, "y": Y, "X": X, "Y": Y, "pi": np.pi}
    u0 = eval(ic_expr, safe_globals, safe_locals)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full((Nx, Ny), float(u0), dtype=float)
    if u0.shape != (Nx, Ny):
        u0 = np.broadcast_to(u0, (Nx, Ny)).astype(float).copy()

    max_cfl_speed = abs(c_x) / dx + abs(c_y) / dy
    diff_rate = 2.0 * nu * (1.0 / dx**2 + 1.0 / dy**2) if nu > 0 else 0.0
    stable_rate = max_cfl_speed + diff_rate
    if stable_rate > 0:
        dt_suggest = 0.35 / stable_rate
    else:
        dt_suggest = max(tf - t0, 1.0)

    if isinstance(plan, dict) and ("nt" in plan or "Nt" in plan):
        Nt = int(plan.get("nt", plan.get("Nt")))
        Nt = max(Nt, 2)
    else:
        Nt = int(np.ceil(max(tf - t0, 0.0) / dt_suggest)) + 1
        Nt = max(Nt, 2)
        Nt = min(max(Nt, 51), 401)

    t = np.linspace(t0, tf, Nt)
    t[-1] = tf

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")

    lam = -1j * (c_x * KX + c_y * KY) - nu * (KX**2 + KY**2)
    U0_hat = np.fft.fft2(u0)

    u = np.empty((Nt, Nx, Ny), dtype=float)
    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        tau = tn - t0
        U_hat = U0_hat * np.exp(lam * tau)
        un = np.fft.ifft2(U_hat).real
        u[n] = un

        ut = np.fft.ifft2(lam * U_hat).real
        ux = np.fft.ifft2(1j * KX * U_hat).real
        uy = np.fft.ifft2(1j * KY * U_hat).real
        lap = np.fft.ifft2(-(KX**2 + KY**2) * U_hat).real
        residual[n] = ut + c_x * ux + c_y * uy - nu * lap

    coords = {
        "t": t,
        "x": x,
        "y": y,
        "X": X,
        "Y": Y
    }

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
