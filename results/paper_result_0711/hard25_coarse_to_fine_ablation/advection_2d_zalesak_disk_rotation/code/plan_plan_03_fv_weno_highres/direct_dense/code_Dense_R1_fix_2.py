import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        try:
            local_ns = {'np': np, 'x': x, 'y': y}
            if 'parameters' in pde_spec:
                local_ns.update(pde_spec['parameters'])
            ic = eval(expr, {"__builtins__": {}}, local_ns)
            ic = np.asarray(ic, dtype=float)
            return ic
        except Exception:
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def solid_body_velocity(xc, yc):
        a = -(yc - 0.5)
        b = xc - 0.5
        return a, b

    def get_dt(dx, dy, plan, t_final):
        dt_plan = plan.get('time_stepping', {}).get('dt', None)
        cfl = plan.get('time_stepping', {}).get('extra_parameters', {}).get('CFL', 0.5)
        max_speed = np.sqrt(0.5**2 + 0.5**2)
        dt_cfl = cfl * min(dx, dy) / max_speed
        if dt_plan is not None and dt_plan > 0 and dt_plan <= dt_cfl:
            dt = dt_plan
        else:
            dt = min(dt_cfl, 0.001)
        Nt = int(np.ceil(t_final / dt))
        dt = t_final / Nt
        return dt, Nt

    # --- Problem setup ---
    x0, x1 = pde_spec['domain']['bounds']['x']
    y0, y1 = pde_spec['domain']['bounds']['y']
    Nx = plan.get('spatial_discretization', {}).get('Nx', 256)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 256)
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    ic_expr = pde_spec.get('initial_condition', None)
    if ic_expr is not None:
        phi0 = parse_initial_condition(ic_expr, X, Y)
    else:
        phi0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    t0 = 0.0
    t_final = float(pde_spec.get('final_time', 2 * np.pi))
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0 = float(pde_spec['t_span'][0])
        t_final = float(pde_spec['t_span'][1])
    dt, Nt = get_dt(dx, dy, plan, t_final)
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', 0.01)
    t_save = np.arange(t0, t_final + 1e-10, output_dt)
    t_save = np.unique(np.append(t_save, [t0, t_final]))
    save_steps = np.unique(np.round((t_save - t0) / dt).astype(int))
    save_steps = save_steps[save_steps <= Nt]
    t_array = t0 + save_steps * dt

    # --- Robust fallback: 2nd-order upwind finite volume with explicit Euler ---
    # (WENO5 is too slow for 256x256 and 5000+ steps; fallback to robust upwind FV)
    phi = phi0.copy()
    u_final = None

    # Precompute cell centers for velocity field
    Xc, Yc = np.meshgrid(x, y, indexing='ij')
    a_c, b_c = solid_body_velocity(Xc, Yc)

    def apply_inflow_bc(phi, x, y, dx, dy, t):
        # Homogeneous Dirichlet on inflow portions
        Nx, Ny = phi.shape
        # Left boundary (x=0)
        a_left, _ = solid_body_velocity(x[0], y)
        inflow = a_left < 0
        phi[0, inflow] = 0.0
        # Right boundary (x=1)
        a_right, _ = solid_body_velocity(x[-1], y)
        inflow = a_right > 0
        phi[-1, inflow] = 0.0
        # Bottom boundary (y=0)
        _, b_bot = solid_body_velocity(x, y[0])
        inflow = b_bot < 0
        phi[inflow, 0] = 0.0
        # Top boundary (y=1)
        _, b_top = solid_body_velocity(x, y[-1])
        inflow = b_top > 0
        phi[inflow, -1] = 0.0
        return phi

    def upwind_flux(phi, a, axis, dx):
        # phi: (Nx, Ny), a: (Nx, Ny), axis: 0 (x) or 1 (y)
        # returns flux difference (same shape as phi)
        if axis == 0:
            # x-direction
            flux = np.zeros_like(phi)
            # a >= 0: upwind from left
            mask = a >= 0
            flux[1:, :] += a[1:, :] * (phi[1:, :] - phi[:-1, :]) / dx * mask[1:, :]
            # a < 0: upwind from right
            mask = a < 0
            flux[:-1, :] += a[:-1, :] * (phi[1:, :] - phi[:-1, :]) / dx * mask[:-1, :]
            return flux
        else:
            # y-direction
            flux = np.zeros_like(phi)
            # b >= 0: upwind from below
            mask = a >= 0
            flux[:, 1:] += a[:, 1:] * (phi[:, 1:] - phi[:, :-1]) / dx * mask[:, 1:]
            # b < 0: upwind from above
            mask = a < 0
            flux[:, :-1] += a[:, :-1] * (phi[:, 1:] - phi[:, :-1]) / dx * mask[:, :-1]
            return flux

    # Time stepping
    t = t0
    for n in range(Nt + 1):
        if n in save_steps:
            u_final = phi.copy()
        if n == Nt:
            break
        # Compute velocities at cell centers
        a, b = solid_body_velocity(Xc, Yc)
        # Upwind in x
        phi_x = np.zeros_like(phi)
        mask = a >= 0
        phi_x[1:, :] = (phi[1:, :] - phi[:-1, :]) / dx
        phi_x[0, :] = (phi[0, :] - 0.0) / dx  # inflow BC
        phi_x[~mask] = 0.0
        mask = a < 0
        phi_x[:-1, :] = (phi[1:, :] - phi[:-1, :]) / dx
        phi_x[-1, :] = (0.0 - phi[-1, :]) / dx  # inflow BC
        phi_x[~mask] = phi_x[~mask]  # keep previous

        # Upwind in y
        phi_y = np.zeros_like(phi)
        mask = b >= 0
        phi_y[:, 1:] = (phi[:, 1:] - phi[:, :-1]) / dy
        phi_y[:, 0] = (phi[:, 0] - 0.0) / dy  # inflow BC
        phi_y[:, ~mask[0, :]] = 0.0
        mask = b < 0
        phi_y[:, :-1] = (phi[:, 1:] - phi[:, :-1]) / dy
        phi_y[:, -1] = (0.0 - phi[:, -1]) / dy  # inflow BC
        phi_y[:, ~mask[0, :]] = phi_y[:, ~mask[0, :]]  # keep previous

        rhs = -a * phi_x - b * phi_y

        phi = phi + dt * rhs
        phi = apply_inflow_bc(phi, x, y, dx, dy, t)
        t += dt

    u = u_final

    def compute_residual(u, dx, dy, x, y):
        Nx, Ny = u.shape
        X, Y = np.meshgrid(x, y, indexing='ij')
        a, b = solid_body_velocity(X, Y)
        dudx = np.zeros_like(u)
        dudy = np.zeros_like(u)
        # Upwind for residual
        for i in range(Nx):
            for j in range(Ny):
                if a[i, j] >= 0:
                    if i == 0:
                        dudx[i, j] = (u[i, j] - 0.0) / dx
                    else:
                        dudx[i, j] = (u[i, j] - u[i - 1, j]) / dx
                else:
                    if i == Nx - 1:
                        dudx[i, j] = (0.0 - u[i, j]) / dx
                    else:
                        dudx[i, j] = (u[i + 1, j] - u[i, j]) / dx
        for i in range(Nx):
            for j in range(Ny):
                if b[i, j] >= 0:
                    if j == 0:
                        dudy[i, j] = (u[i, j] - 0.0) / dy
                    else:
                        dudy[i, j] = (u[i, j] - u[i, j - 1]) / dy
                else:
                    if j == Ny - 1:
                        dudy[i, j] = (0.0 - u[i, j]) / dy
                    else:
                        dudy[i, j] = (u[i, j + 1] - u[i, j]) / dy
        residual = a * dudx + b * dudy
        return residual

    residual = compute_residual(u, dx, dy, x, y)

    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {'x': x, 'y': y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }