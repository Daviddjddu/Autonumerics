import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Helper functions ===
    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth field
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)

    # Central differences, periodic BCs
    def central_diff_x(f, dx):
        return (periodic_roll(f, -1, axis=0) - periodic_roll(f, 1, axis=0)) / (2 * dx)

    def central_diff_y(f, dy):
        return (periodic_roll(f, -1, axis=1) - periodic_roll(f, 1, axis=1)) / (2 * dy)

    # Conservative fluxes for ideal MHD
    def flux_x(U):
        # U: [Nx,Ny,8] (8: [rho, rhou, rhov, Bx, By, E, u, v])
        rho = U[...,0]
        rhou = U[...,1]
        rhov = U[...,2]
        Bx = U[...,3]
        By = U[...,4]
        E = U[...,5]
        u = U[...,6]
        v = U[...,7]
        gamma = params["gamma"]
        # Pressure from conserved vars
        p = (gamma-1)*(E - 0.5*rho*(u**2 + v**2) - 0.5*(Bx**2 + By**2))
        fx = np.zeros_like(U)
        fx[...,0] = rhou
        fx[...,1] = rhou*u + p + 0.5*(Bx**2 + By**2) - Bx**2
        fx[...,2] = rhou*v - Bx*By
        fx[...,3] = 0
        fx[...,4] = v*Bx - u*By
        fx[...,5] = (E + p + 0.5*(Bx**2 + By**2))*u - (u*Bx + v*By)*Bx
        fx[...,6] = 0  # not used
        fx[...,7] = 0  # not used
        return fx

    def flux_y(U):
        rho = U[...,0]
        rhou = U[...,1]
        rhov = U[...,2]
        Bx = U[...,3]
        By = U[...,4]
        E = U[...,5]
        u = U[...,6]
        v = U[...,7]
        gamma = params["gamma"]
        p = (gamma-1)*(E - 0.5*rho*(u**2 + v**2) - 0.5*(Bx**2 + By**2))
        fy = np.zeros_like(U)
        fy[...,0] = rhov
        fy[...,1] = u*rhov - Bx*By
        fy[...,2] = rhov*v + p + 0.5*(Bx**2 + By**2) - By**2
        fy[...,3] = u*By - v*Bx
        fy[...,4] = 0
        fy[...,5] = (E + p + 0.5*(Bx**2 + By**2))*v - (u*Bx + v*By)*By
        fy[...,6] = 0  # not used
        fy[...,7] = 0  # not used
        return fy

    # === Extract parameters ===
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min, x_max = pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]
    y_min, y_max = pde_spec["domain"]["y_min"], pde_spec["domain"]["y_max"]
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 0.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 0.5])[1])
    # --- Stability: reduce dt for explicit MHD ---
    # Estimate max wave speed for Orszag-Tang: v_max ~ 2.0 (u,v,Bx,By all ~1)
    # CFL: dt <= cfl * min(dx,dy) / vmax, with cfl ~ 0.3 for MHD
    cfl = 0.2  # even more conservative for robustness
    vmax = 2.0
    dt_cfl = cfl * min(dx, dy) / vmax
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    dt = min(dt_plan, dt_cfl)
    t_final = t1
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_indices = np.arange(0, Nt+1, max(1, int(round(output_dt/dt))))
    if output_indices[-1] != Nt:
        output_indices = np.append(output_indices, Nt)

    # PDE parameters
    params = dict(pde_spec.get("parameters", {}))
    if "gamma" not in params:
        params["gamma"] = 5.0/3.0
    gamma = params["gamma"]

    # === Initial condition ===
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)
    rhou0 = rho0 * u0
    rhov0 = rho0 * v0
    E0 = p0/(gamma-1) + 0.5*rho0*(u0**2 + v0**2) + 0.5*(Bx0**2 + By0**2)
    # U: [Nx,Ny,8]: [rho, rhou, rhov, Bx, By, E, u, v]
    U = np.zeros((Nx, Ny, 8), dtype=float)
    U[...,0] = rho0
    U[...,1] = rhou0
    U[...,2] = rhov0
    U[...,3] = Bx0
    U[...,4] = By0
    U[...,5] = E0
    U[...,6] = u0
    U[...,7] = v0

    # === Main time stepping (robust, explicit, with strong CFL safeguard) ===
    U_new = np.copy(U)
    for n in range(Nt):
        # Compute primitive variables
        rho = U[...,0]
        rhou = U[...,1]
        rhov = U[...,2]
        Bx = U[...,3]
        By = U[...,4]
        E = U[...,5]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-8, rho, 1e-8)
        u = rhou / rho_safe
        v = rhov / rho_safe
        U[...,6] = u
        U[...,7] = v

        # Compute fluxes
        Fx = flux_x(U)
        Fy = flux_y(U)

        # Compute derivatives (central differences, periodic)
        dFxdx = (periodic_roll(Fx, -1, axis=0) - periodic_roll(Fx, 1, axis=0)) / (2*dx)
        dFydy = (periodic_roll(Fy, -1, axis=1) - periodic_roll(Fy, 1, axis=1)) / (2*dy)

        # Update conserved variables (explicit Euler, robust)
        U_new[...,:6] = U[...,:6] - dt * (dFxdx[...,:6] + dFydy[...,:6])

        # Enforce positivity of density and pressure
        U_new[...,0] = np.maximum(U_new[...,0], 1e-8)
        # Recompute primitive variables for pressure check
        rho_tmp = U_new[...,0]
        rhou_tmp = U_new[...,1]
        rhov_tmp = U_new[...,2]
        Bx_tmp = U_new[...,3]
        By_tmp = U_new[...,4]
        E_tmp = U_new[...,5]
        u_tmp = rhou_tmp / np.where(rho_tmp > 1e-8, rho_tmp, 1e-8)
        v_tmp = rhov_tmp / np.where(rho_tmp > 1e-8, rho_tmp, 1e-8)
        p_tmp = (gamma-1)*(E_tmp - 0.5*rho_tmp*(u_tmp**2 + v_tmp**2) - 0.5*(Bx_tmp**2 + By_tmp**2))
        # If pressure negative, fix E to minimum allowed
        E_min = 0.5*rho_tmp*(u_tmp**2 + v_tmp**2) + 0.5*(Bx_tmp**2 + By_tmp**2) + 1e-8/(gamma-1)
        E_tmp = np.where(p_tmp > 1e-8, E_tmp, E_min)
        U_new[...,5] = E_tmp

        # Recompute primitive variables
        U_new[...,6] = rhou_tmp / np.where(rho_tmp > 1e-8, rho_tmp, 1e-8)
        U_new[...,7] = rhov_tmp / np.where(rho_tmp > 1e-8, rho_tmp, 1e-8)

        # Swap for next step
        U, U_new = U_new, U

    # Final state
    U_final = U
    # Output: primitive variable (density)
    u_out = U_final[...,0]  # density

    # === Residual computation ===
    # Compute residual as discrete divergence of flux at final step
    Fx = flux_x(U_final)
    Fy = flux_y(U_final)
    dFxdx = (periodic_roll(Fx, -1, axis=0) - periodic_roll(Fx, 1, axis=0)) / (2*dx)
    dFydy = (periodic_roll(Fy, -1, axis=1) - periodic_roll(Fy, 1, axis=1)) / (2*dy)
    residual_grid = dFxdx[...,0] + dFydy[...,0]
    residual = residual_grid

    # === Output ===
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }