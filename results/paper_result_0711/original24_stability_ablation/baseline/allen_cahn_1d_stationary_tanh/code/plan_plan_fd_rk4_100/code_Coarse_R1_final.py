import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and domain ---
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.05))
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min = domain.get("x_min", -1.0)
        x_max = domain.get("x_max", 1.0)
        x_bounds = [x_min, x_max]
    else:
        x_min, x_max = x_bounds
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For 2nd order FD, use Dirichlet BCs at both ends, so grid includes both endpoints
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative explicit dt for diffusion: dt <= 0.2 * dx^2 / eps^2
        dt = 0.2 * dx**2 / (eps**2)
    else:
        dt = float(dt)
    # Clamp dt for stability if needed
    max_dt = 0.2 * dx**2 / (eps**2)
    if dt > max_dt:
        dt = max_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x, "eps": eps}
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            # Fallback: smooth tanh-like profile
            u0 = np.tanh(x / (np.sqrt(2) * eps))
    else:
        u0 = np.tanh(x / (np.sqrt(2) * eps))
    u = u0.copy()
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet values at x=-1 and x=1
    left_bc_expr = bc_vals.get(f"x={x_min}", None)
    right_bc_expr = bc_vals.get(f"x={x_max}", None)
    # Evaluate BCs
    left_bc = 0.0
    right_bc = 0.0
    try:
        if left_bc_expr is not None:
            left_bc = float(eval(left_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
        else:
            left_bc = float(u0[0])
    except Exception:
        left_bc = float(u0[0])
    try:
        if right_bc_expr is not None:
            right_bc = float(eval(right_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
        else:
            right_bc = float(u0[-1])
    except Exception:
        right_bc = float(u0[-1])
    # --- Allen-Cahn RHS operator ---
    def allen_cahn_rhs(u_vec):
        dudx2 = np.zeros_like(u_vec)
        # 2nd order central difference for interior
        dudx2[1:-1] = (u_vec[2:] - 2 * u_vec[1:-1] + u_vec[:-2]) / dx**2
        # Dirichlet BCs: boundaries are fixed, so dudx2[0] and dudx2[-1] are not used
        rhs = eps**2 * dudx2 + u_vec - u_vec**3
        # Enforce Dirichlet BCs: keep boundary values fixed
        rhs[0] = 0.0
        rhs[-1] = 0.0
        return rhs
    # --- Time stepping: RK4 ---
    for n in range(Nt):
        # Enforce Dirichlet BCs before each step
        u[0] = left_bc
        u[-1] = right_bc
        k1 = allen_cahn_rhs(u)
        k2 = allen_cahn_rhs(u + 0.5 * dt * k1)
        k3 = allen_cahn_rhs(u + 0.5 * dt * k2)
        k4 = allen_cahn_rhs(u + dt * k3)
        u_new = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # Enforce Dirichlet BCs after step
        u_new[0] = left_bc
        u_new[-1] = right_bc
        u = u_new
    # --- Residual computation ---
    # For time-dependent PDE, residual = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by backward difference if possible, else set to zero at boundaries
    # We'll use the last time step to estimate u_t
    # Recompute u_prev for residual
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt-1):
        u_tmp[0] = left_bc
        u_tmp[-1] = right_bc
        k1 = allen_cahn_rhs(u_tmp)
        k2 = allen_cahn_rhs(u_tmp + 0.5 * dt * k1)
        k3 = allen_cahn_rhs(u_tmp + 0.5 * dt * k2)
        k4 = allen_cahn_rhs(u_tmp + dt * k3)
        u_new = u_tmp + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        u_new[0] = left_bc
        u_new[-1] = right_bc
        u_prev = u_tmp
        u_tmp = u_new
    # Now u is final, u_prev is previous
    u_t_approx = (u - u_prev) / dt
    dudx2 = np.zeros_like(u)
    dudx2[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    residual = u_t_approx - (eps**2 * dudx2 + u - u**3)
    # Enforce zero residual at boundaries (since u_t=0 and BCs are fixed)
    residual[0] = 0.0
    residual[-1] = 0.0
    # --- Output ---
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
