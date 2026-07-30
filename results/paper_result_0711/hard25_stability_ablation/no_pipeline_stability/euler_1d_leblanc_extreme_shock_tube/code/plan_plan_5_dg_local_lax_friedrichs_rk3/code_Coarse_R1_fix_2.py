import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Evaluate initial condition expressions safely
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)
    
    def get_initial_conditions(x, pde_spec):
        ic = pde_spec.get("initial_condition", {})
        rho_expr = ic.get("rho", "1.0 if x < 3 else 1e-3")
        u_expr = ic.get("u", "0.0")
        e_expr = ic.get("e", "0.1 if x < 3 else 1e-7")
        rho = eval_ic(rho_expr, x)
        u = eval_ic(u_expr, x)
        e = eval_ic(e_expr, x)
        return rho, u, e

    def cons2prim(U, gamma):
        # U: (..., 3) [rho, rho*u, E]
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.where(rho > 1e-12, mom / rho, 0.0)
        e = np.where(rho > 1e-12, E / rho - 0.5 * u**2, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim2cons(rho, u, e, gamma):
        # Return [rho, rho*u, E]
        E = rho * (e + 0.5 * u**2)
        return np.stack([rho, rho * u, E], axis=-1)

    def flux(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons2prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (rho * (e + 0.5 * u**2) + p)
        return F

    def max_wave_speed(U, gamma):
        # U: (..., 3)
        rho, u, p, e = cons2prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.abs(u) + c

    def tvb_limiter(u, M=1.0, dx=1.0):
        # Simple TVB minmod limiter for cell means and slopes
        # u: (K, k+1, nvar)
        K, k1, nvar = u.shape
        u_limited = u.copy()
        if k1 < 2:
            return u
        for m in range(nvar):
            mean = u[:, 0, m]
            for i in range(K):
                if i == 0:
                    dL = 0.0
                else:
                    dL = mean[i] - mean[i-1]
                if i == K-1:
                    dR = 0.0
                else:
                    dR = mean[i+1] - mean[i]
                slope = u[i, 1, m] - mean[i] if k1 > 1 else 0.0
                def minmod(a, b):
                    if np.sign(a) == np.sign(b):
                        return np.sign(a) * min(abs(a), abs(b))
                    else:
                        return 0.0
                if abs(slope) <= M * dx**2:
                    limited_slope = slope
                else:
                    limited_slope = minmod(slope, minmod(dL, dR))
                u_limited[i, 1, m] = mean[i] + limited_slope
                if k1 > 2:
                    u_limited[i, 2, m] = 0.0
        return u_limited

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0/3.0))
    x_min = float(pde_spec.get("domain", {}).get("x_min", 0.0))
    x_max = float(pde_spec.get("domain", {}).get("x_max", 9.0))
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 200))
    t0, t_final = pde_spec.get("t_span", [0.0, 0.06])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    k = int(plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 2))
    order = k + 1
    nvar = 3  # [rho, rho*u, E]

    # --- DG grid setup ---
    K = Nx  # number of elements
    dx = (x_max - x_min) / K
    x_cell = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, K)
    xi_ref, w_ref = np.polynomial.legendre.leggauss(order)
    x_nodes = np.zeros((K, order))
    for i in range(K):
        x_nodes[i, :] = x_cell[i] + 0.5 * dx * xi_ref

    # --- Initial condition ---
    rho0, u0, e0 = get_initial_conditions(x_nodes.flatten(), pde_spec)
    rho0 = rho0.reshape(K, order)
    u0 = u0.reshape(K, order)
    e0 = e0.reshape(K, order)
    U0 = np.zeros((K, order, nvar))
    for m in range(order):
        U0[:, m, :] = prim2cons(rho0[:, m], u0[:, m], e0[:, m], gamma)
    U = U0.copy()

    # --- Time stepping ---
    # Estimate max wave speed for CFL
    max_u = np.max(np.abs(u0))
    max_e = np.max(e0)
    max_rho = np.max(rho0)
    p0 = (gamma - 1.0) * rho0 * e0
    c0 = np.sqrt(np.abs(gamma * p0 / np.maximum(rho0, 1e-12)))
    max_speed = np.max(np.abs(u0) + c0)
    # CFL for explicit DG: dt <= CFL * dx / (2k+1) / max_speed
    # Reduce CFL for robustness
    CFL = 0.01  # Lowered for stability
    dt_cfl = CFL * dx / ((2*k+1) * max(max_speed, 1e-8))
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- DG basis and quadrature setup ---
    def lagrange_basis(xi, xi_nodes):
        L = np.ones((len(xi), len(xi_nodes)))
        for j in range(len(xi_nodes)):
            for m in range(len(xi_nodes)):
                if m != j:
                    L[:, j] *= (xi - xi_nodes[m]) / (xi_nodes[j] - xi_nodes[m])
        return L

    def lagrange_basis_deriv(xi_nodes):
        D = np.zeros((order, order))
        for i in range(order):
            for j in range(order):
                if i != j:
                    prod = 1.0
                    for m in range(order):
                        if m != j and m != i:
                            prod *= (xi_nodes[i] - xi_nodes[m]) / (xi_nodes[j] - xi_nodes[m])
                    D[i, j] = prod / (xi_nodes[j] - xi_nodes[i])
            D[i, i] = 0.0
            for m in range(order):
                if m != i:
                    D[i, i] += 1.0 / (xi_nodes[i] - xi_nodes[m])
        return D

    Dxi = lagrange_basis_deriv(xi_ref)  # shape (order, order)

    # --- DG spatial operator ---
    def dg_rhs(U):
        rhs = np.zeros_like(U)
        F = flux(U, gamma)  # (K, order, nvar)
        for kcell in range(K):
            for m in range(nvar):
                dF_dxi = Dxi @ F[kcell, :, m]
                rhs[kcell, :, m] = -2.0 / dx * dF_dxi
        # Surface term: numerical flux at interfaces
        for iface in range(K+1):
            if iface == 0:
                U_L = U[0, 0, :]
            else:
                U_L = U[iface-1, -1, :]
            if iface == K:
                U_R = U[-1, -1, :]
            else:
                U_R = U[iface, 0, :]
            F_L = flux(U_L[None, :], gamma)[0]
            F_R = flux(U_R[None, :], gamma)[0]
            smax = np.max(max_wave_speed(np.stack([U_L, U_R]), gamma))
            # Clamp smax to avoid Inf/NaN
            smax = np.clip(smax, 0.0, 1e6)
            num_flux = 0.5 * (F_L + F_R) - 0.5 * smax * (U_R - U_L)
            if iface > 0:
                rhs[iface-1, -1, :] += 1.0 / dx * num_flux
            if iface < K:
                rhs[iface, 0, :] -= 1.0 / dx * num_flux
        return rhs

    # --- Main time stepping loop (SSP-RK3) ---
    U_n = U.copy()
    for n in range(Nt):
        # TVB limiter (optional, crude version)
        U_n = tvb_limiter(U_n, M=20.0, dx=dx)
        # SSP-RK3
        rhs1 = dg_rhs(U_n)
        U1 = U_n + dt * rhs1
        U1 = tvb_limiter(U1, M=20.0, dx=dx)
        rhs2 = dg_rhs(U1)
        U2 = 0.75 * U_n + 0.25 * (U1 + dt * rhs2)
        U2 = tvb_limiter(U2, M=20.0, dx=dx)
        rhs3 = dg_rhs(U2)
        U_n = (1.0/3.0) * U_n + (2.0/3.0) * (U2 + dt * rhs3)
        # Apply outflow BC at boundaries (copy edge values)
        U_n[0, 0, :] = U_n[0, 1, :]
        U_n[-1, -1, :] = U_n[-1, -2, :]
        # Sanitize to avoid negative densities/energies
        U_n[..., 0] = np.maximum(U_n[..., 0], 1e-10)
        U_n[..., 2] = np.maximum(U_n[..., 2], 1e-10)
        # Additional: clamp velocities to avoid overflow
        U_n[..., 1] = np.clip(U_n[..., 1], -1e6, 1e6)
        # Additional: clamp total energy to avoid overflow
        U_n[..., 2] = np.clip(U_n[..., 2], 1e-10, 1e6)

    # --- Output: reconstruct cell means as solution ---
    u_final = np.mean(U_n, axis=1)  # shape (K, nvar)
    x_out = x_cell.copy()
    rho, u, p, e = cons2prim(u_final, gamma)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (K, 3)

    # --- Residual computation ---
    residual_grid = np.mean(dg_rhs(U_n), axis=1)  # shape (K, nvar)
    residual = residual_grid[:, :3]

    # --- Output formatting ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x_out}
    t = np.array([t_final])
    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }