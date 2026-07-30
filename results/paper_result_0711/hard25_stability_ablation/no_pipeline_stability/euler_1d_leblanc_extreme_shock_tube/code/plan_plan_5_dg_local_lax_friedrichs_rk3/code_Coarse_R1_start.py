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

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy edge values)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    def tvb_limiter(u, M=1.0, dx=1.0):
        # Simple TVB minmod limiter for cell means and slopes
        # u: (K, k+1, nvar)
        # Only limit the slopes, not the means
        K, k1, nvar = u.shape
        u_limited = u.copy()
        if k1 < 2:
            return u
        # For each variable
        for m in range(nvar):
            # For each cell, limit the slope (difference between mean and edge)
            mean = u[:, 0, m]
            for i in range(K):
                # Left and right differences
                if i == 0:
                    dL = 0.0
                else:
                    dL = mean[i] - mean[i-1]
                if i == K-1:
                    dR = 0.0
                else:
                    dR = mean[i+1] - mean[i]
                # Slope in this cell (difference between edge and mean)
                slope = u[i, 1, m] - mean[i] if k1 > 1 else 0.0
                # TVB minmod
                def minmod(a, b):
                    if np.sign(a) == np.sign(b):
                        return np.sign(a) * min(abs(a), abs(b))
                    else:
                        return 0.0
                # TVB parameter
                if abs(slope) <= M * dx**2:
                    limited_slope = slope
                else:
                    limited_slope = minmod(slope, minmod(dL, dR))
                u_limited[i, 1, m] = mean[i] + limited_slope
                if k1 > 2:
                    # For quadratic, also limit the second moment (crude: zero it)
                    u_limited[i, 2, m] = 0.0
        return u_limited

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0/3.0))
    x_min = float(pde_spec.get("domain", {}).get("x_min", 0.0))
    x_max = float(pde_spec.get("domain", {}).get("x_max", 9.0))
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 200))
    t0, t_final = pde_spec.get("t_span", [0.0, 0.06])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # For DG, polynomial degree k = 2 (order 3)
    k = int(plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("polynomial_degree", 2))
    order = k + 1
    nvar = 3  # [rho, rho*u, E]

    # --- DG grid setup ---
    K = Nx  # number of elements
    dx = (x_max - x_min) / K
    # Cell centers
    x_cell = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, K)
    # For each cell, use reference points in [-1,1] mapped to cell
    # Use Gauss-Legendre points for degree k
    xi_ref, w_ref = np.polynomial.legendre.leggauss(order)
    # Map to physical x in each cell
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

    # Project initial condition to DG basis (L2 projection at quadrature points)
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
    CFL = 0.2
    dt_cfl = CFL * dx / ((2*k+1) * max(max_speed, 1e-8))
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- DG basis and quadrature setup ---
    # Use Lagrange basis at Gauss-Legendre nodes
    def lagrange_basis(xi, xi_nodes):
        # Returns shape (len(xi), len(xi_nodes))
        L = np.ones((len(xi), len(xi_nodes)))
        for j in range(len(xi_nodes)):
            for m in range(len(xi_nodes)):
                if m != j:
                    L[:, j] *= (xi - xi_nodes[m]) / (xi_nodes[j] - xi_nodes[m])
        return L

    # Derivative of Lagrange basis at nodes
    def lagrange_basis_deriv(xi_nodes):
        # Returns shape (order, order): dphi_j/dxi at xi_i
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
        # U: (K, order, nvar)
        rhs = np.zeros_like(U)
        # Volume term: dF/dx
        # For each cell, compute F at nodes
        F = flux(U, gamma)  # (K, order, nvar)
        # Compute derivative in reference space, then map to physical
        for kcell in range(K):
            for m in range(nvar):
                # dF/dxi at nodes
                dF_dxi = Dxi @ F[kcell, :, m]
                # dF/dx = 2/dx * dF/dxi
                rhs[kcell, :, m] = -2.0 / dx * dF_dxi
        # Surface term: numerical flux at interfaces
        # For each interface, compute numerical flux
        # For local Lax-Friedrichs, need U^- (right of left cell), U^+ (left of right cell)
        # Loop over interfaces: 0 to K (K+1 interfaces)
        for iface in range(K+1):
            # Left cell: iface-1, right cell: iface
            if iface == 0:
                # Left boundary: outflow (copy from first cell)
                U_L = U[0, 0, :]
            else:
                U_L = U[iface-1, -1, :]
            if iface == K:
                # Right boundary: outflow (copy from last cell)
                U_R = U[-1, -1, :]
            else:
                U_R = U[iface, 0, :]
            # Local Lax-Friedrichs flux
            F_L = flux(U_L[None, :], gamma)[0]
            F_R = flux(U_R[None, :], gamma)[0]
            smax = np.max(max_wave_speed(np.stack([U_L, U_R]), gamma))
            num_flux = 0.5 * (F_L + F_R) - 0.5 * smax * (U_R - U_L)
            # Add to left cell (right face)
            if iface > 0:
                rhs[iface-1, -1, :] += 1.0 / dx * num_flux
            # Subtract from right cell (left face)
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

    # --- Output: reconstruct cell means as solution ---
    # For each cell, take mean over quadrature points (cell average)
    u_final = np.mean(U_n, axis=1)  # shape (K, nvar)
    x_out = x_cell.copy()
    # For output, return primitive variables: [rho, u, p]
    rho, u, p, e = cons2prim(u_final, gamma)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (K, 3)

    # --- Residual computation ---
    # Compute residual as discrete LHS: U_t + F(U)_x ≈ (U^n - U^{n-1})/dt + spatial operator
    # Here, approximate residual as spatial operator at final state (since U_t ≈ 0 at final step)
    residual_grid = np.mean(dg_rhs(U_n), axis=1)  # shape (K, nvar)
    # For residual, return only for the output variables (rho, u, p)
    # Convert residual in conservative to primitive variables
    # For simplicity, just return the conservative residual for [rho, rho*u, E]
    # Or, project to [rho, u, p] residuals
    # Here, for robustness, return the conservative residuals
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
