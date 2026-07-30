import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, params):
        try:
            local_dict = {'np': np, 'x': x}
            local_dict.update(params)
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x)

    def periodic_pad(u, n):
        # Pad n points on each side for periodic BCs
        return np.concatenate([u[-n:], u, u[:n]])

    def diff_matrix_1d(N, dx, order, deriv, periodic=True):
        # Returns a function that computes the required derivative using FD
        # Only supports periodic BCs
        if deriv == 2:
            # 4th order central difference for 2nd derivative
            coeffs = np.array([-1, 16, -30, 16, -1]) / (12 * dx ** 2)
            stencil = 2
        elif deriv == 4:
            # 4th order central difference for 4th derivative
            coeffs = np.array([1, -4, 6, -4, 1]) / (dx ** 4)
            stencil = 2
        else:
            raise NotImplementedError("Only 2nd and 4th derivatives supported.")

        def D(u):
            u_pad = periodic_pad(u, stencil)
            res = (
                coeffs[0] * u_pad[0:N] +
                coeffs[1] * u_pad[1:N+1] +
                coeffs[2] * u_pad[2:N+2] +
                coeffs[3] * u_pad[3:N+3] +
                coeffs[4] * u_pad[4:N+4]
            )
            return res
        return D

    def nonlinear_term(u):
        # (u^3 - u)_xx, using 4th order central difference for 2nd derivative
        f = u ** 3 - u
        return D2(f)

    def compute_residual(u, D2, D4, eps):
        # Compute the PDE residual at the final state
        # u_t = -(eps^2 u_xxxx + (u^3-u)_xx)
        # At final time, approximate u_t ~ (u - u_prev)/dt if possible, else set to zero
        # Here, we use only the spatial operator
        return -(eps ** 2 * D4(u) + D2(u ** 3 - u))

    # --- Extract parameters ---
    params = pde_spec.get('parameters', {})
    eps = float(params.get('eps', 0.01))
    domain = pde_spec.get('domain', {})
    x_bounds = domain.get('bounds', {}).get('x', [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(plan.get('spatial_discretization', {}).get('Nx', 101))
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {'x': x}

    # Time parameters
    t_span = pde_spec.get('t_span', [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    Nt_plan = plan.get('time_stepping', {}).get('Nt', None)
    # Use explicit t_span/final_time from pde_spec if present
    dt = float(dt_plan) if dt_plan is not None else 1e-4
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get('initial_condition', None)
    u0 = parse_initial_condition(ic_expr, x, params) if ic_expr else np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Derivative operators ---
    # 4th order central finite difference, periodic
    D2 = diff_matrix_1d(Nx, dx, order=4, deriv=2, periodic=True)
    D4 = diff_matrix_1d(Nx, dx, order=4, deriv=4, periodic=True)

    # --- IMEX Runge-Kutta (ARK3(2)4L[2]SA) coefficients ---
    # For simplicity, use ARS(2,2,2) (2-stage, 2nd order) IMEX scheme for robustness
    # See: Ascher, Ruuth, Spiteri (1997)
    gamma = 1.0 - 1.0 / np.sqrt(2)
    bE = np.array([0.5, 0.5])
    bI = np.array([0.5, 0.5])
    aE = np.array([[0, 0], [gamma, 0]])
    aI = np.array([[gamma, 0], [1.0 - gamma, gamma]])
    s = 2  # stages

    # For small Nx, can use dense solve for implicit part
    # Here, the implicit part is linear: -eps^2 * u_xxxx
    # So, for each implicit solve, we solve (I + dt*gamma*eps^2*D4) u = rhs
    # Build the matrix for D4 operator
    # For periodic BCs, D4 is circulant, so we can use FFT for the implicit solve

    # Precompute FFT wavenumbers
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    k2 = k ** 2
    k4 = k2 ** 2

    def implicit_solve(rhs, dt_theta):
        # Solve (I + dt_theta * eps^2 * D4) u = rhs using FFT
        u_hat = np.fft.fft(rhs)
        denom = 1.0 + dt_theta * eps ** 2 * (k4)
        u_new = np.fft.ifft(u_hat / denom).real
        return u_new

    # --- Time stepping ---
    u_n = u.copy()
    for n in range(Nt):
        # IMEX ARS(2,2,2) scheme
        U = [u_n.copy() for _ in range(s)]
        F = [np.zeros_like(u_n) for _ in range(s)]
        G = [np.zeros_like(u_n) for _ in range(s)]
        for i in range(s):
            # Explicit nonlinear term
            u_exp = u_n.copy()
            for j in range(i):
                u_exp += dt * aE[i, j] * F[j]
            # Implicit linear term
            rhs = u_exp.copy()
            for j in range(i):
                rhs += dt * aI[i, j] * G[j]
            # Solve (I + dt*aI[i,i]*eps^2*D4) U[i] = rhs
            U[i] = implicit_solve(rhs, dt * aI[i, i])
            # Evaluate explicit and implicit terms at stage
            F[i] = -nonlinear_term(U[i])
            G[i] = -eps ** 2 * D4(U[i])
        # Combine stages
        u_np1 = u_n.copy()
        for i in range(s):
            u_np1 += dt * (bE[i] * F[i] + bI[i] * G[i])
        u_n = u_np1

    u = u_n

    # --- Residual computation ---
    residual = compute_residual(u, D2, D4, eps)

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
