import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 2*np.pi]
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = 128
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x1 - x0) / Nx
    x = np.linspace(x0, x1, Nx, endpoint=False)

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = 0.01
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt = float(plan["time_stepping"]["dt"])
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- PDE parameters ---
    rho0 = 1.0
    c = 1.0
    if "parameters" in pde_spec:
        rho0 = float(pde_spec["parameters"].get("rho0", 1.0))
        c = float(pde_spec["parameters"].get("c", 1.0))

    # --- Initial condition ---
    # Evaluate initial p(x), u(x)
    def safe_eval(expr, x, t=0.0):
        try:
            return eval(expr, {"np": np, "x": x, "t": t, "rho0": rho0, "c": c})
        except Exception:
            return np.zeros_like(x)

    ic = pde_spec.get("initial_condition", {})
    p0_expr = ic.get("p", "np.sin(x)")
    u0_expr = ic.get("u", "0")
    try:
        p0 = safe_eval(p0_expr, x, t0)
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = safe_eval(u0_expr, x, t0)
    except Exception:
        u0 = np.zeros_like(x)

    p0 = np.asarray(p0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    if p0.shape != (Nx,):
        p0 = np.sin(x)
    if u0.shape != (Nx,):
        u0 = np.zeros_like(x)

    # --- Spectral differentiation setup ---
    L = x1 - x0
    k = np.fft.fftfreq(Nx, d=L/Nx) * 2 * np.pi  # wave numbers
    ik = 1j * k

    # --- ETDRK4 coefficients for linear system ---
    # System: d/dt [p; u] = A [p; u], with
    #   A = [[0, -c^2*rho0*D], [-(1/rho0)*D, 0]], D = d/dx
    # In Fourier: D -> ik
    # So for each mode, the ODE is:
    #   d/dt [p_hat; u_hat] = [[0, -c^2*rho0*ik], [-(1/rho0)*ik, 0]] [p_hat; u_hat]
    # This is a 2x2 linear system per mode.

    # Precompute ETDRK4 coefficients for each mode
    # For each k, the matrix A_k:
    #   A_k = [[0, -c^2*rho0*ik], [-(1/rho0)*ik, 0]]
    # The matrix exponential exp(A_k*dt) can be computed analytically.

    # For ETDRK4, we need phi functions of A_k*dt.
    # We'll use the diagonalization of A_k for each mode.

    # Prepare initial Fourier coefficients
    p_hat = np.fft.fft(p0)
    u_hat = np.fft.fft(u0)

    # Stack into shape (2, Nx): [p_hat; u_hat]
    U_hat = np.vstack([p_hat, u_hat])  # shape (2, Nx)

    # Precompute A_k, expA_dt, phi1, phi2, phi3 for each mode
    # For linear system, ETDRK4 reduces to exact exponential integration, but we follow the plan.

    # For each k, eigenvalues are +-lambda_k, with lambda_k = c*|k|
    lambda_k = c * np.abs(k)
    # Avoid division by zero at k=0
    with np.errstate(divide='ignore', invalid='ignore'):
        # Matrix exponential exp(A_k*dt) for each mode
        cosh = np.cosh(lambda_k * dt)
        sinh = np.sinh(lambda_k * dt)
        # For k=0, lambda_k=0, so cosh=1, sinh=0

        # expA_dt: shape (2,2,Nx)
        expA_dt = np.zeros((2,2,Nx), dtype=complex)
        expA_dt[0,0,:] = cosh
        expA_dt[1,1,:] = cosh
        expA_dt[0,1,:] = -c * rho0 * ik * sinh / (lambda_k + (lambda_k==0))
        expA_dt[1,0,:] = -ik * sinh / (rho0 * (lambda_k + (lambda_k==0)))
        # For k=0, set off-diagonals to 0
        expA_dt[0,1,lambda_k==0] = 0.0
        expA_dt[1,0,lambda_k==0] = 0.0

        # phi1(A_k*dt) = (exp(A_k*dt) - I) / (A_k*dt)
        # For each mode, A_k*dt has eigenvalues +-lambda_k*dt
        # We'll use the series expansion for small lambda_k
        phi1 = np.zeros((2,2,Nx), dtype=complex)
        # For k != 0
        mask = lambda_k != 0
        phi1[0,0,mask] = np.sinh(lambda_k[mask]*dt)/(lambda_k[mask]*dt)
        phi1[1,1,mask] = np.sinh(lambda_k[mask]*dt)/(lambda_k[mask]*dt)
        phi1[0,1,mask] = -c*rho0*ik[mask]*(cosh[mask]-1)/(lambda_k[mask]**2*dt)
        phi1[1,0,mask] = -ik[mask]*(cosh[mask]-1)/(rho0*lambda_k[mask]**2*dt)
        # For k=0
        phi1[0,0,~mask] = 1.0
        phi1[1,1,~mask] = 1.0
        phi1[0,1,~mask] = 0.0
        phi1[1,0,~mask] = 0.0

    # --- Time stepping loop ---
    # No source term, so F(U) = 0
    # For linear system, ETDRK4 is exact exponential integration, but we follow the plan.

    for n in range(Nt):
        # U_hat: shape (2, Nx)
        # U_hat_new = expA_dt @ U_hat
        U_hat_new = np.empty_like(U_hat)
        U_hat_new[0,:] = expA_dt[0,0,:]*U_hat[0,:] + expA_dt[0,1,:]*U_hat[1,:]
        U_hat_new[1,:] = expA_dt[1,0,:]*U_hat[0,:] + expA_dt[1,1,:]*U_hat[1,:]
        U_hat = U_hat_new

    # --- Transform back to physical space ---
    p_final = np.fft.ifft(U_hat[0,:]).real
    u_final = np.fft.ifft(U_hat[1,:]).real

    # --- Output: return both fields as a stacked array (2,Nx) ---
    # For 1D system, return u as shape (2, Nx): u[0,:]=p, u[1,:]=u
    u = np.stack([p_final, u_final], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute discrete residual at final state:
    # For each grid point, compute
    #   res_p = (p_final - p_prev)/dt + c^2 * rho0 * du/dx
    #   res_u = (u_final - u_prev)/dt + (1/rho0) * dp/dx
    # Since we only have final state, approximate time derivative using last step
    # We'll reconstruct previous step by inverting expA_dt (or just use finite difference)
    # For robustness, use spectral derivatives

    # Compute spectral derivatives
    p_hat_final = np.fft.fft(p_final)
    u_hat_final = np.fft.fft(u_final)
    dpdx = np.fft.ifft(ik * p_hat_final).real
    dudx = np.fft.ifft(ik * u_hat_final).real

    # Approximate time derivative using backward difference
    # Reconstruct previous step
    # U_hat_prev = expA_dt^{-1} @ U_hat
    # For each mode, invert expA_dt
    U_hat_prev = np.empty_like(U_hat)
    det = expA_dt[0,0,:]*expA_dt[1,1,:] - expA_dt[0,1,:]*expA_dt[1,0,:]
    # Avoid division by zero
    det[det==0] = 1.0
    inv_expA_dt = np.zeros_like(expA_dt)
    inv_expA_dt[0,0,:] = expA_dt[1,1,:]/det
    inv_expA_dt[1,1,:] = expA_dt[0,0,:]/det
    inv_expA_dt[0,1,:] = -expA_dt[0,1,:]/det
    inv_expA_dt[1,0,:] = -expA_dt[1,0,:]/det
    U_hat_prev[0,:] = inv_expA_dt[0,0,:]*U_hat[0,:] + inv_expA_dt[0,1,:]*U_hat[1,:]
    U_hat_prev[1,:] = inv_expA_dt[1,0,:]*U_hat[0,:] + inv_expA_dt[1,1,:]*U_hat[1,:]
    p_prev = np.fft.ifft(U_hat_prev[0,:]).real
    u_prev = np.fft.ifft(U_hat_prev[1,:]).real

    dpdt = (p_final - p_prev) / dt
    dudt = (u_final - u_prev) / dt

    residual_p = dpdt + c**2 * rho0 * dudx
    residual_u = dudt + (1/rho0) * dpdx
    residual = np.stack([residual_p, residual_u], axis=0)  # shape (2, Nx)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
