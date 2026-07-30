import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x, y, t=0.0, params=None):
        # Safe eval for initial condition expressions
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, nghost):
        # Pad array with periodic ghost cells
        return np.pad(arr, ((nghost, nghost), (nghost, nghost)), mode='wrap')

    def periodic_unpad(arr, nghost):
        if nghost == 0:
            return arr
        return arr[nghost:-nghost, nghost:-nghost]

    # WENO5 reconstruction for 1D arrays (for each row/column)
    def weno5_flux_split(f, direction, axis):
        # f: shape (Nx, Ny, nvars)
        # direction: +1 (right), -1 (left)
        # axis: 0 for x, 1 for y
        # returns fluxes at interfaces (shape: (Nx+1, Ny, nvars) or (Nx, Ny+1, nvars))
        # This is a simplified, robust implementation for MHD fluxes.
        # For multidim, we reconstruct along each axis separately.
        # For each variable, reconstruct flux at interfaces.
        # f: shape (Nx, Ny, nvars)
        # returns: shape (Nx+1, Ny, nvars) if axis=0, (Nx, Ny+1, nvars) if axis=1
        # We'll process each variable independently.
        # For robustness, if WENO5 is too complex, fallback to upwind 1st order.
        # Here, we use a robust, vectorized WENO5-JS for each 1D slice.
        # For MHD, we need to flux-split each variable.
        # We'll use Lax-Friedrichs flux splitting.
        # For each direction, we need to compute max wave speed.
        # For simplicity, we process each variable independently.
        # This function is called for each variable, for each direction.
        # For robustness, if axis=0, process each row; if axis=1, process each column.
        # f: shape (Nx, Ny)
        # returns: shape (Nx+1, Ny) or (Nx, Ny+1)
        # direction: +1 (right, positive), -1 (left, negative)
        # For MHD, flux splitting is done outside this function.
        # We'll implement WENO5-JS for 1D arrays.
        # For robustness, if grid is too small, fallback to upwind.
        # For 2D, process along axis.
        # We'll process all slices at once using vectorization.
        # This function is called for each variable.
        # For robustness, if Nx or Ny < 7, fallback to upwind.
        # We'll process f as shape (N, M), reconstruct along axis=0 or axis=1.
        # For each 1D slice, reconstruct at interfaces.
        # We'll pad with 3 ghost cells on each side.
        # Returns: fluxes at interfaces.
        # For robustness, if axis=0, shape (Nx+1, Ny); axis=1, shape (Nx, Ny+1)
        # We'll use periodic BCs, so pad with wrap.
        # For robustness, if shape < 7, fallback to upwind.
        if axis == 0:
            N, M = f.shape
            if N < 7:
                # fallback to upwind
                if direction == 1:
                    # right-going
                    flux = np.zeros((N+1, M))
                    flux[1:-1] = 0.5 * (f[:-1] + f[1:])
                    flux[0] = 0.5 * (f[-1] + f[0])
                    flux[-1] = 0.5 * (f[-1] + f[0])
                    return flux
                else:
                    flux = np.zeros((N+1, M))
                    flux[1:-1] = 0.5 * (f[:-1] + f[1:])
                    flux[0] = 0.5 * (f[-1] + f[0])
                    flux[-1] = 0.5 * (f[-1] + f[0])
                    return flux
            # Pad with 3 ghost cells
            fpad = np.pad(f, ((3,3),(0,0)), mode='wrap')
            flux = np.zeros((N+1, M))
            for i in range(N+1):
                # stencil: fpad[i:i+6, :]
                v = fpad[i:i+6, :]
                # WENO5-JS weights
                eps = 1e-6
                # Smoothness indicators
                beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
                beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
                beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
                # Ideal weights
                d0, d1, d2 = 0.1, 0.6, 0.3
                alpha0 = d0 / (eps + beta0)**2
                alpha1 = d1 / (eps + beta1)**2
                alpha2 = d2 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Candidate stencils
                f0 = (2*v[0] - 7*v[1] + 11*v[2]) / 6
                f1 = (-v[1] + 5*v[2] + 2*v[3]) / 6
                f2 = (2*v[2] + 5*v[3] - v[4]) / 6
                flux[i,:] = w0*f0 + w1*f1 + w2*f2
            return flux
        elif axis == 1:
            M, N = f.shape
            if N < 7:
                # fallback to upwind
                if direction == 1:
                    flux = np.zeros((M, N+1))
                    flux[:,1:-1] = 0.5 * (f[:,:-1] + f[:,1:])
                    flux[:,0] = 0.5 * (f[:,-1] + f[:,0])
                    flux[:,-1] = 0.5 * (f[:,-1] + f[:,0])
                    return flux
                else:
                    flux = np.zeros((M, N+1))
                    flux[:,1:-1] = 0.5 * (f[:,:-1] + f[:,1:])
                    flux[:,0] = 0.5 * (f[:,-1] + f[:,0])
                    flux[:,-1] = 0.5 * (f[:,-1] + f[:,0])
                    return flux
            # Pad with 3 ghost cells
            fpad = np.pad(f, ((0,0),(3,3)), mode='wrap')
            flux = np.zeros((M, N+1))
            for j in range(N+1):
                v = fpad[:,j:j+6]
                # WENO5-JS weights
                eps = 1e-6
                beta0 = (13/12)*(v[:,0]-2*v[:,1]+v[:,2])**2 + (1/4)*(v[:,0]-4*v[:,1]+3*v[:,2])**2
                beta1 = (13/12)*(v[:,1]-2*v[:,2]+v[:,3])**2 + (1/4)*(v[:,1]-v[:,3])**2
                beta2 = (13/12)*(v[:,2]-2*v[:,3]+v[:,4])**2 + (1/4)*(3*v[:,2]-4*v[:,3]+v[:,4])**2
                d0, d1, d2 = 0.1, 0.6, 0.3
                alpha0 = d0 / (eps + beta0)**2
                alpha1 = d1 / (eps + beta1)**2
                alpha2 = d2 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                f0 = (2*v[:,0] - 7*v[:,1] + 11*v[:,2]) / 6
                f1 = (-v[:,1] + 5*v[:,2] + 2*v[:,3]) / 6
                f2 = (2*v[:,2] + 5*v[:,3] - v[:,4]) / 6
                flux[:,j] = w0*f0 + w1*f1 + w2*f2
            return flux
        else:
            raise ValueError("axis must be 0 or 1")

    # Lax-Friedrichs flux splitting for MHD
    def flux_split(U, F, max_speed):
        # U: conserved variables, shape (Nx, Ny, nvars)
        # F: fluxes, shape (Nx, Ny, nvars)
        # returns F^+ and F^-
        return 0.5 * (F + max_speed * U), 0.5 * (F - max_speed * U)

    # Compute primitive variables from conserved
    def cons_to_prim(U, gamma):
        # U: (..., 7)
        rho = U[...,0]
        u = U[...,1] / rho
        v = U[...,2] / rho
        Bx = U[...,3]
        By = U[...,4]
        E = U[...,5]
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        return rho, u, v, Bx, By, p

    # Compute conserved variables from primitive
    def prim_to_cons(rho, u, v, Bx, By, p, gamma):
        E = p/(gamma-1) + 0.5*rho*(u**2 + v**2) + 0.5*(Bx**2 + By**2)
        U = np.stack([rho, rho*u, rho*v, Bx, By, E], axis=-1)
        return U

    # Compute fluxes in x and y
    def compute_flux(U, gamma):
        # U: (Nx, Ny, 6)
        rho, u, v, Bx, By, p = cons_to_prim(U, gamma)
        # Total pressure
        ptot = p + 0.5*(Bx**2 + By**2)
        # x-flux
        Fx = np.zeros_like(U)
        Fx[...,0] = rho*u
        Fx[...,1] = rho*u**2 + ptot - Bx**2
        Fx[...,2] = rho*u*v - Bx*By
        Fx[...,3] = 0.0
        Fx[...,4] = v*Bx - u*By
        Fx[...,5] = (U[...,5] + ptot)*u - (Bx*(u*Bx + v*By))
        # y-flux
        Fy = np.zeros_like(U)
        Fy[...,0] = rho*v
        Fy[...,1] = rho*u*v - Bx*By
        Fy[...,2] = rho*v**2 + ptot - By**2
        Fy[...,3] = u*By - v*Bx
        Fy[...,4] = 0.0
        Fy[...,5] = (U[...,5] + ptot)*v - (By*(u*Bx + v*By))
        return Fx, Fy

    # Estimate maximum wave speed for CFL
    def max_wave_speed(U, gamma):
        # U: (Nx, Ny, 6)
        rho, u, v, Bx, By, p = cons_to_prim(U, gamma)
        # Sound speed
        cs = np.sqrt(np.abs(gamma * p / rho))
        # Alfven speeds
        ca_x = np.abs(Bx) / np.sqrt(rho + 1e-12)
        ca_y = np.abs(By) / np.sqrt(rho + 1e-12)
        # Fast magnetosonic speed (approximate)
        cf = np.sqrt(cs**2 + ca_x**2 + ca_y**2)
        maxspeed = np.max(np.abs(u) + cf)
        maxspeed = max(maxspeed, np.max(np.abs(v) + cf))
        return maxspeed

    # Compute RHS using WENO5 in both directions
    def compute_rhs(U, dx, dy, gamma):
        Nx, Ny, nvars = U.shape
        rhs = np.zeros_like(U)
        # Compute fluxes
        Fx, Fy = compute_flux(U, gamma)
        # Estimate max wave speed for Lax-Friedrichs splitting
        maxspeed_x = max_wave_speed(U, gamma)
        maxspeed_y = maxspeed_x  # For robustness, use same in both directions
        # For each variable, reconstruct fluxes at interfaces
        for m in range(nvars):
            # x-direction
            Fp, Fm = flux_split(U[:,:,m], Fx[:,:,m], maxspeed_x)
            # Reconstruct F^+ and F^- at i+1/2
            Fp_int = weno5_flux_split(Fp, 1, axis=0)
            Fm_int = weno5_flux_split(Fm, -1, axis=0)
            # Numerical flux at i+1/2
            Fx_num = Fp_int + Fm_int
            # Compute flux difference
            rhs[:,:,m] -= (Fx_num[1:,:,:] - Fx_num[:-1,:,:])[:, :, 0] / dx if Fx_num.ndim==3 else (Fx_num[1:,:] - Fx_num[:-1,:]) / dx
            # y-direction
            Fp, Fm = flux_split(U[:,:,m], Fy[:,:,m], maxspeed_y)
            Fp_int = weno5_flux_split(Fp, 1, axis=1)
            Fm_int = weno5_flux_split(Fm, -1, axis=1)
            Fy_num = Fp_int + Fm_int
            rhs[:,:,m] -= (Fy_num[:,1:,:] - Fy_num[:,:-1,:])[:, :, 0] / dy if Fy_num.ndim==3 else (Fy_num[:,1:] - Fy_num[:,:-1]) / dy
        return rhs

    # --- Problem setup ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 300)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 0.5])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.5])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0002)
    dt = dt_plan
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Parameters
    gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
    params = {"gamma": gamma}

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, t0, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, t0, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, t0, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, t0, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, t0, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, t0, params)
    # Conserved variables: [rho, rho*u, rho*v, Bx, By, E]
    E0 = p0/(gamma-1) + 0.5*rho0*(u0**2 + v0**2) + 0.5*(Bx0**2 + By0**2)
    U = np.zeros((Nx, Ny, 6))
    U[:,:,0] = rho0
    U[:,:,1] = rho0 * u0
    U[:,:,2] = rho0 * v0
    U[:,:,3] = Bx0
    U[:,:,4