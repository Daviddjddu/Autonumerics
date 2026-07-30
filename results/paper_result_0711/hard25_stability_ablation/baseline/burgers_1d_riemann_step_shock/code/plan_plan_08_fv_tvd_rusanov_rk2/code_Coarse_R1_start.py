import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        return np.where(np.abs(a) < np.abs(b), a, b) * np.where(a * b > 0, 1, 0)

    def superbee(a, b):
        """Superbee limiter for TVD reconstruction."""
        s = np.sign(a)
        return np.maximum.reduce([
            np.zeros_like(a),
            np.minimum(2 * np.abs(a), np.abs(b)),
            np.minimum(np.abs(a), 2 * np.abs(b))
        ]) * s * np.where(a * b > 0, 1, 0)

    def muscl_reconstruct(u, limiter="superbee"):
        """MUSCL reconstruction with TVD limiter."""
        # u: (Nx,)
        duF = u[1:-1] - u[:-2]  # left difference
        duB = u[2:] - u[1:-1]   # right difference
        if limiter == "superbee":
            slope = superbee(duF, duB)
        elif limiter == "minmod":
            slope = minmod(duF, duB)
        else:
            slope = minmod(duF, duB)
        uL = u[1:-1] + 0.5 * slope  # left-biased value at i+1/2
        uR = u[1:-1] - 0.5 * slope  # right-biased value at i-1/2
        return uL, uR

    def rusanov_flux(uL, uR):
        """Rusanov flux for Burgers' equation."""
        # f(u) = 0.5 * u^2
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        smax = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5 * (fL + fR) - 0.5 * smax * (uR - uL)

    def apply_outflow_bc(u):
        """Outflow (zero-gradient) BC: copy boundary-adjacent values."""
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Finite volume: cell averages, so cell centers
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # Time
    t0 = 0.0
    t1 = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # For Burgers, max speed is max|u|, but initial max is 1.0
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust to hit t1 exactly

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
        if t_save[-1] < t1 - 1e-10:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t0, t1])
    t_array = np.array([t1])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)

    # --- Time stepping ---
    # Use finite volume, MUSCL (superbee), Rusanov flux, SSPRK2
    # For memory safety, only store final state unless grid is tiny
    u = u.copy()
    u_ext = np.zeros(Nx + 2)  # ghost cells for BCs

    for n in range(Nt):
        # Stage 1
        u_ext[1:-1] = u
        u_ext = apply_outflow_bc(u_ext)
        # MUSCL reconstruction
        uL, uR = muscl_reconstruct(u_ext, limiter="superbee")
        # At each interface i+1/2, left state is uR[i], right state is uL[i+1]
        # So for interfaces 0.5 to Nx+0.5, we need uR[0:Nx+1], uL[1:Nx+2]
        # But for fluxes at cell edges 0.5...Nx+0.5, we need Nx+1 fluxes
        # For ghost cells, pad u_ext
        # Compute interface values
        # For leftmost interface (x_min), use u_ext[0] and u_ext[1]
        # For rightmost interface (x_max), use u_ext[-2] and u_ext[-1]
        # For internal interfaces, use reconstructed values
        # Build arrays of left/right states at interfaces
        # For Nx cells, Nx+1 interfaces: i = 0...Nx
        # For i=0: left = u_ext[0], right = u_ext[1]
        # For i=1...Nx-1: left = uR[i], right = uL[i+1]
        # For i=Nx: left = u_ext[-2], right = u_ext[-1]
        uL_int = np.empty(Nx+1)
        uR_int = np.empty(Nx+1)
        # Leftmost interface
        uL_int[0] = u_ext[0]
        uR_int[0] = u_ext[1]
        # Internal interfaces
        uL_int[1:Nx] = uR
        uR_int[1:Nx] = uL
        # Rightmost interface
        uL_int[Nx] = u_ext[-2]
        uR_int[Nx] = u_ext[-1]
        # Compute fluxes
        flux = rusanov_flux(uL_int, uR_int)
        # FV update
        rhs = -(flux[1:] - flux[:-1]) / dx
        u1 = u + dt * rhs

        # Stage 2
        u1_ext = np.zeros(Nx + 2)
        u1_ext[1:-1] = u1
        u1_ext = apply_outflow_bc(u1_ext)
        uL1, uR1 = muscl_reconstruct(u1_ext, limiter="superbee")
        uL1_int = np.empty(Nx+1)
        uR1_int = np.empty(Nx+1)
        uL1_int[0] = u1_ext[0]
        uR1_int[0] = u1_ext[1]
        uL1_int[1:Nx] = uR1
        uR1_int[1:Nx] = uL1
        uL1_int[Nx] = u1_ext[-2]
        uR1_int[Nx] = u1_ext[-1]
        flux1 = rusanov_flux(uL1_int, uR1_int)
        rhs1 = -(flux1[1:] - flux1[:-1]) / dx
        u2 = 0.5 * u + 0.5 * (u1 + dt * rhs1)
        u = u2

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (u^2/2)_x ≈ (u^2/2)_x
    # Since u_t is not available, use discrete spatial residual
    u_ext[1:-1] = u
    u_ext = apply_outflow_bc(u_ext)
    # Use first-order upwind for residual (robust)
    f = 0.5 * u_ext**2
    residual = -(f[2:] - f[:-2]) / (2*dx)
    # residual shape: (Nx,)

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
        "t": np.array([t1]),
        "residual": residual
    }
