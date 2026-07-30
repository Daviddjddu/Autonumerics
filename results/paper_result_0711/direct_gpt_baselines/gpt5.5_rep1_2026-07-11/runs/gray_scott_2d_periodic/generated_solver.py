import numpy as np


def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2.0e-5))
    D_v = float(params.get("D_v", 1.0e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)

    if "t_span" in pde_spec:
        t0, tf = pde_spec["t_span"]
    else:
        t0 = 0.0
        tf = pde_spec.get("final_time", 1.0)
    t0 = float(t0)
    tf = float(tf)

    # Periodic grid: do not duplicate the endpoint.
    # The patch has half-width 0.05, so 128^2 resolves it adequately while
    # remaining inexpensive for an explicit integrator over t in [0, 1].
    nx = int(plan.get("nx", plan.get("N", 128)) if isinstance(plan, dict) else 128)
    ny = int(plan.get("ny", plan.get("N", 128)) if isinstance(plan, dict) else 128)
    nx = max(nx, 16)
    ny = max(ny, 16)

    x = np.linspace(x_min, x_max, nx, endpoint=False, dtype=float)
    y = np.linspace(y_min, y_max, ny, endpoint=False, dtype=float)
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny

    X, Y = np.meshgrid(x, y, indexing="ij")

    # Initial condition:
    # (u,v)=(1,0) outside the centered square patch of half-width 0.05,
    # (u,v)=(0.5,0.25) inside it.
    u = np.ones((nx, ny), dtype=float)
    v = np.zeros((nx, ny), dtype=float)
    patch = (np.abs(X - 0.5 * (x_min + x_max)) <= 0.05) & (
        np.abs(Y - 0.5 * (y_min + y_max)) <= 0.05
    )
    u[patch] = 0.5
    v[patch] = 0.25

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    def laplacian_periodic(a):
        return (
            (np.roll(a, -1, axis=0) - 2.0 * a + np.roll(a, 1, axis=0)) * inv_dx2
            + (np.roll(a, -1, axis=1) - 2.0 * a + np.roll(a, 1, axis=1)) * inv_dy2
        )

    def rhs(uu, vv):
        uvv = uu * vv * vv
        ru = D_u * laplacian_periodic(uu) - uvv + F * (1.0 - uu)
        rv = D_v * laplacian_periodic(vv) + uvv - (F + k) * vv
        return ru, rv

    # Explicit RK4.  Diffusion CFL for 2D periodic five-point Laplacian:
    # dt roughly <= 1 / (2*D*(1/dx^2 + 1/dy^2)) for forward Euler; RK4 allows
    # a somewhat larger interval, but use a conservative value.  Reaction scale
    # is also limited conservatively.
    max_D = max(D_u, D_v, 1.0e-300)
    dt_diff = 0.20 / (max_D * (inv_dx2 + inv_dy2))
    dt_react = 0.05 / max(F + k + 1.0, 1.0)
    dt_target = min(0.01, dt_diff, dt_react)
    if isinstance(plan, dict):
        if "dt" in plan:
            dt_target = min(float(plan["dt"]), dt_diff, dt_react)
        elif "time_step" in plan:
            dt_target = min(float(plan["time_step"]), dt_diff, dt_react)
    dt_target = max(dt_target, 1.0e-8)

    t = t0
    last_u = u.copy()
    last_v = v.copy()
    last_t = t

    while t < tf - 1.0e-15:
        dt = min(dt_target, tf - t)
        last_u[...] = u
        last_v[...] = v
        last_t = t

        k1u, k1v = rhs(u, v)
        k2u, k2v = rhs(u + 0.5 * dt * k1u, v + 0.5 * dt * k1v)
        k3u, k3v = rhs(u + 0.5 * dt * k2u, v + 0.5 * dt * k2v)
        k4u, k4v = rhs(u + dt * k3u, v + dt * k3v)

        u = u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        v = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        # Keep tiny explicit roundoff excursions from producing unphysical values.
        u = np.maximum(u, 0.0)
        v = np.maximum(v, 0.0)

        t += dt

    # Pointwise residual at the final time.  Since only the numerical final
    # state is returned, approximate u_t and v_t from the last accepted step and
    # subtract the spatial/reaction RHS evaluated at the final state.
    final_rhs_u, final_rhs_v = rhs(u, v)
    if tf > t0 and t > last_t:
        du_dt_num = (u - last_u) / (t - last_t)
        dv_dt_num = (v - last_v) / (t - last_t)
        res_u = du_dt_num - final_rhs_u
        res_v = dv_dt_num - final_rhs_v
    else:
        res_u = -final_rhs_u
        res_v = -final_rhs_v

    sol = np.stack([u, v], axis=0)
    residual = np.stack([res_u, res_v], axis=0)

    return {
        "u": sol,
        "coords": {
            "component": np.array(["u", "v"]),
            "x": x,
            "y": y,
            "t": np.array([tf], dtype=float),
        },
        "t": np.array([tf], dtype=float),
        "residual": residual,
    }
