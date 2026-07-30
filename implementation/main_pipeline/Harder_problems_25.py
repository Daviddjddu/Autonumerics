problems = [
  {
    "id": "laplace_2d_lshape_reentrant_singularity",
    "family": "laplace",
    "dimension": 2,
    "order": 2,
    "time_dependent": False,
    "linear": True,
    "stiff": False,
    "description": """
Solve the 2D Laplace equation -Delta u = 0 on the L-shaped domain
Omega = (-1,1)^2 minus ([0,1] x [-1,0]).
Use Dirichlet boundary conditions given by the exact singular solution.
Let the exact solution be u(r,theta) = r^(2/3)*sin((2/3)*theta), where
(r,theta) are polar coordinates centered at the re-entrant corner (0,0),
with theta chosen continuously on Omega so that theta in [0, 3*pi/2].
Analytic solution: r^(2/3)*sin((2/3)*theta).
""".strip(),
    "domain": {
        "description": "L-shaped domain Omega = (-1,1)^2 minus ([0,1] x [-1,0])",
        "bounds": {"x": [-1.0, 1.0], "y": [-1.0, 1.0]},
        "excluded_region": {"x": [0.0, 1.0], "y": [-1.0, 0.0]},
    },
    "analytic_solution": {
        "type": "explicit",
        "expression": "r**(2/3) * np.sin((2/3) * theta)",
        "space_variables": ["x", "y"],
        "coordinate_system": "polar",
        "polar_origin": [0.0, 0.0],
        "theta_range": [0.0, 4.71238898038469],
    },
  },
  {
    "id": "poisson_2d_unit_disk_smooth_manufactured",
    "family": "poisson",
    "dimension": 2,
    "order": 2,
    "time_dependent": False,
    "linear": True,
    "stiff": False,
    "description": """
Solve the 2D Poisson equation -Delta u = f on the unit disk x^2 + y^2 < 1.
Use homogeneous Dirichlet boundary conditions u = 0 on x^2 + y^2 = 1.
Let the exact solution be u(x,y) = (1 - x^2 - y^2)*(x^3 - 3*x*y^2).
Set the forcing to f(x,y) = 16*(x^3 - 3*x*y^2).
Analytic solution: (1 - x^2 - y^2)*(x^3 - 3*x*y^2).
""".strip(),
  },
  {
    "id": "convection_diffusion_1d_boundary_layer_eps1e3",
    "family": "convection_diffusion",
    "dimension": 1,
    "order": 2,
    "time_dependent": False,
    "linear": True,
    "stiff": True,
    "description": """
Solve the steady 1D convection-diffusion equation -eps*u_xx + u_x = 0 on x in [0,1].
Take eps = 1e-3.
Use Dirichlet boundary conditions u(0) = 0 and u(1) = 1.
Analytic solution: u(x) = (exp((x-1)/eps) - exp(-1/eps)) / (1 - exp(-1/eps)).
""".strip(),
  },
  {
    "id": "euler_1d_sod_shock_tube",
    "family": "euler",
    "dimension": 1,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D compressible Euler equations in conservative form U_t + F(U)_x = 0
on x in [0,1], t in [0,0.2].
Take gamma = 1.4 and use outflow boundary conditions.
Use primitive-variable initial data (rho,u,p) = (1,0,1) for x < 0.5 and
(rho,u,p) = (0.125,0,0.1) for x >= 0.5.
Take U = [rho, rho*u, E]^T with E = p/(gamma-1) + 0.5*rho*u^2.
Reference solution: Sod shock-tube Riemann solution.
""".strip(),
  },
  {
    "id": "euler_1d_shu_osher",
    "family": "euler",
    "dimension": 1,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D compressible Euler equations in conservative form U_t + F(U)_x = 0
on x in [-5,5], t in [0,1.8].
Take gamma = 1.4 and use outflow boundary conditions.
Use primitive-variable initial data (rho,u,p) = (3.857143, 2.629369, 10.333333)
for x < -4 and (rho,u,p) = (1 + 0.2*sin(5*x), 0, 1) for x >= -4.
Take U = [rho, rho*u, E]^T with E = p/(gamma-1) + 0.5*rho*u^2.
Reference solution: Shu-Osher shock-entropy interaction benchmark.
""".strip(),
  },
  {
    "id": "euler_2d_double_mach_reflection",
    "family": "euler",
    "dimension": 2,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 2D compressible Euler equations in conservative form
U_t + F(U)_x + G(U)_y = 0 on [0,4]x[0,1], t in [0,0.2].
Take gamma = 1.4.
A Mach 10 shock is initially located along the line x = 1/6 + y/sqrt(3).
Use state ahead of the shock (rho,u,v,p) = (1.4, 0, 0, 1) and state behind
the shock (rho,u,v,p) = (8.0, 8.25*cos(pi/6), -8.25*sin(pi/6), 116.5).
Use left inflow with post-shock state, right outflow, bottom reflective wall
for x > 1/6 with post-shock inflow for x <= 1/6, and top boundary given by
time-dependent continuation of the incident shock.
Reference solution: double Mach reflection benchmark.
""".strip(),
  },
  {
    "id": "porous_medium_1d_barenblatt_m2",
    "family": "porous_medium",
    "dimension": 1,
    "order": 2,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D porous-medium equation u_t = (u^2)_xx on x in [-4,4], t in [1,3].
Use homogeneous Dirichlet boundary conditions u(-4,t) = u(4,t) = 0.
Use the exact Barenblatt-type solution
u(x,t) = t^(-1/3)*max(0, 0.5 - x^2/(12*t^(2/3))).
The initial condition at t = 1 is
u(x,1) = max(0, 0.5 - x^2/12).
Analytic solution: t^(-1/3)*max(0, 0.5 - x^2/(12*t^(2/3))).
""".strip(),
  },
  {
    "id": "kuramoto_sivashinsky_1d_longtime",
    "family": "kuramoto_sivashinsky",
    "dimension": 1,
    "order": 4,
    "time_dependent": True,
    "linear": False,
    "stiff": True,
    "description": """
Solve the 1D Kuramoto-Sivashinsky equation u_t + u*u_x + u_xx + u_xxxx = 0
on x in [0,32*pi], t in [0,100].
Use periodic boundary conditions.
Initial condition: u(x,0) = cos(x/16)*(1 + sin(x/16)).
No analytic solution is assumed.
""".strip(),
  },
  {
    "id": "poisson_2d_slit_domain_crack_tip",
    "family": "poisson",
    "dimension": 2,
    "order": 2,
    "time_dependent": False,
    "linear": True,
    "stiff": False,
    "description": """
Solve the 2D Poisson equation -Delta u = 0 on the slit domain
Omega = { (x,y) : -1 < x < 1, -1 < y < 1 } \\ { (x,0) : 0 <= x < 1 }.
The removed line segment is an internal boundary slit, with crack tip at (0,0).
Use Dirichlet boundary conditions on the outer square boundary and on both sides
of the slit, with boundary values given by the exact singular solution.
Let the exact solution be u(r,theta) = r^(1/2)*sin(theta/2). Use polar
coordinates centered at the crack tip:
r = sqrt(x^2 + y^2), theta = atan2(y,x), with the branch cut along the positive
x-axis slit. For numerical evaluation, take theta in [0,2*pi) by replacing
negative atan2 values with theta + 2*pi; thus the upper side of the slit has
theta = 0 and the lower side has theta = 2*pi.
Analytic solution: r^(1/2)*sin(theta/2).
""".strip(),
    "targets": [
      "irregular domain",
      "singularity",
      "geometry awareness"
    ]
  },
  {
    "id": "biharmonic_2d_lshape_clamped_manufactured",
    "family": "biharmonic",
    "dimension": 2,
    "order": 4,
    "time_dependent": False,
    "linear": True,
    "stiff": False,
    "description": """
Solve the 2D biharmonic equation Delta^2 u = f on the L-shaped domain
Omega = (-1,1)^2 minus ([0,1] x [-1,0]).
Use clamped boundary conditions u = 0 and du/dn = 0 on the entire boundary.
Let the manufactured exact solution be
u(x,y) = x^2*y^2*(x^2-1)^2*(y^2-1)^2 restricted to Omega.
This polynomial satisfies u = 0 and du/dn = 0 on the outer square boundary and
on the re-entrant L-shape edges x = 0, -1 <= y <= 0 and y = 0, 0 <= x <= 1.
Use the forcing
f(x,y) = (360*x^2-48)*y^2*(y^2-1)^2
       + 2*(30*x^4-24*x^2+2)*(30*y^4-24*y^2+2)
       + (360*y^2-48)*x^2*(x^2-1)^2,
which is Delta^2 u for this manufactured solution.
Analytic solution: x^2*y^2*(x^2-1)^2*(y^2-1)^2.
""".strip(),
    "targets": [
      "higher order",
      "irregular domain",
      "plan robustness"
    ]
  },
  {
    "id": "helmholtz_2d_annulus_high_frequency",
    "family": "helmholtz",
    "dimension": 2,
    "order": 2,
    "time_dependent": False,
    "linear": True,
    "stiff": False,
    "description": """
Solve the 2D Helmholtz equation -Delta u - k^2*u = f on the annulus
Omega = { (x,y) : 0.5^2 < x^2 + y^2 < 1 }.
Take k = 30.
Use Dirichlet boundary conditions given by the exact solution
u(r,theta) = J_3(k*r)*cos(3*theta), where J_3 is the Bessel function of order 3.
For this Bessel mode, Delta u + k^2*u = 0 in the annulus, so set f = 0.
Analytic solution: J_3(k*r)*cos(3*theta).
""".strip(),
    "targets": [
      "curved domain",
      "oscillatory solution",
      "selector quality"
    ]
  },
  {
    "id": "advection_2d_zalesak_disk_rotation",
    "family": "advection",
    "dimension": 2,
    "order": 1,
    "time_dependent": True,
    "linear": True,
    "stiff": False,
    "description": """
Solve the 2D linear advection equation phi_t + a(x,y)*phi_x + b(x,y)*phi_y = 0
on [0,1]x[0,1], t in [0,2*pi].
Take the solid-body rotation field a(x,y) = -(y-0.5) and b(x,y) = x-0.5.
Use the Zalesak slotted-disk initial condition centered at (0.5,0.75) with
radius R = 0.15, slot width 0.05, and slot depth 0.25. Let
r(x,y) = sqrt((x-0.5)^2 + (y-0.75)^2). Let the slot be the rectangle
abs(x-0.5) <= 0.025 and 0.65 <= y <= 0.90. Define
phi(x,y,0) = 1 where r(x,y) <= R and the point is not inside the slot, and
phi(x,y,0) = 0 otherwise.
Use homogeneous inflow boundary data phi = 0 on inflow portions of the square boundary
and outflow boundary treatment elsewhere. The slotted disk remains strictly inside the
unit square during the full rotation, so the exact boundary trace is zero.
After one full rotation, the exact solution equals the initial condition.
Analytic solution at t = 2*pi:
phi(x,y,2*pi) = np.where(
    (r(x,y) <= R) & ~((np.abs(x-0.5) <= 0.025) & (y >= 0.65) & (y <= 0.90)),
    1.0,
    0.0
).
""".strip(),
    "targets": [
      "sharp interface",
      "computation saving",
      "detail preservation"
    ]
  },
  {
    "id": "advection_2d_vortex_reversal",
    "family": "advection",
    "dimension": 2,
    "order": 1,
    "time_dependent": True,
    "linear": True,
    "stiff": False,
    "description": """
Solve the 2D linear advection equation phi_t + a(x,y,t)*phi_x + b(x,y,t)*phi_y = 0
on [0,1]x[0,1], t in [0,8].
Take a(x,y,t) = sin(pi*x)^2*sin(2*pi*y)*cos(pi*t/8) and
b(x,y,t) = -sin(pi*y)^2*sin(2*pi*x)*cos(pi*t/8).
Use periodic boundary conditions.
Initial condition: a compact cosine-bell circular hump centered at (0.5,0.75)
with radius R = 0.15. Let r(x,y) = sqrt((x-0.5)^2 + (y-0.75)^2). Define
phi(x,y,0) = 0.5*(1 + cos(pi*r(x,y)/R)) for r(x,y) <= R, and
phi(x,y,0) = 0 for r(x,y) > R.
Because the velocity reverses in time, the exact solution at t = 8 equals the
initial condition.
Analytic solution at t = 8:
phi(x,y,8) = np.where(
    r(x,y) <= R,
    0.5*(1 + np.cos(np.pi*r(x,y)/R)),
    0.0
).
""".strip(),
    "targets": [
      "long-time transport",
      "history decimation",
      "reversibility"
    ]
  },
  {
    "id": "burgers_1d_riemann_step_shock",
    "family": "burgers",
    "dimension": 1,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D inviscid Burgers equation u_t + (u^2/2)_x = 0 on x in [-1,1], t in [0,0.6].
Use outflow boundary conditions.
Initial condition: u(x,0) = 1 for x < 0 and u(x,0) = 0 for x >= 0.
The entropy solution is a shock moving with speed 1/2.
Analytic solution: u(x,t) = 1 for x < t/2 and u(x,t) = 0 for x > t/2.
""".strip(),
    "targets": [
      "shock formation",
      "stability awareness",
      "entropy solution"
    ]
  },
  {
    "id": "euler_1d_leblanc_extreme_shock_tube",
    "family": "euler",
    "dimension": 1,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D compressible Euler equations in conservative form U_t + F(U)_x = 0
on x in [0,9], t in [0,0.06].
Take gamma = 5/3 and use outflow boundary conditions.
Use primitive/internal-energy initial data rho = 1, u = 0, e = 0.1 for x < 3
and rho = 1e-3, u = 0, e = 1e-7 for x >= 3.
Set pressure by p = (gamma-1)*rho*e.
Reference solution: LeBlanc extreme shock-tube benchmark.
""".strip(),
    "targets": [
      "extreme shock",
      "positivity preservation",
      "stability awareness"
    ]
  },
  {
    "id": "buckley_leverett_1d_sharp_front",
    "family": "buckley_leverett",
    "dimension": 1,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D Buckley-Leverett equation S_t + f(S)_x = 0 on x in [0,1], t in [0,0.5].
Take fractional flow f(S) = S^2 / (S^2 + M*(1-S)^2) with M = 0.5.
Use initial condition S(x,0) = 0, left boundary condition S(0,t) = 1, and
outflow boundary condition at x = 1.
Reference solution: self-similar Buckley-Leverett entropy solution with a sharp saturation front.
""".strip(),
    "targets": [
      "nonconvex flux",
      "shock/front tracking",
      "stability awareness"
    ]
  },
  {
    "id": "conservation_law_1d_nonconvex_flux",
    "family": "scalar_conservation_law",
    "dimension": 1,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D scalar conservation law u_t + f(u)_x = 0 on x in [-1,1], t in [0,0.4].
Take the nonconvex flux f(u) = u^2*(1-u)^2 and use outflow boundary conditions.
Initial condition: u(x,0) = 0.8 for x < 0 and u(x,0) = 0.2 for x >= 0.
Reference solution: Riemann solution for a nonconvex flux.
""".strip(),
    "targets": [
      "nonconvex flux",
      "plan selection",
      "Riemann structure"
    ]
  },
  {
    "id": "eikonal_2d_point_source_obstacle",
    "family": "eikonal",
    "dimension": 2,
    "order": 1,
    "time_dependent": False,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 2D static Eikonal equation |grad(u)| = 1 in
Omega = [0,1]x[0,1] with B((0.5,0.5), 0.15) removed.
Use Dirichlet seed data u = 0 at the point source (0.1,0.1), represented
numerically by fixing the nearest grid node or a small seed ball around the source.
Treat the removed disk and the outer square boundary as impenetrable/state-constraint
boundaries: characteristics may travel around the obstacle but not through it or out of
the square.
Interpret u as the travel-time distance function around the obstacle.
No analytic solution is assumed.
""".strip(),
    "targets": [
      "nonsmooth solution",
      "irregular domain",
      "Hamilton-Jacobi handling"
    ]
  },
  {
    "id": "mhd_1d_brio_wu_shock_tube",
    "family": "mhd",
    "dimension": 1,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D ideal MHD equations on x in [0,1], t in [0,0.1].
Take gamma = 2 and constant B_x = 0.75.
Use left state rho = 1, u = 0, v = 0, w = 0, p = 1, B_y = 1, B_z = 0 for x < 0.5
and right state rho = 0.125, u = 0, v = 0, w = 0, p = 0.1, B_y = -1, B_z = 0
for x >= 0.5.
Use outflow boundary conditions.
Reference solution: Brio-Wu MHD shock-tube benchmark.
""".strip(),
    "targets": [
      "multi-field hyperbolic system",
      "stability awareness",
      "positivity"
    ]
  },
  {
    "id": "mhd_2d_orszag_tang_vortex",
    "family": "mhd",
    "dimension": 2,
    "order": 1,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 2D ideal MHD equations on [0,1]x[0,1], t in [0,0.5].
Take gamma = 5/3 and use periodic boundary conditions.
Initial condition: rho = 25/(36*pi), p = 5/(12*pi), u(x,y,0) = -sin(2*pi*y),
v(x,y,0) = sin(2*pi*x), B_x(x,y,0) = -sin(2*pi*y), and
B_y(x,y,0) = sin(4*pi*x).
Reference solution: Orszag-Tang vortex benchmark.
""".strip(),
    "targets": [
      "2D shock interaction",
      "multi-field coupling",
      "history decimation"
    ]
  },
  {
    "id": "allen_cahn_2d_small_epsilon_metastable",
    "family": "allen_cahn",
    "dimension": 2,
    "order": 2,
    "time_dependent": True,
    "linear": False,
    "stiff": True,
    "description": """
Solve the 2D Allen-Cahn equation u_t = eps^2*Delta u - (u^3 - u)
on [-1,1]x[-1,1], t in [0,0.2].
Take eps = 0.01 and use periodic boundary conditions.
Initial condition: u(x,y,0) = tanh((sqrt((x-0.2)^2 + (y+0.1)^2) - 0.35)/(sqrt(2)*eps))
+ 0.05*cos(4*pi*x)*cos(4*pi*y).
No analytic solution is assumed.
""".strip(),
    "targets": [
      "stiff interface dynamics",
      "stability awareness",
      "time-step control"
    ]
  },
  {
    "id": "cahn_hilliard_2d_spinodal_decomposition",
    "family": "cahn_hilliard",
    "dimension": 2,
    "order": 4,
    "time_dependent": True,
    "linear": False,
    "stiff": True,
    "description": """
Solve the 2D Cahn-Hilliard equation u_t = Delta(-eps^2*Delta u + u^3 - u)
on [0,1]x[0,1], t in [0,0.05].
Take eps = 0.02 and use periodic boundary conditions.
Initial condition: u(x,y,0) = 0.05*cos(2*pi*x)*cos(2*pi*y) + 0.01*cos(6*pi*x)*cos(4*pi*y).
No analytic solution is assumed.
""".strip(),
    "targets": [
      "fourth order",
      "stiffness",
      "computation saving"
    ]
  },
  {
    "id": "gray_scott_2d_spot_splitting",
    "family": "gray_scott",
    "dimension": 2,
    "order": 2,
    "time_dependent": True,
    "linear": False,
    "stiff": True,
    "description": """
Solve the 2D Gray-Scott system on [0,1]x[0,1], t in [0,4000].
Use periodic boundary conditions.
Take u_t = D_u*Delta u - u*v^2 + F*(1-u) and
v_t = D_v*Delta v + u*v^2 - (F+k)*v with
D_u = 2e-5, D_v = 1e-5, F = 0.04, and k = 0.06.
Initial condition: u = 1 and v = 0 everywhere except in the square
|x-0.5| <= 0.05, |y-0.5| <= 0.05, where u = 0.5 and v = 0.25.
No analytic solution is assumed.
""".strip(),
    "targets": [
      "long-time simulation",
      "snapshot decimation",
      "stiff multiscale dynamics"
    ]
  },
  {
    "id": "stefan_1d_one_phase_similarity",
    "family": "stefan",
    "dimension": 1,
    "order": 2,
    "time_dependent": True,
    "linear": False,
    "stiff": False,
    "description": """
Solve the 1D one-phase Stefan problem u_t = u_xx on 0 < x < s(t), t in [1e-3,1].
Use boundary conditions u(0,t) = 1 and u(s(t),t) = 0, together with the
Stefan condition s'(t) = -u_x(s(t),t).
Take the exact similarity solution
u(x,t) = 1 - erf(x/(2*sqrt(t))) / erf(lambda) and
s(t) = 2*lambda*sqrt(t), with lambda = 0.6200626333135955.
Use the initial free boundary s(1e-3) = 2*lambda*sqrt(1e-3) and initial condition
u(x,1e-3) = 1 - erf(x/(2*sqrt(1e-3))) / erf(lambda) for 0 < x < s(1e-3).
Analytic solution: u(x,t) = 1 - erf(x/(2*sqrt(t))) / erf(lambda),
s(t) = 2*lambda*sqrt(t).
""".strip(),
    "targets": [
      "moving boundary",
      "geometry evolution",
      "verification with exact interface"
    ]
  },
  {
    "id": "fisher_kpp_1d_stiff_front",
    "family": "fisher_kpp",
    "dimension": 1,
    "order": 2,
    "time_dependent": True,
    "linear": False,
    "stiff": True,
    "description": """
Solve the 1D Fisher-KPP equation u_t = D*u_xx + r*u*(1-u) on x in [0,1], t in [0,0.2].
Take D = 1e-4 and r = 100.
Use homogeneous Neumann boundary conditions.
Initial condition: u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01.
No analytic solution is assumed.
""".strip(),
    "targets": [
      "stiff reaction",
      "front propagation",
      "stability awareness"
    ]
  }
]
