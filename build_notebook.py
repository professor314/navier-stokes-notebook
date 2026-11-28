"""Builds navier_stokes.ipynb from plain Python strings."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ---------------------------------------------------------------- intro
md(r"""
# Navier-Stokes, one term at a time

In September and November 2026, two teams used AI systems to claim proofs about the Navier-Stokes equations, the equations for how water and air move. One of those claims, if it holds up, settles a $1 million Millennium Prize Problem that was open for 26 years.

The headlines say "AI solved Navier-Stokes." That's hard to make sense of unless you know what the equations say. This notebook builds them up piece by piece in plain NumPy, watches each piece do its job, then puts them together into a small fluid simulator. At the end we look at what "blow-up" means and what was actually claimed.

**You need:** some physics (F = ma, what a derivative is) and some Python. No fluid dynamics.

**What's in here:**

1. The equation and what each term means
2. Diffusion (viscosity) on its own
3. Advection on its own, and how it makes shocks
4. Pressure, and what "incompressible" means
5. All the terms together: a 2D fluid solver in about 50 lines
6. The Reynolds number: smooth flow vs a vortex street
7. How computer graphics fakes fluids fast (and a bigger simulation in Taichi)
8. Why 3D is harder than 2D, and what blow-up means
9. The 2026 AI claims, with links

Running every cell takes about 3 to 5 minutes on a laptop, longer on Binder. The slow cells say so.
""")

code(r"""
import io
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image
from IPython.display import Image as ShowImage, display
from scipy.ndimage import map_coordinates

plt.rcParams["figure.dpi"] = 100
plt.rcParams["image.origin"] = "lower"   # row 0 at the bottom, like a y axis
rng = np.random.default_rng(0)


def gif(frames, cmap="magma", vmin=None, vmax=None, fps=20, scale=2, save_as=None):
    '''Turn a list of 2D arrays (or RGB arrays) into an animated GIF shown inline.'''
    frames = [np.asarray(f) for f in frames]
    if frames[0].ndim == 2:
        lo = min(f.min() for f in frames) if vmin is None else vmin
        hi = max(f.max() for f in frames) if vmax is None else vmax
        cmap_fn = plt.get_cmap(cmap)
        rgb = [cmap_fn(np.clip((f - lo) / (hi - lo + 1e-12), 0, 1))[..., :3] for f in frames]
    else:
        rgb = [np.clip(f, 0, 1) for f in frames]
    imgs = []
    for f in rgb:
        img = Image.fromarray((f[::-1] * 255).astype(np.uint8))   # flip so y points up
        if scale != 1:
            img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
        imgs.append(img)
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)
    if save_as:
        with open(save_as, "wb") as fh:
            fh.write(buf.getvalue())
    return ShowImage(data=buf.getvalue(), format="gif")
""")

# ---------------------------------------------------------------- 1 equation
md(r"""
## 1. The equation

For a fluid that can't be squeezed (water, or air moving well below the speed of sound), the Navier-Stokes equations are:

$$
\underbrace{\frac{\partial \mathbf{u}}{\partial t}}_{\text{change at a point}}
+ \underbrace{(\mathbf{u}\cdot\nabla)\,\mathbf{u}}_{\text{advection}}
= \underbrace{-\frac{1}{\rho}\nabla p}_{\text{pressure}}
+ \underbrace{\nu\,\nabla^2 \mathbf{u}}_{\text{viscosity}}
+ \underbrace{\mathbf{f}}_{\text{outside force}}
\qquad\qquad
\underbrace{\nabla\cdot\mathbf{u} = 0}_{\text{incompressible}}
$$

It's Newton's F = ma for a tiny blob of fluid, divided by the blob's mass. The left side is the blob's acceleration. The right side is every force per unit mass acting on it.

| Symbol | Name | What it means |
|---|---|---|
| $\mathbf{u}(x, y, z, t)$ | velocity field | An arrow at every point in space saying which way and how fast the fluid there is moving |
| $\partial \mathbf{u}/\partial t$ | time derivative | How the velocity at one fixed spot changes |
| $(\mathbf{u}\cdot\nabla)\mathbf{u}$ | advection | The fluid carries its own velocity along with it. This is the only nonlinear term, and it causes most of the trouble |
| $p$ | pressure | Pushes fluid from high pressure toward low pressure |
| $\rho$ | density | Mass per volume. Constant here |
| $\nu$ | kinematic viscosity | How syrupy the fluid is. About $10^{-6}$ m²/s for water and $10^{-3}$ or more for honey |
| $\nabla^2 \mathbf{u}$ | Laplacian | How different the velocity at a point is from the average of its neighbors |
| $\mathbf{f}$ | forcing | Gravity, a fan, a spoon stirring. Often zero |
| $\nabla\cdot\mathbf{u} = 0$ | divergence-free | Fluid can't pile up or thin out anywhere. What flows into a box flows out |

Why "advection" counts as part of the acceleration: a blob of fluid moves. Its acceleration is the change at a fixed spot **plus** the change from drifting into a spot where the flow is different. A leaf in a river speeds up as it drifts into faster water, even if the river itself never changes. That second part is $(\mathbf{u}\cdot\nabla)\mathbf{u}$.

The plan from here: turn off every term but one, watch what that term does, then add them back.
""")

md(r"""
### A velocity field, and what the Laplacian measures

Before the physics, two pictures. First, a velocity field is just an arrow at every grid point. Here's a single swirl (a vortex):
""")

code(r"""
n = 21
x = np.linspace(-1, 1, n)
X, Y = np.meshgrid(x, x)
r2 = X**2 + Y**2
U = -Y * np.exp(-3 * r2)      # a smooth swirl: velocity goes around the center
V = X * np.exp(-3 * r2)

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].quiver(X, Y, U, V, np.hypot(U, V), cmap="viridis")
ax[0].set_title("velocity field u(x, y): one arrow per point")
ax[0].set_aspect("equal")
xs = np.linspace(-1, 1, 200)
Xs, Ys = np.meshgrid(xs, xs)
Us, Vs = -Ys * np.exp(-3 * (Xs**2 + Ys**2)), Xs * np.exp(-3 * (Xs**2 + Ys**2))
ax[1].streamplot(xs, xs, Us, Vs, color=np.hypot(Us, Vs), cmap="viridis", density=1.4)
ax[1].set_title("same field drawn as streamlines")
ax[1].set_aspect("equal")
plt.show()
""")

md(r"""
The Laplacian on a grid has a friendly form. In 1D:

$$\nabla^2 u \approx \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2} = \frac{2}{\Delta x^2}\left(\underbrace{\tfrac{u_{i+1}+u_{i-1}}{2}}_{\text{neighbors' average}} - u_i\right)$$

So it's positive where a point sits **below** its neighbors (a valley) and negative where it sits **above** them (a peak). The viscosity term $\nu \nabla^2 u$ pushes peaks down and valleys up.
""")

code(r"""
nx = 200
dx = 1 / nx
x = np.arange(nx) * dx
u = np.exp(-((x - 0.35) / 0.05) ** 2) - 0.6 * np.exp(-((x - 0.7) / 0.08) ** 2)
lap = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
ax[0].plot(x, u)
ax[0].set_ylabel("u")
ax[0].set_title("a peak and a valley")
ax[1].plot(x, lap, color="C3")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("Laplacian of u")
ax[1].set_title("negative on the peak (push it down), positive in the valley (push it up)")
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------- 2 diffusion
md(r"""
## 2. Viscosity alone: diffusion

Turn off everything except viscosity:

$$\frac{\partial u}{\partial t} = \nu \frac{\partial^2 u}{\partial x^2}$$

This is the heat equation. Viscosity is internal friction: fast fluid drags its slow neighbors along and slow fluid holds the fast fluid back, so differences in velocity smooth out.

To simulate it, step forward in time with the simplest rule there is (forward Euler): new value = old value + time step × rate of change.
""")

code(r"""
def diffuse_explicit(u, nu, dx, dt, steps):
    '''Forward Euler for du/dt = nu * d2u/dx2 on a periodic line.'''
    u = u.copy()
    for _ in range(steps):
        lap = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
        u = u + dt * nu * lap
    return u


nu = 1e-3
dt = 0.2 * dx**2 / nu          # safe: below the limit we'll find in a minute
u0 = np.where(np.abs(x - 0.5) < 0.1, 1.0, 0.0)   # a square bump of fast fluid

plt.figure(figsize=(9, 4))
for t in [0, 0.5, 2, 8, 30]:
    plt.plot(x, diffuse_explicit(u0, nu, dx, dt, int(t / dt)), label=f"t = {t}")
plt.title("viscosity smooths the bump and spreads it out")
plt.legend()
plt.show()
""")

md(r"""
### Mistake worth making: the time step limit

Forward Euler only works if $\Delta t \le \Delta x^2 / (2\nu)$. Go a little over and small wiggles grow every step until the numbers explode. This is the first time the simulation, rather than the physics, decides what happens. It comes back in the computer graphics section.
""")

code(r"""
limit = dx**2 / (2 * nu)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, factor in zip(ax, [0.95, 1.05]):
    dt_try = factor * limit
    a.plot(x, diffuse_explicit(u0, nu, dx, dt_try, 300))
    a.set_title(f"dt = {factor:.2f} x limit, 300 steps")
plt.show()
""")

md(r"""
In 2D the same rule uses four neighbors instead of two. Here it smooths out a sharp pattern. Viscosity alone can only blur. It never makes anything sharper.
""")

code(r"""
def laplacian2d(q, dx):
    return (np.roll(q, 1, 0) + np.roll(q, -1, 0) + np.roll(q, 1, 1) + np.roll(q, -1, 1) - 4 * q) / dx**2

n2 = 128
d2 = 1 / n2
yy, xx = np.mgrid[0:n2, 0:n2] * d2
pattern = ((np.floor(xx * 8) + np.floor(yy * 8)) % 2).astype(float)   # checkerboard
nu2 = 2e-4
dt2 = 0.2 * d2**2 / nu2
frames = []
q = pattern.copy()
for k in range(60):
    frames.append(q.copy())
    for _ in range(8):
        q = q + dt2 * nu2 * laplacian2d(q, d2)
gif(frames, cmap="viridis", fps=15)
""")

# ---------------------------------------------------------------- 3 advection
md(r"""
## 3. Advection alone: the fluid carries things

Now turn off viscosity and pressure. Start with something simpler than the real advection term: a fixed wind of speed $c$ carrying a pattern $q$ along.

$$\frac{\partial q}{\partial t} + c\,\frac{\partial q}{\partial x} = 0$$

The exact answer is the starting shape, sliding right at speed $c$ without changing. The simple numerical method ("upwind": look at the neighbor the wind comes from) moves it, but also smears it, as if there were some viscosity. That fake smearing is called **numerical diffusion**. Every grid simulation has some, and it matters later.
""")

code(r"""
def advect_upwind(q, c, dx, dt, steps):
    '''Upwind scheme for dq/dt + c dq/dx = 0 with c > 0, periodic.'''
    q = q.copy()
    for _ in range(steps):
        q = q - c * dt / dx * (q - np.roll(q, 1))
    return q


c = 1.0
dt = 0.5 * dx / c                 # CFL number 0.5: move half a cell per step
t_end = 1.0                       # one full trip around the periodic box
q_num = advect_upwind(u0, c, dx, dt, int(t_end / dt))

plt.figure(figsize=(9, 4))
plt.plot(x, u0, "k--", label="exact (back where it started)")
plt.plot(x, q_num, label="upwind after one lap")
plt.title("advection moves the shape; the simple method also blurs it")
plt.legend()
plt.show()
""")

md(r"""
### Now let the fluid carry itself

In real advection the "wind" is the fluid's own velocity. In 1D that's Burgers' equation:

$$\frac{\partial u}{\partial t} + u\,\frac{\partial u}{\partial x} = 0$$

Fast parts move faster than slow parts, so the fast fluid catches up with the slow fluid in front of it. The wave front gets steeper and steeper until it's a cliff, a **shock**. This is the nonlinearity at the heart of Navier-Stokes, and in 1D it makes a slope go infinite in finite time. Hold onto that idea for section 8.

(The code writes $u\,\partial u/\partial x$ as $\partial(u^2/2)/\partial x$. It's the same thing for smooth $u$ and behaves better at the shock.)
""")

code(r"""
def burgers(u, nu, dx, dt, steps):
    '''Viscous Burgers: du/dt + d(u^2/2)/dx = nu d2u/dx2, with u > 0 everywhere.'''
    u = u.copy()
    for _ in range(steps):
        flux = 0.5 * u**2
        adv = (flux - np.roll(flux, 1)) / dx                       # upwind, valid since u > 0
        lap = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
        u = u + dt * (-adv + nu * lap)
    return u


nx_b = 400
dx_b = 1 / nx_b
xb = np.arange(nx_b) * dx_b
ub0 = 1 + 0.5 * np.sin(2 * np.pi * xb)
dt_b = 0.3 * dx_b / 1.5

plt.figure(figsize=(9, 4))
for t in [0, 0.1, 0.2, 0.3, 0.5]:
    plt.plot(xb, burgers(ub0, 0.0, dx_b, dt_b, int(t / dt_b)), label=f"t = {t}")
plt.title("Burgers, no viscosity: the wave steepens into a shock (around t = 0.32)")
plt.legend()
plt.show()
""")

md(r"""
The steepening is easier to see moving:
""")

code(r"""
frames = []
u = ub0.copy()
for k in range(80):
    fig, ax = plt.subplots(figsize=(5, 2.5), dpi=80)
    ax.plot(xb, u, lw=2)
    ax.set_ylim(0.4, 1.6)
    ax.set_title(f"t = {k * 8 * dt_b:.2f}")
    fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[::-1, :, :3] / 255)
    plt.close(fig)
    u = burgers(u, 0.0, dx_b, dt_b, 8)
gif(frames, fps=15, scale=1)
""")

# ---------------------------------------------------------------- 3b fight
md(r"""
### Advection vs viscosity

Put viscosity back in. Advection sharpens and viscosity smooths, so the front settles at a thickness where they balance. Less viscosity, thinner front.

The ratio of the two effects is the **Reynolds number**, $Re = UL/\nu$ (a typical speed times a typical size, divided by viscosity). Big $Re$ means advection wins. A swimming bacterium has $Re \approx 10^{-4}$, a swimming person about $10^6$, a jet airliner about $10^8$. Water and air in daily life are nearly always at high $Re$, which is why they're so messy.
""")

code(r"""
plt.figure(figsize=(9, 4))
for nu_b in [2e-2, 5e-3, 1e-3]:
    dt_v = min(0.3 * dx_b / 1.5, 0.2 * dx_b**2 / nu_b)
    ub = burgers(ub0, nu_b, dx_b, dt_v, int(0.6 / dt_v))
    plt.plot(xb, ub, label=f"nu = {nu_b:g}   (Re ~ {1.0 * 1.0 / nu_b:.0f})")
plt.title("t = 0.6: viscosity sets how sharp the front gets")
plt.legend()
plt.show()
""")

# ---------------------------------------------------------------- 4 pressure
md(r"""
## 4. Pressure and "you can't squeeze water"

The last condition, $\nabla\cdot\mathbf{u} = 0$, says the fluid can't bunch up or spread out. The **divergence** $\nabla\cdot\mathbf{u} = \partial u/\partial x + \partial v/\partial y$ measures net outflow at a point: positive means fluid leaving (a source), negative means fluid arriving (a sink). Incompressible flow has zero everywhere.

Advection and viscosity don't respect that rule on their own. Pressure is what enforces it. Pressure doesn't have its own equation of motion here. It's whatever push is needed, at every instant, to keep the divergence at zero. If fluid starts piling up somewhere, pressure rises there and pushes it away.

A math fact makes this concrete (the Helmholtz decomposition): any velocity field splits into a divergence-free part plus the gradient of some scalar. The pressure term removes exactly the gradient part. On a periodic grid this takes a few lines with the FFT, because derivatives become multiplication by $ik$.
""")

code(r"""
def smooth_random_field(n, k_cut=4, seed=1):
    '''Random smooth 2D field: random Fourier modes, keep only long waves.'''
    r = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    KX, KY = np.meshgrid(k, k)
    mask = np.hypot(KX, KY) < k_cut
    out = []
    for _ in range(2):
        noise = np.fft.fft2(r.standard_normal((n, n))) * mask
        out.append(np.real(np.fft.ifft2(noise)))
    s = max(np.abs(out[0]).max(), np.abs(out[1]).max())
    return out[0] / s, out[1] / s


def project(u, v, dx):
    '''Remove the gradient part of (u, v). What's left has zero divergence.'''
    n_y, n_x = u.shape
    kx = 2 * np.pi * np.fft.fftfreq(n_x, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(n_y, d=dx)
    KX, KY = np.meshgrid(kx, ky)
    K2 = KX**2 + KY**2
    K2[0, 0] = 1.0
    uh, vh = np.fft.fft2(u), np.fft.fft2(v)
    div_h = 1j * KX * uh + 1j * KY * vh          # divergence in Fourier space
    phi_h = div_h / (-K2)                         # solve Laplacian(phi) = div
    uh -= 1j * KX * phi_h                         # subtract grad(phi)
    vh -= 1j * KY * phi_h
    return np.real(np.fft.ifft2(uh)), np.real(np.fft.ifft2(vh))


def divergence(u, v, dx):
    n_y, n_x = u.shape
    kx = 2 * np.pi * np.fft.fftfreq(n_x, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(n_y, d=dx)
    KX, KY = np.meshgrid(kx, ky)
    return np.real(np.fft.ifft2(1j * KX * np.fft.fft2(u) + 1j * KY * np.fft.fft2(v)))


n_p = 64
dx_p = 1 / n_p
u_r, v_r = smooth_random_field(n_p)
u_p, v_p = project(u_r, v_r, dx_p)
div_before = divergence(u_r, v_r, dx_p)
div_after = divergence(u_p, v_p, dx_p)
print(f"largest |divergence| before: {np.abs(div_before).max():.3f}")
print(f"largest |divergence| after:  {np.abs(div_after).max():.2e}")

g = np.arange(n_p) * dx_p
s = slice(None, None, 3)
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
lim = np.abs(div_before).max()
for a, (uu, vv, title) in zip(ax, [(u_r, v_r, "random field"),
                                    (u_r - u_p, v_r - v_p, "part pressure removes (a gradient)"),
                                    (u_p, v_p, "what's left: divergence-free")]):
    a.imshow(divergence(uu, vv, dx_p), extent=[0, 1, 0, 1], cmap="RdBu_r", vmin=-lim, vmax=lim)
    a.quiver(g[s], g[s], uu[s, s], vv[s, s], scale=15)
    a.set_title(title)
plt.suptitle("color = divergence (red: fluid leaving, blue: fluid piling up)")
plt.show()
""")

md(r"""
The middle panel is all sources and sinks, arrows pointing straight out of red and into blue. That's the part a real fluid can't have. The right panel is all swirls, which is what water does.
""")

# ---------------------------------------------------------------- 5 solver
md(r"""
## 5. All together: a 2D fluid solver

Now combine everything. A common trick is **operator splitting**: each time step, apply one term at a time.

1. **Advect.** Carry the velocity (and any dye) along with the flow.
2. **Diffuse.** Apply viscosity.
3. **Project.** Apply pressure to remove any divergence.
4. **Force**, if there is one.

Two upgrades over the 1D code above, both from computer graphics (section 7 explains why):

- **Semi-Lagrangian advection.** Instead of differences between neighbors, ask "where did the fluid now at this grid point come from a moment ago?" Trace backward along the velocity and read the old value there by interpolation. This never blows up, however big the time step.
- **Viscosity and pressure in Fourier space**, solved exactly for each wave. Also can't blow up.

This is close to Jos Stam's "stable fluids" method from 1999, on a periodic box (anything leaving the right edge comes back on the left).
""")

code(r"""
class Fluid2D:
    '''Incompressible 2D Navier-Stokes on a periodic grid.
    u, v: velocity in x and y. Arrays are indexed [row = y, column = x].'''

    def __init__(self, nx, ny, lx=1.0, nu=1e-4):
        self.nx, self.ny, self.nu = nx, ny, nu
        self.dx = lx / nx
        kx = 2 * np.pi * np.fft.fftfreq(nx, d=self.dx)
        ky = 2 * np.pi * np.fft.fftfreq(ny, d=self.dx)
        self.KX, self.KY = np.meshgrid(kx, ky)
        self.K2 = self.KX**2 + self.KY**2
        self.K2[0, 0] = 1.0
        rows, cols = np.mgrid[0:ny, 0:nx]
        self.rows, self.cols = rows.astype(float), cols.astype(float)
        self.x = (self.cols + 0.5) * self.dx            # cell centers
        self.y = (self.rows + 0.5) * self.dx
        self.u = np.zeros((ny, nx))
        self.v = np.zeros((ny, nx))

    def advect(self, q, dt):
        '''Semi-Lagrangian: value now = old value at the point the fluid came from.'''
        back_rows = self.rows - dt * self.v / self.dx
        back_cols = self.cols - dt * self.u / self.dx
        return map_coordinates(q, [back_rows, back_cols], order=3, mode="grid-wrap")

    def diffuse_and_project(self, dt):
        uh, vh = np.fft.fft2(self.u), np.fft.fft2(self.v)
        damp = 1 / (1 + self.nu * self.K2 * dt)          # viscosity, implicit (always stable)
        uh, vh = uh * damp, vh * damp
        div = self.KX * uh + self.KY * vh                # pressure: remove the gradient part
        uh -= self.KX * div / self.K2
        vh -= self.KY * div / self.K2
        self.u, self.v = np.real(np.fft.ifft2(uh)), np.real(np.fft.ifft2(vh))

    def vorticity(self):
        '''How fast the fluid spins at each point: dv/dx - du/dy.'''
        uh, vh = np.fft.fft2(self.u), np.fft.fft2(self.v)
        return np.real(np.fft.ifft2(1j * self.KX * vh - 1j * self.KY * uh))

    def step(self, dt, dyes=()):
        new_dyes = [self.advect(d, dt) for d in dyes]    # dye rides along, does nothing back
        self.u, self.v = self.advect(self.u, dt), self.advect(self.v, dt)
        self.diffuse_and_project(dt)
        return new_dyes
""")

md(r"""
### Kelvin-Helmholtz: two streams sliding past each other

Start with a band of fluid moving right and the rest moving left, plus a tiny wiggle. The boundary between them is unstable: the wiggle grows and rolls up into vortices. It's the same instability behind the curls in some clouds and on Jupiter's bands.

Two things get plotted. **Dye** is a passive color that shows where the fluid goes. **Vorticity** $\omega = \partial v/\partial x - \partial u/\partial y$ is how fast the fluid spins (red counterclockwise, blue clockwise). Vorticity will matter a lot in section 8.

This cell takes 30 to 60 seconds.
""")

code(r"""
t0 = time.time()
kh = Fluid2D(256, 256, nu=1e-4)
d = 1 / 60                                                   # shear layer thickness
kh.u = np.where(kh.y < 0.5, np.tanh((kh.y - 0.25) / d), np.tanh((0.75 - kh.y) / d))
kh.v = 0.05 * np.sin(2 * np.pi * kh.x)                       # the tiny wiggle
kh.diffuse_and_project(0.0)
dye = ((kh.y > 0.25) & (kh.y < 0.75)).astype(float)

dt = 0.5 * kh.dx
dye_frames, vort_frames, enstrophy, times = [], [], [], []
for k in range(int(1.6 / dt)):
    (dye,) = kh.step(dt, [dye])
    dye = np.clip(dye, 0, 1)                                 # cubic interpolation can overshoot
    w = kh.vorticity()
    enstrophy.append(0.5 * np.mean(w**2))
    times.append((k + 1) * dt)
    if k % 10 == 0:
        dye_frames.append(dye.copy())
        vort_frames.append(w)
print(f"{len(times)} steps in {time.time() - t0:.0f} s")
gif(dye_frames, cmap="magma", fps=15, scale=1)
""")

code(r"""
vmax = np.abs(vort_frames[0]).max() * 0.6
gif(vort_frames, cmap="RdBu_r", vmin=-vmax, vmax=vmax, fps=15, scale=1)
""")

md(r"""
Every term is visible. Advection rolls the dye into spirals. Viscosity (plus the numerical kind) blurs the finest layers. Pressure is invisible but busy: without the projection step the fluid would bunch up instead of swirling.
""")

# ---------------------------------------------------------------- 6 Reynolds
md(r"""
## 6. The Reynolds number, seen directly

Put a cylinder in a steady stream. With a syrupy fluid (low $Re$), the flow wraps around it and closes up behind it. With a thin fluid (high $Re$), the wake can't stay attached and vortices peel off one side and then the other: a **von Kármán vortex street**. You can see these behind islands in satellite photos of clouds.

How the solid and the stream are faked:

- Inside the cylinder, velocity is forced to zero every step.
- A strip at the left and right edges (a "sponge") resets the flow to a uniform stream, so the wake doesn't wrap around the periodic box into the front.
- Both masks have soft edges. Hard edges cause ringing in the FFT steps.

Each run takes 30 to 60 seconds.
""")

code(r"""
def cylinder_run(nu, t_end=5.0, frame_every=12):
    f = Fluid2D(256, 128, lx=2.0, nu=nu)
    D = 0.1                                                     # cylinder diameter
    r = np.hypot(f.x - 0.45, f.y - 0.5)
    solid = 0.5 * (1 - np.tanh((r - D / 2) / (1.5 * f.dx)))     # 1 inside, 0 outside, soft edge
    sponge = 0.5 * (1 + np.tanh((f.x - 1.85) / 0.03)) + 0.5 * (1 - np.tanh((f.x - 0.12) / 0.03))
    sponge = np.clip(sponge, 0, 1)
    f.u[:] = 1.0
    f.v = 0.1 * np.exp(-((f.x - 0.6) ** 2 + (f.y - 0.53) ** 2) / 0.003)   # nudge to break symmetry
    dye = np.zeros_like(f.u)
    stripes = (np.abs(f.x - 0.3) < 0.01) & (np.abs(f.y - 0.5) < 0.2) & (np.floor(f.y * 40) % 2 == 0)
    dt = 0.5 * f.dx
    frames = []
    for k in range(int(t_end / dt)):
        dye[stripes] = 1.0                                      # keep injecting dye streaks
        (dye,) = f.step(dt, [dye])
        dye = np.clip(dye, 0, 1) * (1 - sponge * (f.x > 1))     # dye leaves at the outflow
        f.u = f.u * (1 - solid) * (1 - sponge) + sponge         # solid: u = 0; sponge: u = 1
        f.v = f.v * (1 - solid) * (1 - sponge)
        f.diffuse_and_project(0.0)
        if k % frame_every == 0:
            frames.append(dye.copy())
    return f, frames, D


t0 = time.time()
runs = {}
for nu in [1e-2, 5e-4]:
    runs[nu] = cylinder_run(nu)
print(f"done in {time.time() - t0:.0f} s")

fig, ax = plt.subplots(2, 1, figsize=(11, 8))
for a, nu in zip(ax, runs):
    f, frames, D = runs[nu]
    a.imshow(f.vorticity(), extent=[0, 2, 0, 1], cmap="RdBu_r", vmin=-40, vmax=40)
    a.set_title(f"nu = {nu:g},  Re = U D / nu = {1.0 * D / nu:.0f}")
plt.suptitle("vorticity behind a cylinder: steady wake vs vortex street")
plt.tight_layout()
plt.show()
""")

code(r"""
gif(runs[5e-4][1], cmap="magma", fps=20, scale=2)
""")

md(r"""
A caveat on the numbers. The semi-Lagrangian step adds its own numerical viscosity, roughly $U\,\Delta x$ times a small constant, so the true Reynolds number of the high-$Re$ run is lower than the label. Real vortex shedding starts around $Re \approx 47$. The pictures are right in kind, not to the decimal.
""")

# ---------------------------------------------------------------- 7 graphics
md(r"""
## 7. How computer graphics does it

The smoke in a game, the water in a Pixar film, and the ink in a fluid toy app are almost all Navier-Stokes. Graphics cares less about the third decimal and more about two things: it must never explode, and it must run at 60 frames per second.

The breakthrough was [Jos Stam's "Stable Fluids" (SIGGRAPH 1999)](https://dl.acm.org/doi/10.1145/311535.311548). Its main idea is the semi-Lagrangian step used above. Because the new value is always an interpolation of old values, it can never be bigger than the largest old value. So no time step is too large. Compare that with the explicit diffusion in section 2, which blew up at 1.05 times its limit.

Here's the solver from section 5 with a time step 20 times larger than before. It loses detail, but it doesn't explode:
""")

code(r"""
fast = Fluid2D(128, 128, nu=1e-4)
d = 1 / 30
fast.u = np.where(fast.y < 0.5, np.tanh((fast.y - 0.25) / d), np.tanh((0.75 - fast.y) / d))
fast.v = 0.05 * np.sin(2 * np.pi * fast.x)
fast.diffuse_and_project(0.0)
dye_fast = ((fast.y > 0.25) & (fast.y < 0.75)).astype(float)
big_dt = 10 * fast.dx                    # fluid moves 10 cells per step (a CFL number of 10)
for _ in range(int(1.6 / big_dt)):
    (dye_fast,) = fast.step(big_dt, [dye_fast])
print("largest speed after the run:", round(float(np.hypot(fast.u, fast.v).max()), 3), "(started at 1)")
plt.imshow(np.clip(dye_fast, 0, 1), cmap="magma", extent=[0, 1, 0, 1])
plt.title(f"{int(1.6 / big_dt)} giant steps: blurry, but stable")
plt.show()
""")

md(r"""
What production tools add on top:

- **Vorticity confinement** adds back the small swirls that numerical diffusion erases ([Fedkiw, Stam and Jensen, 2001](https://dl.acm.org/doi/10.1145/383259.383260)).
- **Staggered (MAC) grids** store velocity on cell faces, which handles walls and pressure better than the simple grid here.
- **Particles plus grids** (PIC, FLIP, and the newer APIC) for splashing water with a sharp surface.
- **GPUs.** Every grid cell updates independently, which is exactly what GPUs are built for. [GPU Gems, chapter 38](https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-38-fast-fluid-dynamics-simulation-gpu) walks through Stam's method on a GPU.

To see where this ends up, try [Pavel Dobryakov's WebGL fluid simulation](https://paveldogreat.github.io/WebGL-Fluid-Simulation/) in your browser. It's the same advect, diffuse, project loop with vorticity confinement and bloom. The standard textbook is Robert Bridson's *Fluid Simulation for Computer Graphics*, and Stam's short paper ["Real-Time Fluid Dynamics for Games" (2003)](https://www.josstam.com/publications) has the whole method in about a page of C.
""")

md(r"""
### Bigger and faster with Taichi (optional)

[Taichi](https://www.taichi-lang.org/) compiles Python-looking loops into fast parallel code for your CPU or GPU. Below is the same idea (advect, apply force, pressure) on a 384 × 384 grid with walls instead of a periodic box. Pressure is found with Jacobi iteration (average your neighbors, repeat), the simple solver most GPU fluid demos use.

Taichi needs Python 3.9 to 3.13. On Binder it runs on the CPU, which is fine for this size. If it isn't installed, this section skips itself.
""")

code(r"""
try:
    import taichi as ti
    ti.init(arch=ti.cpu)          # change to ti.gpu if you have a GPU
    HAVE_TAICHI = True
except Exception as err:          # ImportError, or no wheel for this Python version
    HAVE_TAICHI = False
    print("Taichi not available, skipping this section:", err)
""")

code(r"""
if HAVE_TAICHI:
    N = 384
    vel = ti.Vector.field(2, float, (N, N))
    vel_new = ti.Vector.field(2, float, (N, N))
    dye_t = ti.Vector.field(3, float, (N, N))
    dye_new = ti.Vector.field(3, float, (N, N))
    pres = ti.field(float, (N, N))
    pres_new = ti.field(float, (N, N))
    div_t = ti.field(float, (N, N))

    # three jets: (x, y, base angle, color). Angles sway over time.
    JETS = [(0.15, 0.15, 0.25 * np.pi, (1.0, 0.35, 0.1)),
            (0.85, 0.15, 0.75 * np.pi, (0.1, 0.5, 1.0)),
            (0.50, 0.90, 1.50 * np.pi, (0.3, 1.0, 0.4))]

    @ti.func
    def clamp_sample(f: ti.template(), i, j):
        return f[ti.max(0, ti.min(N - 1, i)), ti.max(0, ti.min(N - 1, j))]

    @ti.func
    def bilerp(f: ti.template(), p):
        s, t = p[0] - 0.5, p[1] - 0.5
        i, j = int(ti.floor(s)), int(ti.floor(t))
        fs, ft = s - i, t - j
        a = clamp_sample(f, i, j)
        b = clamp_sample(f, i + 1, j)
        c = clamp_sample(f, i, j + 1)
        d = clamp_sample(f, i + 1, j + 1)
        return (a * (1 - fs) + b * fs) * (1 - ft) + (c * (1 - fs) + d * fs) * ft

    @ti.kernel
    def advect_t(q: ti.template(), q_new: ti.template(), dt: float, fade: float):
        for i, j in q:
            p = ti.Vector([i + 0.5, j + 0.5]) - dt * vel[i, j]     # trace back (grid units)
            q_new[i, j] = bilerp(q, p) * fade

    @ti.kernel
    def add_jets(t: float, dt: float):
        for i, j in vel:
            for k in ti.static(range(len(JETS))):
                cx, cy, ang0, col = JETS[k]
                ang = ang0 + 0.5 * ti.sin(0.7 * t + 2.0 * k)
                dxp, dyp = i - cx * N, j - cy * N
                w = ti.exp(-(dxp * dxp + dyp * dyp) / (0.0004 * N * N))
                vel[i, j] += dt * w * 1200.0 * ti.Vector([ti.cos(ang), ti.sin(ang)])
                dye_t[i, j] += dt * w * 6.0 * ti.Vector(col)

    @ti.kernel
    def compute_divergence():
        for i, j in vel:
            l = vel[i - 1, j][0] if i > 0 else -vel[i, j][0]       # walls: no flow through
            r = vel[i + 1, j][0] if i < N - 1 else -vel[i, j][0]
            b = vel[i, j - 1][1] if j > 0 else -vel[i, j][1]
            tp = vel[i, j + 1][1] if j < N - 1 else -vel[i, j][1]
            div_t[i, j] = 0.5 * (r - l + tp - b)

    @ti.kernel
    def jacobi():
        for i, j in pres:
            s = (clamp_sample(pres, i - 1, j) + clamp_sample(pres, i + 1, j)
                 + clamp_sample(pres, i, j - 1) + clamp_sample(pres, i, j + 1))
            pres_new[i, j] = 0.25 * (s - div_t[i, j])

    @ti.kernel
    def subtract_gradient():
        for i, j in vel:
            gx = clamp_sample(pres, i + 1, j) - clamp_sample(pres, i - 1, j)
            gy = clamp_sample(pres, i, j + 1) - clamp_sample(pres, i, j - 1)
            vel[i, j] -= 0.5 * ti.Vector([gx, gy])

    def taichi_step(t, dt):
        advect_t(vel, vel_new, dt, 0.999)
        vel.copy_from(vel_new)
        advect_t(dye_t, dye_new, dt, 0.995)
        dye_t.copy_from(dye_new)
        add_jets(t, dt)
        compute_divergence()
        for _ in range(40):
            jacobi()
            pres.copy_from(pres_new)
        subtract_gradient()

    t0 = time.time()
    frames, dt_t = [], 0.03
    for k in range(600):
        taichi_step(k * dt_t, dt_t)
        if k % 10 == 0:
            img = dye_t.to_numpy().transpose(1, 0, 2)     # Taichi indexes [x, y]
            frames.append(1 - np.exp(-1.5 * img))         # soft tone map so colors don't clip
    print(f"600 steps on a {N}x{N} grid in {time.time() - t0:.0f} s")
    display(gif(frames, fps=12, scale=1))
""")

# ---------------------------------------------------------------- 8 blowup
md(r"""
## 8. Why 3D is harder, and what "blow-up" means

Everything so far was 2D. Real fluids are 3D, and that changes one thing that matters enormously.

### Vorticity, and the term 2D doesn't have

Take the curl of Navier-Stokes and the pressure term drops out. What's left is an equation for vorticity $\boldsymbol{\omega} = \nabla \times \mathbf{u}$:

$$\frac{D\boldsymbol{\omega}}{Dt} = \underbrace{(\boldsymbol{\omega}\cdot\nabla)\,\mathbf{u}}_{\text{vortex stretching}} + \nu\,\nabla^2\boldsymbol{\omega}$$

($D/Dt$ means "following a blob of fluid".) In 2D, vorticity always points straight out of the screen while the flow stays in the screen, so the stretching term is exactly zero. Each blob's spin just rides along and gets blurred by viscosity. Spin can never build up.

You can check that with the Kelvin-Helmholtz run. Its **enstrophy** (half the average of $\omega^2$, a measure of total spin) only goes down:
""")

code(r"""
plt.figure(figsize=(8, 3.5))
plt.plot(times, enstrophy)
plt.xlabel("time")
plt.ylabel("enstrophy")
plt.title("2D Kelvin-Helmholtz run: total spin can only decay")
plt.show()
""")

md(r"""
In 3D, a vortex tube can be stretched along its length. Like a figure skater pulling in their arms, a thinner tube spins faster. Faster spin stretches the surrounding fluid more, which thins the tube more. That's a feedback loop, and viscosity is the only brake.

### A cartoon of the race

Here's a toy model, not the real equations. If spin $\Omega$ feeds itself roughly like $\Omega^2$ and viscosity drains it like $\nu\Omega$:

$$\frac{d\Omega}{dt} = \Omega^2 - \nu\,\Omega$$

This has an exact solution. If $\Omega$ starts below $\nu$, viscosity wins and it decays. If it starts above $\nu$, it reaches infinity at a finite time $t^* = \frac{1}{\nu}\ln\frac{\Omega_0}{\Omega_0 - \nu}$. That's **finite-time blow-up**: not "gets very large," but infinite at a definite moment, after which the equation stops meaning anything. Burgers' shock in section 3 was the same idea for a slope in 1D.
""")

code(r"""
nu_toy = 1.0
t = np.linspace(0, 3, 2000)
plt.figure(figsize=(8, 4.5))
for om0 in [0.6, 0.9, 1.2, 1.6, 2.5]:
    denom = om0 - (om0 - nu_toy) * np.exp(nu_toy * t)
    om = nu_toy * om0 / denom
    om[denom <= 0] = np.nan                       # past the blow-up time
    label = f"start {om0}" + ("  (blows up)" if om0 > nu_toy else "  (decays)")
    plt.plot(t, om, label=label)
plt.ylim(0, 12)
plt.xlabel("time")
plt.ylabel("spin")
plt.title("toy model: dW/dt = W^2 - nu W, with nu = 1")
plt.legend()
plt.show()
""")

md(r"""
For real 3D Navier-Stokes, the known estimates leave exactly this race undecided. Energy is always under control, but the estimates allow spin in a tiny region to outrun viscosity. Nobody could prove it never happens, and nobody could build an example where it does.

You can't see a real blow-up in a simulation like ours. The region that blows up shrinks toward a point, so any fixed grid runs out of resolution first, and numerical diffusion quietly caps the spin. People who hunt for singularities numerically use grids that zoom in on themselves and rescaled "self-similar" coordinates. Good pictures from that work:

- [Luo and Hou (PNAS 2014)](https://www.pnas.org/doi/10.1073/pnas.1405238111): the simulation of a swirling flow in a cylinder that convinced many people 3D Euler (Navier-Stokes without viscosity) can blow up. The figures show vorticity piling up at the wall.
- [Google DeepMind: "Discovering new solutions to century-old problems in fluid dynamics"](https://deepmind.google/blog/discovering-new-solutions-to-century-old-problems-in-fluid-dynamics/): neural networks finding *unstable* singularities, ones that only form from exactly the right starting conditions. The post has animations.
- [Quanta Magazine: "The Navier-Stokes Equations, Explained" (video)](https://www.quantamagazine.org/videos/167243/): why the equations are hard and what the 2026 AI-assisted proofs did.
- [Terence Tao's blog posts tagged Navier-Stokes](https://terrytao.wordpress.com/tag/navier-stokes-equations/): written for mathematicians, but the introductions are readable, and they track the 2026 results as they came out.

### The million-dollar question

The [Clay Mathematics Institute's problem](https://www.claymath.org/millennium/navier-stokes-equation), stated by [Charles Fefferman](https://www.claymath.org/wp-content/uploads/2022/06/navierstokes.pdf), asks for any one of four results about 3D incompressible Navier-Stokes with smooth starting flow and positive viscosity:

| | No outside force | Smooth outside force allowed |
|---|---|---|
| **Smooth forever (prove it)** | (A) in all of space, (B) in a periodic box | |
| **Blow-up (build an example)** | | (C) in all of space, (D) in a periodic box |

So there are two ways to win. Prove the flow always stays smooth, or build one example that blows up.
""")

# ---------------------------------------------------------------- 9 2026
md(r"""
## 9. The 2026 AI claims

The blow-up side won, or appears to have. A short timeline, then what it means:

| When | Who | What |
|---|---|---|
| 2014 | Guo Luo, Thomas Hou | Numerical evidence that 3D Euler (no viscosity) can blow up at a wall |
| 2023 to 2025 | Diego Córdoba, Luis Martínez-Zoroa (and Fan Zheng) | Rigorous blow-up constructions for Euler and for a weakened Navier-Stokes. The method most later work builds on |
| Sept 2025 | Google DeepMind and collaborators | Neural networks find unstable singularities in simpler fluid models |
| 7 Sept 2026 | Tristan Buckmaster (NYU), Levent Alpöge (Anthropic) | Blow-up with a smooth force for Euler and two related equations, checked in the Lean proof assistant, with help from AI models |
| 8 Sept 2026 | OpenAI | Claims (C) and (D): Navier-Stokes blow-up with a smooth force. A 166-page proof plus a Lean formalization from an internal system running about 10,000 agents for 88 hours |
| 11 Sept 2026 | Clay Institute | Says the problem "has apparently been settled," lists it as "active," awards nothing yet |
| 6 Oct 2026 | Bastounis, Circelli, Hansen | Paper showing OpenAI's Lean code doesn't faithfully match its written proof |
| 20 Nov 2026 | Alpöge, Buckmaster | Claims blow-up with **no** force at all, a 79-page paper plus Lean, written heavily with Claude and Codex |

**Forced vs unforced.** Clay allows a smooth force in the blow-up version, so OpenAI's claim targets the prize as written. But a force means you're stirring the fluid with a spoon chosen specifically to make it blow up. Many mathematicians saw the unforced case as the real question: can water left completely alone develop a singularity? The November paper claims yes.

**How these proofs work, roughly.** In [Tao's summary](https://terrytao.wordpress.com/tag/navier-stokes-equations/) of the November paper: compute an approximate blow-up solution numerically, then use rigorous math to show a true solution exists close to it. That's the same "find it with a computer, then prove it" approach as the DeepMind work.

**What's still open (as of late November 2026):**

- Neither result is peer reviewed. Clay requires publication and then time before any prize.
- The November paper's repository says a numerical certificate the proof depends on isn't released yet.
- A Lean check only proves what was actually typed into Lean. The October paper is a good example of why that's not automatically the same as the written proof.
- There's a public fight over credit between OpenAI and Buckmaster and Alpöge, covered on [Wikipedia's page on the priority controversy](https://en.wikipedia.org/wiki/Navier%E2%80%93Stokes_priority_controversy). The physics doesn't depend on who wins it.

**Does it change anything practical?** Not directly. Blow-up says the idealized equations can break down at a point. It doesn't say your weather forecast or this notebook is wrong. Real water is made of molecules, and long before velocity goes infinite the continuum model stops applying anyway. What it changes is what we know is true about the equations themselves, which is the kind of thing people spent most of a century trying to find out.

### Sources and further reading

- OpenAI: [On the Navier-Stokes Millennium Prize Problem](https://openai.com/index/navier-stokes-solution/) (8 Sept 2026)
- Buckmaster and Alpöge: [paper and Lean code on GitHub](https://github.com/tristanbuckmaster/navier-stokes) (20 Nov 2026)
- Scientific American: [AI just solved the "real" Navier-Stokes problem](https://www.scientificamerican.com/article/ai-just-solved-the-real-navier-stokes-problem/)
- The Next Web: [Navier-Stokes can blow up with no outside force, Buckmaster and Alpöge say](https://thenextweb.com/news/navier-stokes-blow-up-without-force-buckmaster-alpoge)
- NPR: [Mathematicians learn little from AI completing unsolved problem](https://www.npr.org/2026/09/22/nx-s1-5968588/openai-navier-stokes-problem-mathematicians-learn-little)
- Bastounis, Circelli, Hansen: [Navier-Stokes lost in translation](https://arxiv.org/abs/2610.08144) (arXiv, Oct 2026)
- Plus Magazine: [A millennium problem solved by AI?](https://plus.maths.org/navier-stokes-millennium-problem-solved-ai)
- Wikipedia: [Navier-Stokes existence and smoothness](https://en.wikipedia.org/wiki/Navier%E2%80%93Stokes_existence_and_smoothness)
""")

md(r"""
## Things to try

1. **Section 2:** halve `dx` and find the new time step limit. It drops by 4. That's why explicit diffusion gets expensive fast on fine grids.
2. **Section 3:** replace upwind with a centered difference `(q[i+1] - q[i-1]) / (2 dx)` and watch what happens.
3. **Section 5:** set `nu = 0` and run longer. What sets the smallest features now?
4. **Section 5:** delete the projection step (keep the diffusion) and see what the "fluid" does without pressure.
5. **Section 6:** find the viscosity where shedding starts. Compare it with $Re \approx 47$ and think about numerical diffusion.
6. **Section 7:** add vorticity confinement to `Fluid2D`: compute $\omega$, push fluid along $\mathbf{N}\times\omega$ where $\mathbf{N}$ is the unit vector pointing toward higher $|\omega|$.
7. **Section 8:** add $\Omega^2$-type growth to the toy model in steps instead of solving it exactly, and see what forward Euler does near the blow-up time.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
import pathlib
out = pathlib.Path(__file__).with_name("navier_stokes.ipynb")
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
