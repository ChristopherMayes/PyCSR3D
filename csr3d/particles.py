"""
Forces and fields of a bunch as a direct sum over its particles.

Every particle is on its own helix in a uniform vertical magnetic field. This is the steady state, as for the Green
functions of csr3d.wake, but there is no mesh, and the particles can have different directions and energies.

The sum runs on a GPU through MLX (Apple Metal or NVIDIA CUDA), or on the CPU through Numba. GPUs are slow in double
precision, or do not have it, so the equations are written such that nearly equal terms are not subtracted.
In particular 1 - n.beta is never computed in this form.

The equations are in both sum_particles and gpu_source, and must be changed in both. The tests compare the two.

Notation, for each particle at the current time:

    u, n, y     axes along the motion in the bend plane, outward from the center of the helix, and vertical
    a, b, y     the observation point relative to the particle along these axes
    s           distance that the light has traveled since the retarded time
    th = K*s    angle that the particle has turned through since then
    ux, uy, us  momentum divided by m*c
    ig2         1/gamma^2
    bp, by      velocity in the bend plane, and vertical velocity, in units of c
    D           s*(1 - n.beta)

All fields are without the factor e/(4 pi epsilon_0), and are in 1/m^2. B is multiplied by c.
"""

import importlib.util
import math
import os

import numpy as np
from numba import njit, prange

from .csr1d import mec2

CHUNK = 2048  # particles per GPU thread
PAIRS = 1_000_000_000  # per GPU call. An operating system can stop a call that takes several seconds.


def particle_wake(particles, points, gamma, rho, weights=None, mc2=mec2, backend=None):
    """
    Longitudinal field and transverse forces of a bunch, as a direct sum over its particles.

    The force is that on a particle that moves along the bend with the design energy. It includes radiation and space
    charge, and is in the steady state.

    Parameters
    ----------
    particles : sequence of arrays
        (x, y, z), or (x, y, z, px, py, pz) for particles with different directions and energies.
        Positions are in m, with z positive toward the head of the bunch. Momenta are in eV/c, along the
        x, y and s axes at the position of the particle, and can have any direction. Each can also be one number
        for all particles. Without momenta, all particles move along the bend with the design energy.

    points : sequence of arrays
        (x, y, z) of the points to calculate the forces at, in m. They are broadcast together.

    gamma : float
        relativistic gamma of the design energy, which is that of a particle on the bending radius rho

    rho : float
        bending radius in m. Negative for a bend in the opposite direction.

    weights : array
        Relative charge of each particle. Default: all equal

    mc2 : float
        Rest energy of the particles in eV. Default: electrons. This is used only for the momenta.

    backend : str
        'gpu' : single precision, on an Apple or NVIDIA GPU. Requires MLX.
        'cpu' : double precision, on all cores
        Default: the GPU if there is one, otherwise the CPU

    Returns
    -------
    Ws, Wx, Wy : arrays in the shape of the points
        Es, Ex - beta*c*By and Ey + beta*c*Bx in 1/m^2, for a bunch of unit charge.
        Multiply by Q/(4 pi epsilon_0) for V/m. These are the forces themselves. Those of green_mesh include
        the curvature factor 1 + x/rho, which is very close to 1.
    """
    Wx, Wy, Ws = _sum(
        particles, points, gamma, rho, weights, mc2, backend, fields=False
    )
    return Ws, np.sign(rho) * Wx, Wy


def particle_fields(
    particles, points, gamma, rho, weights=None, mc2=mec2, backend=None
):
    """
    Electric and magnetic field of a bunch, as a direct sum over its particles.

    The arguments are those of particle_wake.

    To get a force use particle_wake, and not these fields. The electric and the magnetic force nearly cancel, so
    their sum is not accurate in single precision.

    Returns
    -------
    E, cB : arrays of shape (3, ...)
        The x, y and s components at each point in 1/m^2, for a bunch of unit charge.
        Multiply by Q/(4 pi epsilon_0) for V/m.
    """
    out = _sum(particles, points, gamma, rho, weights, mc2, backend, fields=True)
    if (
        rho < 0
    ):  # E is a vector and B is a pseudovector, so they are mirrored differently
        out[[0, 4, 5]] *= -1
    return out[:3], out[3:]


def gpu_name():
    """'metal' or 'cuda' for the GPU that MLX can use, otherwise None."""
    try:
        import mlx.core as mx
    except ImportError:
        return None
    if mx.metal.is_available():
        return "metal"
    if hasattr(mx, "cuda") and mx.cuda.is_available():
        return "cuda"
    return None


def _sum(particles, points, gamma, rho, weights, mc2, backend, fields):
    if len(particles) not in (3, 6):
        raise ValueError("particles must be (x, y, z) or (x, y, z, px, py, pz)")
    if backend not in (None, "cpu", "gpu"):
        raise ValueError(f"Unknown backend: {backend}")
    if backend is None:
        backend = "gpu" if gpu_name() else "cpu"
    elif backend == "gpu" and not gpu_name():
        raise RuntimeError("No GPU found. This needs MLX: pip install PyCSR3D[gpu]")

    points = np.broadcast_arrays(*[np.asarray(p, dtype=float) for p in points])
    shape = points[0].shape
    points = np.array([p.ravel() for p in points])

    n = np.size(particles[0])
    if n == 0:
        raise ValueError("There are no particles")
    # Positions, relative to the center of the bunch because of the single precision
    centers = [float(np.mean(p, dtype=float)) for p in particles[:3]]
    positions = [np.asarray(p).ravel() for p in particles[:3]]
    # The others can be one number for all particles. Momenta are divided by m*c.
    others = [np.asarray(p) / mc2 for p in particles[3:]]
    others = others or [0.0, 0.0, math.sqrt(gamma**2 - 1)]
    others.append(1.0 if weights is None else weights)
    others = [np.atleast_1d(o).ravel() for o in others]
    if any(p.size != n for p in positions) or any(o.size not in (1, n) for o in others):
        raise ValueError("The particle arrays have different lengths")
    total = others[3].sum(dtype=float) * (n if others[3].size == 1 else 1)

    # A bend in the opposite direction is the mirror image in x. The caller mirrors the result.
    flip = -1.0 if rho < 0 else 1.0
    points[0] *= flip

    dtype = np.float32 if backend == "gpu" else np.float64
    centers[0] *= flip
    signs = (flip, 1.0, 1.0)
    source = [
        np.asarray(sign * p - c, dtype=dtype)
        for p, c, sign in zip(positions, centers, signs)
    ]
    others[0] = flip * others[0]
    source += [np.asarray(o, dtype=dtype) for o in others]
    points = np.asarray(points - np.array(centers)[:, None], dtype=dtype)

    parameters = (1 / abs(rho), abs(rho) + centers[0], 1 / gamma**2)
    function = _sum_gpu if backend == "gpu" else sum_particles
    out = function(*source, points, *parameters, fields)
    return out.reshape((len(out),) + shape) / total


# ----------------------------------------------
# CPU


@njit(error_model="numpy", inline="always")
def _trig(th):
    """1 - sin(th)/th, 1 - (sin(th/2)/(th/2))^2, (1 - cos(th))/th, sin(th), 1 - cos(th)"""
    t = th * th
    if t < 0.25:  # nearly always. The series are faster than sin and cos.
        g1 = 1 - t * (1 / 42) * (1 - t * (1 / 72) * (1 - t * (1 / 110)))
        g1 = t * (1 / 6) * (1 - t * (1 / 20) * g1)
        g2 = 1 - t * (1 / 56) * (1 - t * (1 / 90) * (1 - t * (1 / 132)))
        g2 = t * (1 / 12) * (1 - t * (1 / 30) * g2)
        return g1, g2, th / 2 * (1 - g2), th * (1 - g1), t / 2 * (1 - g2)
    sh, ch = math.sin(th / 2), math.cos(th / 2)
    sn, vc = 2 * sh * ch, 2 * sh * sh
    return 1 - sn / th, 1 - (2 * sh / th) ** 2, vc / th, sn, vc


@njit(error_model="numpy", inline="always")
def _light_cone(s, a, b, y, K, ig2, bp, by, d2):
    """f = s^2 - R(s)^2, and half of its derivative, which is D"""
    g1, g2, g3, sn, vc = _trig(K * s)
    f = (
        s * s * (ig2 + bp * bp * g2)
        - d2
        - 2 * s * (bp * (a * (1 - g1) + b * g3) + by * y)
    )
    D = s * (ig2 + bp * bp * g1) - bp * (a * (1 - vc) + b * sn) - by * y
    return f, D


@njit(error_model="numpy", inline="always")
def _retarded(a, b, y, K, ig2, bp, by):
    """
    Solve s = |R(s)| for the retarded distance s, by Newton's method.

    There is exactly one solution, because the particle is slower than light. The starting point is from the first
    terms of the series in K*s. If this does not converge, which is rare and only for particles at a large angle to
    the bend or with a low energy, the solution is found by bisection.
    """
    d2 = a * a + b * b + y * y
    c4 = bp * bp * K * K / 12
    c2 = ig2 - bp * K * b
    c1 = bp * a + by * y
    s = math.sqrt(math.sqrt(3 * d2 / c4))
    if c1 > 0:
        s = max(s, (6 * c1 / c4) ** (1 / 3))
    if c2 < 0:
        s = max(s, math.sqrt(-3 * c2 / c4))
    elif c2 > 0:
        root = math.sqrt(c1 * c1 + c2 * d2)
        s = min(s, (c1 + root) / c2 if c1 > 0 else d2 / (root - c1))

    for _ in range(16):
        f, D = _light_cone(s, a, b, y, K, ig2, bp, by, d2)
        step = f / (2 * D)
        if not step < 0.75 * s:  # also if D = 0
            step = 0.75 * s
        s -= step
        if abs(step) < 1e-8 * s:  # the error is far smaller than the last step
            return s

    # The distance to the particle changes by less than beta*s
    beta = math.sqrt(bp * bp + by * by)
    low, high = math.sqrt(d2) / (1 + beta), math.sqrt(d2) * (1 + beta) / ig2
    for _ in range(60):
        s = math.sqrt(low) * math.sqrt(high)
        if _light_cone(s, a, b, y, K, ig2, bp, by, d2)[0] < 0:
            low = s
        else:
            high = s
    return s


@njit(parallel=True, error_model="numpy")
def sum_particles(sx, sy, sz, sux, suy, sus, weight, points, irho, radius, ig0, fields):
    """
    Double precision sum. Returns x, y, s components of the force, or of E and then cB, for each point.

    irho is the curvature of the orbit, radius is the radius of the center of the bunch, and ig0 is 1/gamma^2 of the
    design energy. The arrays from sux to weight can have a single element.
    """
    n = sx.size
    iux, iuy, ius, iw = [int(v.size > 1) for v in (sux, suy, sus, weight)]
    beta0 = math.sqrt(1 - ig0)
    out = np.zeros((6 if fields else 3, points.shape[1]))
    nblock = 256
    size = -(-n // nblock)

    for i in range(points.shape[1]):
        ox, oy, oz = points[0, i], points[1, i], points[2, i]
        partial = np.zeros((nblock, 6))
        for block in prange(nblock):
            t0 = t1 = t2 = t3 = t4 = t5 = 0.0
            for k in range(block * size, min(n, (block + 1) * size)):
                x, y, z = ox - sx[k], oy - sy[k], oz - sz[k]
                if x == 0 and y == 0 and z == 0:
                    continue  # no force of a particle on itself
                ux, uy, us = sux[k * iux], suy[k * iuy], sus[k * ius]

                # Velocity of the particle, and its direction in the bend plane
                up = math.sqrt(ux * ux + us * us)
                ig2 = 1 / (1 + up * up + uy * uy)
                ig = math.sqrt(ig2)
                bp, by = up * ig, uy * ig
                K = beta0 * irho * ig / math.sqrt(ig0)
                c, q = (us / up, ux / up) if up > 0 else (1.0, 0.0)

                # Observation point, from the axes of the bend at the particle to those along its velocity
                _, _, _, sn, vc = _trig(z * irho)
                cs = 1 - vc
                as_, bs = (radius + ox) * sn, x - (radius + ox) * vc
                a, b = as_ * c + bs * q, bs * c - as_ * q
                # The same for the direction of the bend at the observation point
                dc, dq = cs * c - sn * q, -(sn * c + cs * q)

                # Lienard-Wiechert field
                s = _retarded(a, b, y, K, ig2, bp, by)
                g1, g2, g3, sth, vth = _trig(K * s)
                cth = 1 - vth
                D = s * (ig2 + bp * bp * g1) - bp * (a * cth + b * sth) - by * y
                A = ig2 + bp * K * (a * sth - b * cth) + bp * bp * vth
                iD, is_ = 1 / D, 1 / s
                w = weight[k * iw] * iD * iD * iD
                acc = s * D * bp * K
                Eu = w * ((a + bp * s * (vth - g1)) * A - acc * sth)
                En = w * ((b + bp * s * (g3 - sth)) * A + acc * cth)
                Ey = w * y * A
                nu, nn, ny = a * is_ + bp * (1 - g1), b * is_ + bp * g3, y * is_ + by

                if fields:
                    Es, Ex = Eu * dc + En * dq, En * dc - Eu * dq
                    ns, nx = nu * dc + nn * dq, nn * dc - nu * dq
                    t0 += Ex
                    t1 += Ey
                    t2 += Es
                    t3 += ny * Es - ns * Ey
                    t4 += ns * Ex - nx * Es
                    t5 += nx * Ey - ny * Ex
                else:
                    # E + beta x (n x E) = E (1 - n.beta) + n (E.beta), with beta of the observer
                    tu, tn = beta0 * dc, beta0 * dq
                    if tu > 0:
                        du = ((ig0 - ig2) + tn * tn - by * by) / (bp + tu)
                    else:
                        du = bp - tu
                    m = (ig2 + ig0 + du * du + tn * tn + by * by) / 2
                    m += tu * bp * g1 - tn * bp * g3 - (tu * a + tn * b) * is_
                    power = tu * Eu + tn * En
                    Fu, Fn = Eu * m + nu * power, En * m + nn * power
                    t0 += Fn * dc - Fu * dq
                    t1 += Ey * m + ny * power
                    t2 += Fu * dc + Fn * dq
            for j, t in enumerate((t0, t1, t2, t3, t4, t5)):
                partial[block, j] = t
        for j in range(out.shape[0]):
            out[j, i] = partial[:, j].sum()
    return out


# ----------------------------------------------
# GPU
#
# Memory is slow compared to arithmetic. Threads that run together must read the same or adjacent particles, which here
# are those with consecutive thread indices. Divisions, sin, cos and pow are also slow.
#
# The same C-like source is compiled for Metal and for CUDA. Metal has no double precision, so every constant must
# end in f. For the same reason each GPU thread returns its partial sum, and these are added in double precision.

GPU_HEADER = """
#ifdef __METAL_VERSION__
using namespace metal;
#define FUNCTION inline
#else
#define FUNCTION __device__ inline
#endif

struct Trig { float g1, g2, g3, sn, vc; };

FUNCTION Trig trig(float th) {
    Trig r;
    float t = th*th;
    if (t < 0.25f) {
        r.g1 = t*(1.0f/6.0f)*(1.0f - t*(1.0f/20.0f)*(1.0f - t*(1.0f/42.0f)*(1.0f - t*(1.0f/72.0f))));
        r.g2 = t*(1.0f/12.0f)*(1.0f - t*(1.0f/30.0f)*(1.0f - t*(1.0f/56.0f)*(1.0f - t*(1.0f/90.0f))));
        r.g3 = 0.5f*th*(1.0f - r.g2);
        r.sn = th*(1.0f - r.g1);
        r.vc = 0.5f*t*(1.0f - r.g2);
    } else {
        float sh = sin(0.5f*th), ch = cos(0.5f*th), h = 2.0f*sh/th;
        r.sn = 2.0f*sh*ch;
        r.vc = 2.0f*sh*sh;
        r.g1 = 1.0f - r.sn/th;
        r.g2 = 1.0f - h*h;
        r.g3 = r.vc/th;
    }
    return r;
}

struct Cone { float f, D; };

FUNCTION Cone light_cone(float s, float a, float b, float y, float K, float ig2, float bp, float by, float d2) {
    Cone c;
    Trig r = trig(K*s);
    c.f = s*s*(ig2 + bp*bp*r.g2) - d2 - 2.0f*s*(bp*(a*(1.0f - r.g1) + b*r.g3) + by*y);
    c.D = s*(ig2 + bp*bp*r.g1) - bp*(a*(1.0f - r.vc) + b*r.sn) - by*y;
    return c;
}

FUNCTION float retarded(float a, float b, float y, float K, float ig2, float bp, float by) {
    float d2 = a*a + b*b + y*y;
    float r4 = 12.0f*(1.0f/(bp*bp*K*K));
    float c2 = ig2 - bp*K*b;
    float c1 = bp*a + by*y;
    float s = sqrt(sqrt(3.0f*d2*r4));
    if (c1 > 0.0f) s = max(s, exp2(log2(6.0f*c1*r4)*(1.0f/3.0f)));
    if (c2 < 0.0f) {
        s = max(s, sqrt(-3.0f*c2*r4));
    } else if (c2 > 0.0f) {
        float root = sqrt(c1*c1 + c2*d2);
        s = min(s, c1 > 0.0f ? (c1 + root)*(1.0f/c2) : d2*(1.0f/(root - c1)));
    }
    for (int i = 0; i < 16; i++) {
        Cone c = light_cone(s, a, b, y, K, ig2, bp, by, d2);
        float ds = 0.5f*c.f*(1.0f/c.D);
        if (!(ds < 0.75f*s)) ds = 0.75f*s;
        s -= ds;
        if (fabs(ds) < 3e-6f*s) return s;
    }
    float beta = sqrt(bp*bp + by*by);
    float low = sqrt(d2)/(1.0f + beta), high = sqrt(d2)*(1.0f + beta)/ig2;
    for (int i = 0; i < 30; i++) {
        s = sqrt(low)*sqrt(high);
        if (light_cone(s, a, b, y, K, ig2, bp, by, d2).f < 0.0f) low = s;
        else high = s;
    }
    return s;
}
"""

GPU_SOURCE = """
    unsigned int start = sizes[0], stop = sizes[1], nthread = sizes[2], npoint = sizes[3];
    unsigned int chunk = sizes[4], stride = sizes[5];
    if (thread_index >= nthread*npoint) return;
    unsigned int i = thread_index%npoint, j = thread_index/npoint;
    unsigned int k = start + j/stride*chunk + j%stride;
    unsigned int end = min(stop, start + (j/stride + 1u)*chunk);

    float irho = parameters[0], radius = parameters[1], ig0 = parameters[2];
    float beta0 = sqrt(1.0f - ig0), K0 = beta0*irho/sqrt(ig0);
    float ox = points[3*i], oy = points[3*i + 1], oz = points[3*i + 2];

    float total[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    while (k < end) {
        // Short partial sums, to keep the rounding error small
        float t[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        unsigned int next = min(end, k + 64u*stride);
        for (; k < next; k += stride) {
            float x = ox - sx[k], y = oy - sy[k], z = oz - sz[k];
            if (x == 0.0f && y == 0.0f && z == 0.0f) continue;
            float ux = sux[k*sizes[6]], uy = suy[k*sizes[7]], us = sus[k*sizes[8]];

            float up2 = ux*ux + us*us, iup = rsqrt(up2), up = up2 > 0.0f ? up2*iup : 0.0f;
            float ig = rsqrt(1.0f + up2 + uy*uy), ig2 = ig*ig;
            float bp = up*ig, by = uy*ig, K = K0*ig;
            float c = up > 0.0f ? us*iup : 1.0f, q = up > 0.0f ? ux*iup : 0.0f;

            Trig v = trig(z*irho);
            float cs = 1.0f - v.vc;
            float as = (radius + ox)*v.sn, bs = x - (radius + ox)*v.vc;
            float a = as*c + bs*q, b = bs*c - as*q;
            float dc = cs*c - v.sn*q, dq = -(v.sn*c + cs*q);

            float s = retarded(a, b, y, K, ig2, bp, by);
            Trig r = trig(K*s);
            float cth = 1.0f - r.vc;
            float D = s*(ig2 + bp*bp*r.g1) - bp*(a*cth + b*r.sn) - by*y;
            float A = ig2 + bp*K*(a*r.sn - b*cth) + bp*bp*r.vc;
            float iD = 1.0f/D, is = 1.0f/s;
            float w = weight[k*sizes[9]]*iD*iD*iD;
            float acc = s*D*bp*K;
            float Eu = w*((a + bp*s*(r.vc - r.g1))*A - acc*r.sn);
            float En = w*((b + bp*s*(r.g3 - r.sn))*A + acc*cth);
            float Ey = w*y*A;
            float nu = a*is + bp*(1.0f - r.g1), nn = b*is + bp*r.g3, ny = y*is + by;

            if (FIELDS) {
                float Es = Eu*dc + En*dq, Ex = En*dc - Eu*dq;
                float ns = nu*dc + nn*dq, nx = nn*dc - nu*dq;
                t[0] += Ex;
                t[1] += Ey;
                t[2] += Es;
                t[3] += ny*Es - ns*Ey;
                t[4] += ns*Ex - nx*Es;
                t[5] += nx*Ey - ny*Ex;
            } else {
                float tu = beta0*dc, tn = beta0*dq;
                float du = tu > 0.0f ? ((ig0 - ig2) + tn*tn - by*by)*(1.0f/(bp + tu)) : bp - tu;
                float m = 0.5f*(ig2 + ig0 + du*du + tn*tn + by*by);
                m += tu*bp*r.g1 - tn*bp*r.g3 - (tu*a + tn*b)*is;
                float power = tu*Eu + tn*En;
                float Fu = Eu*m + nu*power, Fn = En*m + nn*power;
                t[0] += Fn*dc - Fu*dq;
                t[1] += Ey*m + ny*power;
                t[2] += Fu*dc + Fn*dq;
            }
        }
        for (int l = 0; l < NOUT; l++) total[l] += t[l];
    }
    for (int l = 0; l < NOUT; l++) out[NOUT*thread_index + l] = total[l];
"""

THREAD_INDEX = {
    "metal": "unsigned int thread_index = thread_position_in_grid.x;",
    "cuda": "unsigned int thread_index = blockIdx.x*blockDim.x + threadIdx.x;",
}


def _find_cuda_headers():
    """MLX compiles with the headers in CUDA_HOME. If this is not set, use those of nvidia-cuda-runtime from pip."""
    if "CUDA_HOME" in os.environ or "CUDA_PATH" in os.environ:
        return
    try:
        spec = importlib.util.find_spec("nvidia.cuda_runtime")
    except ImportError:
        return
    if spec and spec.submodule_search_locations:
        os.environ["CUDA_HOME"] = list(spec.submodule_search_locations)[0]


def _sum_gpu(*arguments):
    """The same as sum_particles, in single precision on a GPU"""
    import mlx.core as mx

    *source, points, irho, radius, ig0, fields = arguments
    n, npoint, nout = source[0].size, points.shape[1], 6 if fields else 3
    name = gpu_name()
    if name == "cuda":
        _find_cuda_headers()
    kernel = (mx.fast.metal_kernel if name == "metal" else mx.fast.cuda_kernel)(
        name="csr3d_sum_particles",
        input_names="sx sy sz sux suy sus weight points parameters sizes".split(),
        output_names=["out"],
        header=GPU_HEADER,
        source=THREAD_INDEX[name] + GPU_SOURCE,
    )
    strides = [int(s.size > 1) for s in source[3:]]
    out = np.zeros((nout, npoint))

    with mx.stream(mx.gpu):
        source = [mx.array(s) for s in source]
        parameters = mx.array([irho, radius, ig0], dtype=mx.float32)
        for first in range(0, npoint, 4096):
            group = points[:, first : first + 4096]
            m = group.shape[1]
            # Threads with consecutive indices are at different points for the same particle. If there are fewer points
            # than threads that run together, they also take different particles, that are adjacent in memory.
            stride = 1 if m >= 32 else 32
            chunk = CHUNK * stride
            step = max(1, PAIRS // m // chunk) * chunk
            for start in range(0, n, step):
                stop = min(n, start + step)
                nthread = -(-(stop - start) // chunk) * stride
                sizes = [start, stop, nthread, m, chunk, stride, *strides]
                (part,) = kernel(
                    inputs=[
                        *source,
                        mx.array(group.T.ravel()),
                        parameters,
                        mx.array(sizes, dtype=mx.uint32),
                    ],
                    template=[("FIELDS", fields), ("NOUT", nout)],
                    grid=(nthread * m, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(nthread, m, nout)],
                    output_dtypes=[mx.float32],
                )
                out[:, first : first + m] += np.array(part).sum(axis=0, dtype=float).T
    return out
