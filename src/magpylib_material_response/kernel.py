from collections.abc import Callable
from typing import TypeAlias

import numpy as np

_NewellFunc: TypeAlias = Callable[[float, float, float], float]
_DemagTensor: TypeAlias = list[list[np.ndarray]]


def f(x: float, y: float, z: float) -> np.ndarray:
    x, y, z = np.abs(x), abs(y), abs(z)
    x2, y2, z2 = x**2, y**2, z**2
    r = np.sqrt(x2 + y2 + z2)
    res = 1.0 / 6.0 * (2 * x2 - y2 - z2) * r

    with np.errstate(divide="ignore", invalid="ignore"):
        res += np.nan_to_num(
            (y / 2.0 * (z2 - x2) * np.asinh(y / np.sqrt(x2 + z2))), posinf=0, neginf=0
        )

        res += np.nan_to_num(
            (z / 2.0 * (y2 - x2) * np.asinh(z / np.sqrt(x2 + y2))), posinf=0, neginf=0
        )

        res -= np.nan_to_num((x * y * z * np.atan(y * z / (x * r))), posinf=0, neginf=0)

    print(res)
    return res


def g(x: float, y: float, z: float):
    z = np.abs(z)
    x2, y2, z2 = x**2, y**2, z**2
    r = np.sqrt(x2 + y2 + z2)

    res = -x * y * r / 3.0

    with np.errstate(divide="ignore", invalid="ignore"):
        res += np.nan_to_num(
            x * y * z * np.asinh(z / np.sqrt(x2 + y2)), posinf=0, neginf=0
        )

        res += np.nan_to_num(
            y / 6.0 * (3.0 * z2 - y2) * np.asinh(x / np.sqrt(y2 + z2)),
            posinf=0,
            neginf=0,
        )

        res += np.nan_to_num(
            x / 6.0 * (3.0 * z2 - x2) * np.asinh(y / np.sqrt(x2 + z2)),
            posinf=0,
            neginf=0,
        )

        res -= np.nan_to_num(z**3 / 6.0 * np.atan(x * y / (z * r)), posinf=0, neginf=0)

        res -= np.nan_to_num(
            z * y2 / 2.0 * np.atan(x * z / (y * r)), posinf=0, neginf=0
        )

        res -= np.nan_to_num(
            z * x2 / 2.0 * np.atan(y * z / (x * r)), posinf=0, neginf=0
        )

    return res


def F1(
    func: _NewellFunc,
    x: float,
    y: float,
    z: float,
    dz: float,
    dZ: float,
) -> float:
    return (
        func(x, y, z + dZ)
        - func(x, y, z)
        - func(x, y, z - dz + dZ)
        + func(x, y, z - dz)
    )


def F0(
    func: _NewellFunc,
    x: float,
    y: float,
    z: float,
    dy: float,
    dY: float,
    dz: float,
    dZ: float,
) -> float:
    return (
        F1(func, x, y + dY, z, dz, dZ)
        - F1(func, x, y, z, dz, dZ)
        - F1(func, x, y - dy + dY, z, dz, dZ)
        + F1(func, x, y - dy, z, dz, dZ)
    )


def newell(func, x, y, z, dx, dy, dz, dX, dY, dZ):
    res = (
        F0(func, x, y, z, dy, dY, dz, dZ)
        - F0(func, x - dx, y, z, dy, dY, dz, dZ)
        - F0(func, x + dX, y, z, dy, dY, dz, dZ)
        + F0(func, x - dx + dX, y, z, dy, dY, dz, dZ)
    )
    return -res / (4.0 * np.pi * dx * dy * dz)


def dipole_f(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dX: float,
    dY: float,
    dZ: float,
):
    z = z + dZ / 2.0 - dz / 2.0  # diff of cell centers for non-equidistant demag
    with np.errstate(divide="ignore", invalid="ignore"):
        res = (2.0 * x**2 - y**2 - z**2) * pow(x**2 + y**2 + z**2, -5.0 / 2.0)

    res[0, 0, 0] = 0.0
    return res * dx * dy * dz / (4.0 * np.pi)


def dipole_g(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dX: float,
    dY: float,
    dZ: float,
):
    z = z + dZ / 2.0 - dz / 2.0  # diff of cell centers for non-equidistant demag
    with np.errstate(divide="ignore", invalid="ignore"):
        res = 3.0 * x * y * pow(x**2 + y**2 + z**2, -5.0 / 2.0)
    res[0, 0, 0] = 0.0
    return res * dx * dy * dz / (4.0 * np.pi)


def demag_f(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dX: float,
    dY: float,
    dZ: float,
    p: int,
):
    res = dipole_f(x, y, z, dx, dy, dz, dX, dY, dZ)
    near = (x**2 + y**2 + z**2) / max(
        dx**2 + dy**2 + dz**2, dX**2 + dY**2 + dZ**2
    ) < p**2
    res[near] = newell(f, x[near], y[near], z[near], dx, dy, dz, dX, dY, dZ)
    return res


def demag_g(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    dX: float,
    dY: float,
    dZ: float,
    p: int,
):
    res = dipole_g(x, y, z, dx, dy, dz, dX, dY, dZ)
    near = (x**2 + y**2 + z**2) / max(
        dx**2 + dy**2 + dz**2, dX**2 + dY**2 + dZ**2
    ) < p**2
    res[near] = newell(g, x[near], y[near], z[near], dx, dy, dz, dX, dY, dZ)
    return res


def _shape(n, pbc=(0, 0, 0)):  # TODO: try padding to 2N-1 for small N like mumax does
    s = [1, 1, 1]
    for i in range(3):
        if n[i] == 1:
            continue
        if pbc[i] == 0:
            s[i] = 2 * n[i]
        else:
            s[i] = n[i]  # no need to pad if nonzero pbc
    return s


def init_N_component(
    perm: tuple[int, int, int],
    func: Callable,
    n: np.ndarray,  # (nx, ny, nz)
    dx: np.ndarray,  # (nx, ny, nz)
    p: int,
) -> np.ndarray:
    # dx /= dx.min()  # rescale dx to avoid NaNs when using single precision

    shape = _shape(n)

    ij = [np.fft.fftfreq(n, 1 / n) for n in shape]  # local indices
    ij = np.meshgrid(*ij, indexing="ij")

    x, y, z = (ij[ind] * dx[ind] for ind in perm)
    dx = [dx[ind] for ind in perm]  # type: ignore  # noqa: PGH003

    Nc = np.zeros(shape)

    Nc += func(x, y, z, *dx, *dx, p)

    axes = [i for i in range(3) if n[i] > 1]

    if len(axes) > 0:
        Nc = np.fft.rfftn(Nc, axes=axes)

    return Nc.real.copy()


def init_N(
    n: np.ndarray,  # (nx, ny, nz)
    dx: np.ndarray,  # (nx, ny, nz)
    p: int = 20,
) -> _DemagTensor:
    Nxx = init_N_component((0, 1, 2), demag_f, n, dx, p)
    Nxy = init_N_component((0, 1, 2), demag_g, n, dx, p)
    Nxz = init_N_component((0, 2, 1), demag_g, n, dx, p)
    Nyy = init_N_component((1, 2, 0), demag_f, n, dx, p)
    Nyz = init_N_component((1, 2, 0), demag_g, n, dx, p)
    Nzz = init_N_component((2, 0, 1), demag_f, n, dx, p)

    return [[Nxx, Nxy, Nxz], [Nxy, Nyy, Nyz], [Nxz, Nyz, Nzz]]


def h(
    N: _DemagTensor,
    M: np.ndarray,
    n: np.ndarray,  # (nx, ny, nz)
):
    axes = [i for i in range(3) if n[i] > 1]
    shape = _shape(n)

    s = [shape[i] for i in axes]

    hx = np.zeros(N[0][0].shape, dtype=np.complex128)
    hy = np.zeros(N[0][0].shape, dtype=np.complex128)
    hz = np.zeros(N[0][0].shape, dtype=np.complex128)

    for ax in range(3):
        m_pad_fft1D = np.fft.rfftn(M[:, :, :, (ax,)], axes=axes, s=s).squeeze(-1)

        hx += N[0][ax] * m_pad_fft1D
        hy += N[1][ax] * m_pad_fft1D
        hz += N[2][ax] * m_pad_fft1D

    hx = np.fft.irfftn(hx, axes=axes)
    hy = np.fft.irfftn(hy, axes=axes)
    hz = np.fft.irfftn(hz, axes=axes)

    return np.stack(
        (
            hx[: n[0], : n[1], : n[2]],
            hy[: n[0], : n[1], : n[2]],
            hz[: n[0], : n[1], : n[2]],
        ),
        axis=3,
    )


def main():
    n = np.array((32, 32, 2))
    dx = np.array([1 / ni for ni in n])

    N = init_N(n, dx)

    # for row in N:
    #     for elem in row:
    #         print(elem)

    M = np.zeros((*n, 3))
    M[..., 2] = 1.0

    h_d = h(N, M, n)

    print(h_d, h_d.shape)


if __name__ == "__main__":
    main()
