import magpylib as magpy
import matplotlib.pyplot as plt
import numpy as np
from magpylib.magnet import Cuboid

from kernel import h, init_N
from magpylib_material_response import demag, meshing

# create the magnet
cuboid = Cuboid(dimension=(1, 1, 1), magnetization=(0, 0, 1))

# # mesh the magnet into (nx, ny, nz) cubes
nx, ny, nz = 10, 10, 10
susceptibility = 0.5
mesh = meshing.mesh_Cuboid(cuboid, target_elems=(nx, ny, nz), verbose=True)
demag.apply_demag(mesh, susceptibility=susceptibility, inplace=True)

# find the location of the cell centers
cell_centers = np.array([cell.position for cell in mesh])
M = mesh.getM(cell_centers)


Mr = np.load("m_small_chi_0point5.npy").reshape((-1, 3))

print(Mr / M)

# n = np.array((8, 8, 8))
# dx = np.array([1 / ni for ni in n])


# N = init_N(n, dx)
# M = np.zeros((*n, 3))
# M[..., 2] = 1.0

# h_d = h(N, M, n)


# Mr = M + susceptibility * h_d
# print(Mr.shape)

# Mx, My, Mz = Mr[..., 0], Mr[..., 1], Mr[..., 2]

# fig = plt.figure(figsize=(10, 8))
# ax = fig.add_subplot(111, projection="3d")

# x, y, z = np.meshgrid(
#     np.linspace(-1, 1, 8),
#     np.linspace(-1, 1, 8),
#     np.linspace(-1, 1, 8),
# )

# # Plot quiver
# ax.quiver(x, y, z, Mx, My, Mz, normalize=False, color="blue", length=1)

# # Labels
# ax.set_xlabel("X")
# ax.set_ylabel("Y")
# ax.set_zlabel("Z")
# ax.set_title("3D Quiver Plot")

# plt.show()

# Mr_true = np.load("M.npy")
