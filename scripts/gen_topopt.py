#!/usr/bin/env python3
"""Generate the topology-optimization sequences: the stiffness systems of 3D SIMP compliance minimization.

A Python port of top_b8.m, Sigmund's 99-line code as extended to 3D trilinear bricks by Wang,
de Sturler and Paulino (Int. J. Numer. Meth. Eng. 69, 2007), which produced the matrices of
Carr et al. (SISC 43(3), 2021). Half MBB beam on an nelx x nely x nelz element grid, clamped at
x = 0, unit load in -y along the edge x = nelx, y = 0. SIMP with penalty `penal`, the
mesh-independency sensitivity filter of radius `rmin`, and the optimality-criteria update.

System k is the stiffness system of design iteration k, restricted to the free DOFs:
    matrix_k = K(x_k)(free, free),   rhs_k = F(free)  (the same for every k).
The run stops early, with fewer systems, once the largest design change is at most 0.001.
Free nodes are numbered x fastest with 3 interleaved DOFs, so the node strides are
3 / 3 nelx / 3 nelx (nely + 1). Entries that cancel to exactly zero are dropped. MATLAB's
summation order leaves about 0.7% of them as roundoff of order 1e-18, so its files have that
many more nonzeros; every other entry agrees.

    small: --grid 100 20 20 --iterations 50   (n = 132,300)
    large: --grid 150 30 30 --iterations 31   (n = 432,450)

MATLAB solves each system with a direct solver. Here it is CG with smoothed-aggregation AMG to a
relative residual of --tol, so later designs agree with the MATLAB files to that accuracy, not bitwise
(to 2e-9 relative over the 50 small systems).
"""

import argparse
import os
import sys
import time

# Multithreaded BLAS slows pyamg's dense coarse-level work by up to 3x here. This must be set
# before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pyamg  # noqa: E402
import scipy.ndimage as ndi  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402


def element_stiffness(nu=0.3, E=1.0):
  """The 24 x 24 stiffness matrix of a unit trilinear brick, exactly as in top_b8.m.

  The matrix has only ten distinct magnitudes. Each entry of `term_index` names one of them
  (1-based) with a sign, and `coefficients` holds their values for Poisson ratio nu.
  """
  term_index = np.array([
      [1, 2, 2, 3, 4, 4, 5, -4, 6, 7, -2, 8, 5, 6, -4, 7, 8, -2, 9, -8, -8, 10, -6, -6],
      [2, 1, 2, -4, 5, 6, 4, 3, 4, -2, 7, 8, 6, 5, -4, -8, 9, -8, 8, 7, -2, -6, 10, -6],
      [2, 2, 1, -4, 6, 5, 6, -4, 5, -8, -8, 9, 4, 4, 3, -2, 8, 7, 8, -2, 7, -6, -6, 10],
      [3, -4, -4, 1, -2, -2, 7, 2, -8, 5, 4, -6, 7, -8, 2, 5, -6, 4, 10, 6, 6, 9, 8, 8],
      [4, 5, 6, -2, 1, 2, 2, 7, 8, -4, 3, 4, 8, 9, -8, -6, 5, -4, 6, 10, -6, -8, 7, -2],
      [4, 6, 5, -2, 2, 1, 8, -8, 9, -6, -4, 5, 2, 8, 7, -4, 4, 3, 6, -6, 10, -8, -2, 7],
      [5, 4, 6, 7, 2, 8, 1, -2, 2, 3, -4, 4, 9, 8, -8, 10, 6, -6, 5, -6, -4, 7, -8, -2],
      [-4, 3, -4, 2, 7, -8, -2, 1, -2, 4, 5, -6, -8, 7, 2, 6, 10, 6, -6, 5, 4, 8, 9, 8],
      [6, 4, 5, -8, 8, 9, 2, -2, 1, -4, -6, 5, 8, 2, 7, -6, 6, 10, 4, -4, 3, -2, -8, 7],
      [7, -2, -8, 5, -4, -6, 3, 4, -4, 1, 2, -2, 10, -6, 6, 9, -8, 8, 7, 8, 2, 5, 6, 4],
      [-2, 7, -8, 4, 3, -4, -4, 5, -6, 2, 1, -2, -6, 10, 6, 8, 7, 2, -8, 9, 8, 6, 5, 4],
      [8, 8, 9, -6, 4, 5, 4, -6, 5, -2, -2, 1, 6, 6, 10, -8, 2, 7, 2, -8, 7, -4, -4, 3],
      [5, 6, 4, 7, 8, 2, 9, -8, 8, 10, -6, 6, 1, 2, -2, 3, 4, -4, 5, -4, -6, 7, -2, -8],
      [6, 5, 4, -8, 9, 8, 8, 7, 2, -6, 10, 6, 2, 1, -2, -4, 5, -6, 4, 3, -4, -2, 7, -8],
      [-4, -4, 3, 2, -8, 7, -8, 2, 7, 6, 6, 10, -2, -2, 1, 4, -6, 5, -6, 4, 5, 8, 8, 9],
      [7, -8, -2, 5, -6, -4, 10, 6, -6, 9, 8, -8, 3, -4, 4, 1, -2, 2, 7, 2, 8, 5, 4, 6],
      [8, 9, 8, -6, 5, 4, 6, 10, 6, -8, 7, 2, 4, 5, -6, -2, 1, -2, 2, 7, -8, -4, 3, -4],
      [-2, -8, 7, 4, -4, 3, -6, 6, 10, 8, 2, 7, -4, -6, 5, 2, -2, 1, -8, 8, 9, 6, 4, 5],
      [9, 8, 8, 10, 6, 6, 5, -6, 4, 7, -8, 2, 5, 4, -6, 7, 2, -8, 1, -2, -2, 3, -4, -4],
      [-8, 7, -2, 6, 10, -6, -6, 5, -4, 8, 9, -8, -4, 3, 4, 2, 7, 8, -2, 1, 2, 4, 5, 6],
      [-8, -2, 7, 6, -6, 10, -4, 4, 3, 2, 8, 7, -6, -4, 5, 8, -8, 9, -2, 2, 1, 4, 6, 5],
      [10, -6, -6, 9, -8, -8, 7, 8, -2, 5, 6, -4, 7, -2, 8, 5, -4, 6, 3, 4, 4, 1, 2, 2],
      [-6, 10, -6, 8, 7, -2, -8, 9, -8, 6, 5, -4, -2, 7, 8, 4, 3, 4, -4, 5, 6, 2, 1, 2],
      [-6, -6, 10, 8, -2, 7, -2, 8, 7, 4, 4, 3, -8, -8, 9, 6, -4, 5, -4, 6, 5, 2, 2, 1]])
  coefficients = np.array([4 / 9 - 2 * nu / 3, 1 / 12, -1 / 9, nu / 3 - 1 / 12, 1 / 18, 1 / 24, -5 / 36 + nu / 6,
                           nu / 6 - 1 / 24, -1 / 18 + nu / 6, -1 / 9 + nu / 6])
  scale = E / (1 + nu) / (1 - 2 * nu)
  return np.sign(term_index) * coefficients[np.abs(term_index) - 1] * scale


class Mesh:
  """Global DOF d (0-based) of node (ix, iy, iz) (1-based, as in top_b8.m) is 3 * node + d.

  Nodes are numbered x fastest, then y, then z, over all nodes including the clamped ones;
  `free` selects the unknowns.
  """

  def __init__(self, nelx, nely, nelz):
    self.nelx, self.nely, self.nelz = nelx, nely, nelz
    nodes_per_row, nodes_per_layer = nelx + 1, (nely + 1) * (nelx + 1)
    self.ndof = 3 * (nelz + 1) * nodes_per_layer

    def node(ix, iy, iz):
      return (iz - 1) * nodes_per_layer + (iy - 1) * nodes_per_row + (ix - 1)

    # Element DOFs in the loop order of top_b8.m (elz, ely, elx; elx fastest), each row sorted
    # ascending as dof() returns it, which is the order KE refers to.
    elem_z, elem_y, elem_x = np.meshgrid(np.arange(1, nelz + 1), np.arange(1, nely + 1), np.arange(1, nelx + 1),
                                         indexing="ij")
    elem_x, elem_y, elem_z = elem_x.ravel(), elem_y.ravel(), elem_z.ravel()
    corner_nodes = [node(elem_x + dx, elem_y + dy, elem_z + dz) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
    self.edofs = np.stack([3 * corner + component for corner in corner_nodes for component in range(3)], axis=1)
    self.edofs.sort(axis=1)

    # Clamp every DOF on the face x = 0, and load the edge x = nelx, y = 0 with -1 in y.
    node_y, node_z = np.meshgrid(np.arange(1, nely + 2), np.arange(1, nelz + 2), indexing="ij")
    fixed_dofs = np.concatenate([3 * node(1, node_y.ravel(), node_z.ravel()) + component for component in range(3)])
    self.free = np.setdiff1d(np.arange(self.ndof), fixed_dofs)
    self.F = np.zeros(self.ndof)
    self.F[3 * node(nelx + 1, 1, np.arange(1, nelz + 2)) + 1] = -1.0

    # Element entries in the order top_b8.m passes them to sparse(): per element, row-major in KE.
    # Duplicates are summed one by one in that order, so that entries cancel to exactly zero
    # where MATLAB's do. The order depends only on the mesh and is computed once.
    entry_keys = (np.repeat(self.edofs, 24, axis=1).ravel() * self.ndof + np.tile(self.edofs, (1, 24)).ravel())
    self.order = np.argsort(entry_keys, kind="stable")  # stable: equal keys keep their assembly order
    entry_keys = entry_keys[self.order]
    self.starts = np.flatnonzero(np.r_[True, entry_keys[1:] != entry_keys[:-1]])  # first copy of each entry
    self.counts = np.diff(np.r_[self.starts, entry_keys.size])                    # copies of each entry
    self.urow, self.ucol = np.divmod(entry_keys[self.starts], self.ndof)          # its row and column


def stiffness(mesh, KE, x, penal):
  """The global stiffness for densities x, restricted to the free DOFs, as sorted CSR.

  Each element's KE is scaled by x_e^penal (SIMP). Exact zeros are removed.
  """
  entry_values = (x.ravel()[:, None, None] ** penal * KE[None]).ravel()[mesh.order]
  # Sum the copies of each entry one at a time, in assembly order: pass `offset` adds the
  # copy at that offset to every entry that has one.
  summed = entry_values[mesh.starts].copy()
  for offset in range(1, int(mesh.counts.max())):
    has_copy = mesh.counts > offset
    summed[has_copy] += entry_values[mesh.starts[has_copy] + offset]
  K = sp.csr_matrix((summed, (mesh.urow, mesh.ucol)), shape=(mesh.ndof, mesh.ndof))
  A = K[mesh.free][:, mesh.free].tocsr()
  A.eliminate_zeros()
  A.sort_indices()
  return A


def rigid_body_modes(mesh):
  """Three translations and three rotations of the free nodes (near-nullspace for SA)."""
  nodes_x, nodes_y, nodes_z = mesh.nelx + 1, mesh.nely + 1, mesh.nelz + 1
  # Node coordinates in node order (x fastest), in units of the element size.
  z, y, x = np.meshgrid(np.arange(nodes_z), np.arange(nodes_y), np.arange(nodes_x), indexing="ij")
  xyz = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(float)
  B = np.zeros((mesh.ndof, 6))
  for component in range(3):
    B[component::3, component] = 1.0
  X, Y, Z = xyz.T
  B[0::3, 3], B[1::3, 3] = -Y, X   # rotation about z
  B[1::3, 4], B[2::3, 4] = -Z, Y   # rotation about x
  B[0::3, 5], B[2::3, 5] = Z, -X   # rotation about y
  return B[mesh.free]


# Two smoothed-aggregation setups. Neither converges on every design: the first is faster and
# more often fine, the second rescues some of its failures.
AMG_SETUPS = (
  ("energy", dict(strength=("evolution", {"k": 2, "proj_type": "l2", "epsilon": 4.0}),
                  smooth=("energy", {"krylov": "cg", "maxiter": 3, "degree": 2}),
                  presmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
                  postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}))),
  ("default", {}),
)


def solve(A, b, B, tol, accept=1e-8):
  """AMG-preconditioned Krylov on the diagonally scaled system D^-1/2 A D^-1/2.

  Void elements are 1e9 times softer than solid ones, and AMG fails on some designs. Each setup
  is tried with CG, then GMRES (CG breaks down if the cycle is not positive definite). If none
  reaches 10 tol, the best result is accepted when it is below `accept`, since a SciPy direct
  solve takes hours at this size. The direct solve is the last resort.

  Returns the solution, a label naming the method and its iteration count, and the true
  relative residual ||b - A u|| / ||b||.
  """
  scale = 1.0 / np.sqrt(A.diagonal())  # D^-1/2
  A_scaled = (sp.diags(scale) @ A @ sp.diags(scale)).tocsr().tobsr(blocksize=(3, 3))
  b_norm = np.linalg.norm(b)
  best = (np.inf, None, None)  # (relres, solution, label) of the best failed attempt
  for name, setup_options in AMG_SETUPS:
    # If A B ~ 0, then A_scaled (D^1/2 B) ~ 0, so the near-nullspace is scaled by D^1/2.
    amg = pyamg.smoothed_aggregation_solver(A_scaled, B=B / scale[:, None], symmetry="symmetric", max_coarse=500,
                                            coarse_solver="splu", **setup_options)
    for accel in ("cg", "gmres"):
      residuals = []
      # Solve A_scaled y = D^-1/2 b, then u = D^-1/2 y.
      u = scale * amg.solve(scale * b, tol=tol, accel=accel, maxiter=300, residuals=residuals)
      relres = np.linalg.norm(b - A @ u) / b_norm
      if relres <= 10 * tol:
        return u, f"{name} {accel} {len(residuals) - 1}", relres
      if relres < best[0]:
        best = (relres, u, f"{name} {accel} {len(residuals) - 1}")
  if best[0] <= accept:
    return best[1], best[2] + " (accepted)", best[0]
  u = spla.spsolve(A.tocsc(), b)
  return u, "direct", np.linalg.norm(b - A @ u) / b_norm


def sensitivity_filter(x, dc, rmin):
  """Sigmund's mesh-independency filter: a weighted average of x * dc over the elements within
  distance rmin, divided by x. The weights fall linearly from rmin at the centre to 0 at rmin,
  and the neighbourhood is cut off at the mesh boundary.
  """
  reach = int(np.floor(rmin))
  offsets = np.arange(-reach, reach + 1)
  dz, dy, dx = np.meshgrid(offsets, offsets, offsets, indexing="ij")
  weights = np.maximum(0.0, rmin - np.sqrt(dx ** 2 + dy ** 2 + dz ** 2))
  # Zero padding outside the mesh; weight_total counts only the weights that fell inside.
  weighted_sum = ndi.correlate(x * dc, weights, mode="constant", cval=0.0)
  weight_total = ndi.correlate(np.ones_like(x), weights, mode="constant", cval=0.0)
  return weighted_sum / (x * weight_total)


def optimality_criteria(x, volfrac, dc):
  """The optimality-criteria update: x_new = x sqrt(-dc / lambda), limited to a move of 0.2 per
  iteration and to [0.001, 1], with lambda found by bisection so the volume equals volfrac.
  """
  lambda_low, lambda_high, move = 0.0, 100000.0, 0.2
  while lambda_high - lambda_low > 1e-4:
    lambda_mid = 0.5 * (lambda_high + lambda_low)
    xnew = np.maximum(0.001, np.maximum(x - move, np.minimum(1.0, np.minimum(x + move, x * np.sqrt(-dc / lambda_mid)))))
    if xnew.sum() - volfrac * x.size > 0:  # too much material: raise lambda
      lambda_low = lambda_mid
    else:
      lambda_high = lambda_mid
  return xnew


# Writes a CSR matrix as text: "rows cols nnz", then the row pointers, the column indices and the
# values, one array per line. repr() is the shortest string that round-trips a double.
def write_csr(path, A):
  with open(path, "w") as file:
    file.write(f"{A.shape[0]} {A.shape[1]} {A.nnz}\n")
    file.write(" ".join(map(str, A.indptr.tolist())) + "\n")
    file.write(" ".join(map(str, A.indices.tolist())) + "\n")
    file.write(" ".join(map(repr, A.data.tolist())) + "\n")


# Writes a vector as text, one value per line, exactly round-tripping each double.
def write_vec(path, b):
  with open(path, "w") as file:
    file.write("\n".join(map(repr, b.tolist())) + "\n")


def main():
  np.random.seed(0)  # pyamg's setup draws random start vectors
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--grid", type=int, nargs=3, default=[100, 20, 20], metavar=("NELX", "NELY", "NELZ"),
                      help="elements per direction")
  parser.add_argument("--volfrac", type=float, default=0.3, help="target volume fraction of material")
  parser.add_argument("--penal", type=float, default=3.0, help="SIMP penalty exponent")
  parser.add_argument("--rmin", type=float, default=1.5, help="sensitivity filter radius, in elements")
  parser.add_argument("--iterations", type=int, default=50, help="most design iterations, one system each")
  parser.add_argument("--tol", type=float, default=1e-12, help="relative residual of each AMG-CG solve")
  parser.add_argument("--out-matrix", help="directory for matrix_<k>.txt")
  parser.add_argument("--out-rhs", help="directory for rhs_<k>.txt")
  args = parser.parse_args()

  mesh = Mesh(*args.grid)
  KE = element_stiffness()
  B = rigid_body_modes(mesh)
  b = mesh.F[mesh.free]
  x = np.full((args.grid[2], args.grid[1], args.grid[0]), args.volfrac)  # densities, indexed [z, y, x]
  print(f"# grid {args.grid}, n = {mesh.free.size}, volfrac {args.volfrac}, penal {args.penal}, rmin {args.rmin}",
        flush=True)
  for out_dir in (args.out_matrix, args.out_rhs):
    if out_dir:
      os.makedirs(out_dir, exist_ok=True)

  for k in range(1, args.iterations + 1):
    iteration_start = time.time()
    A = stiffness(mesh, KE, x, args.penal)
    if args.out_matrix:
      write_csr(os.path.join(args.out_matrix, f"matrix_{k}.txt"), A)
    if args.out_rhs:
      write_vec(os.path.join(args.out_rhs, f"rhs_{k}.txt"), b)
    u_free, solver_info, relres = solve(A, b, B, args.tol)
    U = np.zeros(mesh.ndof)
    U[mesh.free] = u_free
    U_elem = U[mesh.edofs]
    # Compliance u_e^T KE u_e of each element at full density, and its derivative under SIMP.
    elem_compliance = np.einsum("ei,ij,ej->e", U_elem, KE, U_elem).reshape(x.shape)
    compliance = float((x ** args.penal * elem_compliance).sum())
    dc = sensitivity_filter(x, -args.penal * x ** (args.penal - 1) * elem_compliance, args.rmin)
    xnew = optimality_criteria(x, args.volfrac, dc)
    change = float(np.abs(xnew - x).max())
    x = xnew
    print(f"It. {k:4d}  obj {compliance:10.4f}  vol {x.mean():6.3f}  ch. {change:6.3f}  nnz {A.nnz}  "
          f"{solver_info} ({relres:.1e})  {time.time() - iteration_start:.1f} s", flush=True)
    if change <= 0.001:
      break


if __name__ == "__main__":
  main()