#!/usr/bin/env python3
"""Generate the ELAST3D sequence: Newton tangents of a 3D nonlinear elasticity problem.

A cantilever [0, nx h] x [0, ny h] x [0, nz h] (h = 1/nz), clamped at x = 0, deforms under a
dead body load b = -lambda g e_z in a compressible neo-Hookean material

    W(F) = mu/2 (tr F^T F - 3) - mu ln J + lam/2 (ln J)^2,
    P(F) = mu (F - F^-T) + lam ln J F^-T,

discretized with trilinear (Q1) hexahedra on a uniform nx x ny x nz grid, 2x2x2 Gauss
quadrature, 3 displacement DOFs per node. The material is high contrast: spherical stiff
inclusions (Young's modulus `contrast` x the matrix's) at seeded random positions.

The load is applied by continuation, lambda = j / L for j = 1..L, with damped Newton at
each level. Each written system is the Newton system at one iterate u:

    matrix_k = K(u) = dR/du,   rhs_k = -R(u),   R(u) = f_int(u) - lambda f_ext

so every file is a linear system that a real Newton solve has to solve. Iterates whose
tangent differs from the last written one by less than --min-change are skipped, so k
counts written systems, not Newton steps.

After each load level, an irreversible damage variable d_e in [0, damage_max] is updated
per element from the largest strain-energy density it has seen, and scales the element's
stiffness by (1 - d_e). Damage is held fixed during a level's Newton solve.

K is symmetric (it is the Hessian of the energy at fixed damage) and positive definite while
the beam is stable; its structure is fixed, and its values change through the deformation
(geometric and material stiffness) and, between levels, through damage.

Ordering: free nodes (i = 1..nx, j = 0..ny, k = 0..nz; i = 0 is clamped and eliminated) are
numbered lexicographically, x fastest, with the 3 DOFs of a node interleaved (u, v, w):
    dof = 3 * ((i - 1) + nx * (j + (ny + 1) * k)) + c
so the node strides are 3 / 3 nx / 3 nx (ny + 1), exactly the top_opt layout. An interior row
has 27 nodes x 3 = 81 nonzeros.

The Newton systems are solved here with CG preconditioned by smoothed-aggregation AMG
(pyamg) using the six rigid-body modes, to a relative 1e-10.
"""

import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401  (sp.linalg.norm, eigsh)

try:
  import pyamg
except ImportError:  # pragma: no cover
  pyamg = None


# Writes a sparse matrix as text: "rows cols nnz", then the row pointers, the column
# indices and the values, one array per line.
def write_csr(path, A):
  A = A.tocsr()
  A.sort_indices()
  # repr() is the shortest string that round-trips a double, and much faster than %.17g.
  with open(path, "w") as file:
    file.write(f"{A.shape[0]} {A.shape[1]} {A.nnz}\n")
    file.write(" ".join(map(str, A.indptr.tolist())) + "\n")
    file.write(" ".join(map(str, A.indices.tolist())) + "\n")
    file.write(" ".join(map(repr, A.data.tolist())) + "\n")


# Writes a vector as text, one value per line, exactly round-tripping each double.
def write_vec(path, b):
  with open(path, "w") as file:
    file.write("\n".join(map(repr, b.tolist())) + "\n")


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--grid", type=int, nargs=3, default=[96, 24, 24], metavar=("NX", "NY", "NZ"),
                      help="elements per direction (default 96 24 24: n = 180,000)")
  parser.add_argument("--young", type=float, default=1.0, help="Young's modulus of the matrix phase")
  parser.add_argument("--poisson", type=float, default=0.3, help="Poisson ratio (both phases)")
  parser.add_argument("--contrast", type=float, default=10.0,
                      help="inclusion / matrix stiffness ratio (at 100 even tuned SA-AMG stalls)")
  parser.add_argument("--inclusion-radius", type=float, default=0.15, help="inclusion radius (beam depth = 1)")
  parser.add_argument("--inclusion-frac", type=float, default=0.2, help="target inclusion volume fraction")
  parser.add_argument("--seed", type=int, default=1, help="seed for the inclusion positions")
  parser.add_argument("--gravity", type=float, default=0.004,
                      help="body-force density at full load (with the default damage: ~50%% deflection)")
  parser.add_argument("--load-steps", type=int, default=10, help="load-continuation levels L")
  parser.add_argument("--newton-tol", type=float, default=1e-8, help="||R|| / ||lambda f_ext|| to stop Newton")
  parser.add_argument("--newton-maxit", type=int, default=25,
                      help="Newton steps per load level before giving up")
  parser.add_argument("--damage-y0", type=float, default=3e-3,
                      help="damage threshold on the element strain-energy density (inf = no damage)")
  parser.add_argument("--damage-yc", type=float, default=5e-3,
                      help="damage growth scale: d = 1 - exp(-(Y_max - Y0) / Yc)")
  parser.add_argument("--damage-max", type=float, default=0.95,
                      help="cap on d; the residual stiffness 1 - d keeps equilibrium solvable")
  parser.add_argument("--min-change", type=float, default=1e-4,
                      help="skip a tangent whose relative change from the last written one is below this")
  parser.add_argument("--chunk", type=int, default=8192, help="elements per assembly chunk (memory)")
  parser.add_argument("--out-matrix", help="directory for matrix_<k>.txt")
  parser.add_argument("--out-rhs", help="directory for rhs_<k>.txt")
  parser.add_argument("--dry-run", action="store_true", help="solve and report, write nothing")
  parser.add_argument("--check", action="store_true",
                      help="finite-difference check of the tangent on a small mesh, then exit")
  args = parser.parse_args()
  if not args.check and not args.dry_run and not (args.out_matrix and args.out_rhs):
    parser.error("--out-matrix and --out-rhs are required unless --dry-run or --check")
  return args


class Beam:
  """Mesh, material, and vectorized Q1 assembly of f_int and the tangent.

  Displacement vectors have length n. Element arrays index DOFs through elem_dofs_padded,
  where clamped DOFs point to an extra slot n that always holds 0 (in u) or is discarded
  (in f), so clamped nodes need no special case in the assembly loops.
  """

  def __init__(self, args):
    self.nx, self.ny, self.nz = args.grid
    nx, ny, nz = self.nx, self.ny, self.nz
    self.h = 1.0 / nz
    h = self.h
    self.n = 3 * nx * (ny + 1) * (nz + 1)  # free DOFs
    self.chunk = args.chunk

    def node_id(i, j, k):
      """Free node number of grid node (i, j, k); clamped nodes (i = 0) give -1."""
      return np.where(i == 0, -1, (i - 1) + nx * (j + (ny + 1) * k))

    # Grid position of every element, by its lowest corner.
    elem_i, elem_j, elem_k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    elem_i, elem_j, elem_k = elem_i.ravel(), elem_j.ravel(), elem_k.ravel()
    self.ne = elem_i.size
    # Local node a = (ax, ay, az), ax fastest; reference coordinate xi_a = 2 a - 1.
    local_offsets = np.array([(ax, ay, az) for az in (0, 1) for ay in (0, 1) for ax in (0, 1)])
    elem_nodes = node_id(elem_i[:, None] + local_offsets[None, :, 0], elem_j[:, None] + local_offsets[None, :, 1],
                         elem_k[:, None] + local_offsets[None, :, 2])
    elem_dofs = np.where(elem_nodes[:, :, None] >= 0,
                         3 * elem_nodes[:, :, None] + np.arange(3)[None, None, :], -1)
    self.elem_dofs = elem_dofs.reshape(self.ne, 24)                                  # -1 = clamped
    self.elem_dofs_padded = np.where(self.elem_dofs >= 0, self.elem_dofs, self.n)  # clamped -> a zero pad slot

    # Gauss points and shape-function gradients: the same for every element (uniform grid).
    xi_nodes = local_offsets * 2.0 - 1.0
    gauss_coord = 1.0 / np.sqrt(3.0)
    gauss_points = np.array([(x, y, z) for z in (-gauss_coord, gauss_coord)
                             for y in (-gauss_coord, gauss_coord) for x in (-gauss_coord, gauss_coord)])
    self.G = np.empty((8, 8, 3))  # [q, a, J] = dN_a / dX_J at Gauss point q
    for q, xi_q in enumerate(gauss_points):
      for node in range(8):
        xi_a = xi_nodes[node]
        factors = 1.0 + xi_a * xi_q  # N_a = prod(factors) / 8
        # dN_a/dxi in each direction, times dxi/dX = 2/h.
        self.G[q, node, 0] = xi_a[0] * factors[1] * factors[2] / 8.0 * (2.0 / h)
        self.G[q, node, 1] = factors[0] * xi_a[1] * factors[2] / 8.0 * (2.0 / h)
        self.G[q, node, 2] = factors[0] * factors[1] * xi_a[2] / 8.0 * (2.0 / h)
    self.wdet = (h ** 3) / 8.0  # quadrature weight 1 x det(dX/dxi)
    self.GG = np.einsum("qaJ,qbJ->qab", self.G, self.G)  # [q, a, b] = sum_J G[q,a,J] G[q,b,J]

    # Material: inclusion centres (beam depth 1), Lame parameters per element.
    rng = np.random.default_rng(args.seed)
    Lx, Ly, Lz = nx * h, ny * h, nz * h
    radius = args.inclusion_radius
    # Enough spheres for the target volume fraction, ignoring overlap and clipping at the surface.
    n_inc = max(0, int(round(args.inclusion_frac * Lx * Ly * Lz / (4.0 / 3.0 * np.pi * radius ** 3))))
    centres = rng.uniform([0, 0, 0], [Lx, Ly, Lz], size=(n_inc, 3))
    elem_centres = np.stack([(elem_i + 0.5) * h, (elem_j + 0.5) * h, (elem_k + 0.5) * h], axis=1)
    # An element is stiff if its centre lies in any inclusion.
    in_inclusion = np.zeros(self.ne, dtype=bool)
    for centre in centres:
      in_inclusion |= np.sum((elem_centres - centre) ** 2, axis=1) <= radius * radius
    E = np.where(in_inclusion, args.young * args.contrast, args.young)
    nu = args.poisson
    self.mu0 = E / (2.0 * (1.0 + nu))                       # undamaged Lame parameters
    self.lam0 = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    # Damage d_e in [0, damage_max] scales the element's stored energy by (1 - d_e).
    self.d = np.zeros(self.ne)
    self.Ymax = np.zeros(self.ne)  # largest undamaged energy density seen so far
    self.mu, self.lam = self.mu0.copy(), self.lam0.copy()  # current (damaged) Lame parameters
    self.inc_frac = in_inclusion.mean()  # actual stiff fraction of elements
    self.n_inc = n_inc

    # External load per unit lambda: body force -g e_z, consistent nodal weights vol / 8.
    f_ext_padded = np.zeros(self.n + 1)
    np.add.at(f_ext_padded, self.elem_dofs_padded[:, 2::3].ravel(), -args.gravity * h ** 3 / 8.0)
    self.f_ext = f_ext_padded[: self.n]

    # The CSR structure is fixed: map every (free, free) element entry to its slot once.
    rows = np.repeat(self.elem_dofs, 24, axis=1)
    cols = np.tile(self.elem_dofs, (1, 24))
    self.keep = (rows >= 0) & (cols >= 0)  # [e, 576]
    entry_keys = rows[self.keep].astype(np.int64) * self.n + cols[self.keep]  # row * n + col
    del rows, cols
    # Sorted unique keys give the CSR entries in row order; `slot` maps each element entry to one.
    unique_keys, self.slot = np.unique(entry_keys, return_inverse=True)
    del entry_keys
    self.indices = (unique_keys % self.n).astype(np.int32)
    row_counts = np.bincount(unique_keys // self.n, minlength=self.n)
    self.indptr = np.concatenate([[0], np.cumsum(row_counts)]).astype(np.int64)
    self.nnz = unique_keys.size
    del unique_keys
    # Where each element's kept entries start in `slot`, so chunks can find theirs.
    self.kept_start = np.concatenate([[0], np.cumsum(self.keep.sum(axis=1))])

    # Free-node coordinates, in DOF order, for the rigid-body modes.
    node_i, node_j, node_k = np.meshgrid(np.arange(1, nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    free_ids = node_id(node_i, node_j, node_k).ravel()
    self.xyz = np.empty((free_ids.size, 3))
    self.xyz[free_ids] = np.stack([node_i.ravel() * h, node_j.ravel() * h, node_k.ravel() * h], axis=1)

  def _kinematics(self, u_elem, q):
    """F, F^-1 and ln J at Gauss point q for a chunk of elements.

    Raises FloatingPointError if any element is inverted (det F <= 0).
    """
    F = np.eye(3)[None] + np.einsum("eai,aJ->eiJ", u_elem, self.G[q])
    detF = np.linalg.det(F)
    if np.any(detF <= 0):
      raise FloatingPointError("element inverted (det F <= 0)")
    return F, np.linalg.inv(F), np.log(detF)

  def element_energy_density(self, u):
    """Undamaged strain-energy density W0(F) per element, averaged over its Gauss points."""
    u_padded = np.append(u, 0.0)
    Y = np.zeros(self.ne)
    for chunk_begin in range(0, self.ne, self.chunk):
      chunk_end = min(self.ne, chunk_begin + self.chunk)
      u_elem = u_padded[self.elem_dofs_padded[chunk_begin:chunk_end]].reshape(-1, 8, 3)
      mu, lam = self.mu0[chunk_begin:chunk_end], self.lam0[chunk_begin:chunk_end]
      for q in range(8):
        F, _, lnJ = self._kinematics(u_elem, q)
        trC = np.einsum("eiJ,eiJ->e", F, F)
        Y[chunk_begin:chunk_end] += (0.5 * mu * (trC - 3.0) - mu * lnJ + 0.5 * lam * lnJ ** 2) / 8.0
    return Y

  def update_damage(self, u, y0, yc, dmax):
    """Staggered, irreversible damage update from the history maximum of Y (after a level)."""
    self.Ymax = np.maximum(self.Ymax, self.element_energy_density(u))
    d_new = np.minimum(dmax, 1.0 - np.exp(-np.maximum(0.0, self.Ymax - y0) / yc))
    self.d = np.maximum(self.d, d_new)  # damage never decreases
    self.mu = (1.0 - self.d) * self.mu0
    self.lam = (1.0 - self.d) * self.lam0

  def energy(self, u):
    """Stored energy sum_e int W(F) dX with the current damage (no load term)."""
    u_padded = np.append(u, 0.0)
    total = 0.0
    for chunk_begin in range(0, self.ne, self.chunk):
      chunk_end = min(self.ne, chunk_begin + self.chunk)
      u_elem = u_padded[self.elem_dofs_padded[chunk_begin:chunk_end]].reshape(-1, 8, 3)
      mu, lam = self.mu[chunk_begin:chunk_end], self.lam[chunk_begin:chunk_end]
      for q in range(8):
        F, _, lnJ = self._kinematics(u_elem, q)
        trC = np.einsum("eiJ,eiJ->e", F, F)
        total += self.wdet * np.sum(0.5 * mu * (trC - 3.0) - mu * lnJ + 0.5 * lam * lnJ ** 2)
    return total

  def internal_force(self, u, tangent=False):
    """f_int(u), and with tangent=True also K(u) = d f_int / du as CSR."""
    u_padded = np.append(u, 0.0)
    f_padded = np.zeros(self.n + 1)
    data = np.zeros(self.nnz) if tangent else None
    eye3 = np.eye(3)
    for chunk_begin in range(0, self.ne, self.chunk):
      chunk_end = min(self.ne, chunk_begin + self.chunk)
      u_elem = u_padded[self.elem_dofs_padded[chunk_begin:chunk_end]].reshape(-1, 8, 3)
      mu, lam = self.mu[chunk_begin:chunk_end], self.lam[chunk_begin:chunk_end]
      f_elem = np.zeros((chunk_end - chunk_begin, 8, 3))
      K_elem = np.zeros((chunk_end - chunk_begin, 8, 3, 8, 3)) if tangent else None
      for q in range(8):
        F, Finv, lnJ = self._kinematics(u_elem, q)    # Finv[e, J, i] = (F^-1)_{Ji}
        FinvT = np.transpose(Finv, (0, 2, 1))         # F^-T, [e, i, J]
        P = mu[:, None, None] * (F - FinvT) + (lam * lnJ)[:, None, None] * FinvT
        # f_a,i = int P_iJ dN_a/dX_J
        f_elem += self.wdet * np.einsum("eiJ,aJ->eai", P, self.G[q])
        if tangent:
          # A_iJkL = mu d_ik d_JL + (mu - lam ln J) Finv_Li Finv_Jk + lam Finv_Ji Finv_Lk.
          # With H[e, a, k] = sum_J G[a, J] Finv[J, k], contracting with G on both sides:
          # K[a i, b k] = mu GG[a, b] d_ik + c1 H[a, k] H[b, i] + lam H[a, i] H[b, k].
          H = np.einsum("aJ,eJk->eak", self.G[q], Finv)
          c1 = mu - lam * lnJ
          K_elem += self.wdet * (
            mu[:, None, None, None, None] * np.einsum("ab,ik->aibk", self.GG[q], eye3)[None]
            + c1[:, None, None, None, None] * np.einsum("eak,ebi->eaibk", H, H)
            + lam[:, None, None, None, None] * np.einsum("eai,ebk->eaibk", H, H))
      np.add.at(f_padded, self.elem_dofs_padded[chunk_begin:chunk_end].ravel(), f_elem.reshape(-1))
      if tangent:
        # Add the chunk's free-free entries into their CSR slots.
        chunk_values = K_elem.reshape(chunk_end - chunk_begin, 576)[self.keep[chunk_begin:chunk_end]]
        chunk_slots = self.slot[self.kept_start[chunk_begin]: self.kept_start[chunk_end]]
        data += np.bincount(chunk_slots, weights=chunk_values, minlength=self.nnz)
    f = f_padded[: self.n]
    if not tangent:
      return f
    return f, sp.csr_matrix((data, self.indices, self.indptr), shape=(self.n, self.n))

  def rigid_body_modes(self):
    """Three translations and three rotations of the free nodes (near-nullspace for SA)."""
    x, y, z = self.xyz[:, 0], self.xyz[:, 1], self.xyz[:, 2]
    B = np.zeros((3 * x.size, 6))
    for c in range(3):
      B[c::3, c] = 1.0
    B[0::3, 3], B[1::3, 3] = -y, x   # rotation about z
    B[1::3, 4], B[2::3, 4] = -z, y   # rotation about x
    B[0::3, 5], B[2::3, 5] = z, -x   # rotation about y
    return B


def solve(K, rhs, B):
  """CG + smoothed-aggregation AMG on 3x3 node blocks; GMRES if CG falls short.

  Returns the solution, the iteration count, and the true relative residual. If neither
  reaches 1e-8, the GMRES result is returned anyway.

  pyamg's defaults stall on this problem (300+ iterations); evolution strength, energy-
  minimizing prolongation smoothing and symmetric block Gauss-Seidel converge in ~16.
  """
  amg = pyamg.smoothed_aggregation_solver(
    K.tobsr(blocksize=(3, 3)), B=B, symmetry="symmetric", max_coarse=500,
    strength=("evolution", {"k": 2, "proj_type": "l2", "epsilon": 4.0}),
    smooth=("energy", {"krylov": "cg", "maxiter": 3, "degree": 2}),
    presmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
    postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}))
  rhs_norm = np.linalg.norm(rhs)
  for accel in ("cg", "gmres"):
    residuals = []
    x = amg.solve(rhs, tol=1e-10, accel=accel, maxiter=500, residuals=residuals)
    relres = np.linalg.norm(rhs - K @ x) / rhs_norm
    if relres <= 1e-8:
      break
  return x, len(residuals) - 1, relres


def check(args):
  """Finite-difference check of the tangent, and symmetry / zero-strain sanity, small mesh."""
  args.grid = [4, 2, 2]
  args.inclusion_frac = 0.3
  args.inclusion_radius = 0.4
  beam = Beam(args)
  rng = np.random.default_rng(0)
  u = 0.05 * rng.standard_normal(beam.n)
  _, K = beam.internal_force(u, tangent=True)
  # K v against a central difference of f_int along a random direction v.
  v = rng.standard_normal(beam.n)
  eps = 1e-6
  fd = (beam.internal_force(u + eps * v) - beam.internal_force(u - eps * v)) / (2 * eps)
  tangent_error = np.linalg.norm(K @ v - fd) / np.linalg.norm(fd)
  asymmetry = sp.linalg.norm(K - K.T) / sp.linalg.norm(K)
  # At u = 0 there is no stress, and the clamped beam must be strictly stable.
  f_zero, K_zero = beam.internal_force(np.zeros(beam.n), tangent=True)
  min_eigenvalue = sp.linalg.eigsh(K_zero, k=1, sigma=0, which="LM")[0][0]
  print(f"n = {beam.n}, nnz = {beam.nnz}, {beam.n_inc} inclusions (stiff fraction {beam.inc_frac:.2f})")
  print(f"tangent vs central differences {tangent_error:.2e}, ||K - K^T||/||K|| {asymmetry:.2e}")
  print(f"||f_int(0)|| = {np.linalg.norm(f_zero):.2e}, smallest eigenvalue of K(0) = {min_eigenvalue:.3e}")
  ok = tangent_error < 1e-6 and asymmetry < 1e-12 and np.linalg.norm(f_zero) < 1e-12 and min_eigenvalue > 0
  print("OK" if ok else "FAILED")
  sys.exit(0 if ok else 1)


def main():
  args = parse_args()
  if pyamg is None:
    sys.exit("error: gen_elast3d.py needs pyamg (pip install pyamg)")
  if args.check:
    check(args)
  start_time = time.time()
  beam = Beam(args)
  n = beam.n
  print(f"# grid {beam.nx} x {beam.ny} x {beam.nz} elements, n = {n}, nnz = {beam.nnz} "
        f"({beam.nnz / n:.2f}/row), {beam.n_inc} inclusions, stiff fraction {beam.inc_frac:.3f}, "
        f"setup {time.time() - start_time:.1f} s", flush=True)
  if not args.dry_run:
    os.makedirs(args.out_matrix, exist_ok=True)
    os.makedirs(args.out_rhs, exist_ok=True)

  B = beam.rigid_body_modes()
  u = np.zeros(n)
  # records: (k, lam, newton_step, rel_R, drift, change) of each written system.
  records, K_first, K_first_norm, K_last = [], None, None, None
  k = 0  # number of systems written so far
  max_deflection = 0.0
  for load_step in range(1, args.load_steps + 1):
    lam_load = load_step / args.load_steps
    f_ext = lam_load * beam.f_ext
    f_ext_norm = np.linalg.norm(f_ext)
    # One extra pass, so the last allowed step is still followed by a convergence test.
    for newton_step in range(args.newton_maxit + 1):
      assemble_start = time.time()
      f_int, K = beam.internal_force(u, tangent=True)
      R = f_int - f_ext
      rel_R = np.linalg.norm(R) / f_ext_norm
      assemble_s = time.time() - assemble_start
      if rel_R <= args.newton_tol:
        break
      if newton_step == args.newton_maxit:
        sys.exit(f"error: Newton did not converge at load {lam_load:.2f} (rel R {rel_R:.3e})")

      # Write the Newton system at this iterate, unless its tangent barely differs from
      # the last one written.
      if K_first is None:
        K_first, K_first_norm = K, sp.linalg.norm(K)
      change = sp.linalg.norm(K - K_last) / sp.linalg.norm(K_last) if K_last is not None else 1.0
      if change >= args.min_change:
        k += 1
        drift = sp.linalg.norm(K - K_first) / K_first_norm  # relative Frobenius distance from A_1
        if not args.dry_run:
          write_csr(os.path.join(args.out_matrix, f"matrix_{k}.txt"), K)
          write_vec(os.path.join(args.out_rhs, f"rhs_{k}.txt"), -R)
        records.append((k, lam_load, newton_step, rel_R, drift, change))
        K_last = K
        tag = f"matrix_{k}"
      else:
        tag = "(skipped)"

      solve_start = time.time()
      du, linear_iters, linear_relres = solve(K, -R, B)
      solve_s = time.time() - solve_start
      # Backtracking (Armijo) on the potential energy Pi(u) = W(u) - f_ext . u, which Newton
      # minimizes. Not on ||R||: the beam is slender (cond(K) ~ 1e5-1e6), so a good step leaves
      # large membrane forces that inflate ||R|| while moving u almost nothing.
      # Near convergence the energy decrease drops below roundoff in Pi, so a step that
      # reduces ||R|| is accepted as well. Below a step length of 1/64 the step is taken anyway,
      # unless it inverts an element.
      potential_0 = beam.energy(u) - f_ext @ u
      slope = R @ du  # dPi/dalpha at 0, < 0 for an SPD tangent
      R_norm = np.linalg.norm(R)
      step_length = 1.0
      while True:
        try:
          u_trial = u + step_length * du
          if (beam.energy(u_trial) - f_ext @ u_trial <= potential_0 + 1e-4 * step_length * slope
              or np.linalg.norm(beam.internal_force(u_trial) - f_ext) < R_norm or step_length < 1.0 / 64):
            break
        except FloatingPointError:  # the trial step inverts an element
          if step_length < 1.0 / 64:
            sys.exit("error: line search could not avoid an inverted element")
        step_length /= 2
      u = u + step_length * du
      print(f"  load {lam_load:.2f} newton {newton_step}: rel R {rel_R:.3e}  {tag:12s} assemble {assemble_s:5.1f} s,"
            f" solve {solve_s:5.1f} s ({linear_iters} it, {linear_relres:.1e}), step {step_length:g}", flush=True)
    max_deflection = -u[2::3].min()  # largest downward displacement of any node
    print(f"load {lam_load:.2f} converged after {newton_step} Newton steps, max deflection {max_deflection:.4f}"
          f" (length {beam.nx * beam.h:.2f}, depth 1)", flush=True)

    # Report the energy densities of the converged state, then update the damage for the next level.
    Y = beam.element_energy_density(u)
    if np.isfinite(args.damage_y0):
      beam.update_damage(u, args.damage_y0, args.damage_yc, args.damage_max)
    percentiles = np.percentile(Y, [50, 90, 99, 99.9])
    print(f"  energy density Y: median {percentiles[0]:.3e} p90 {percentiles[1]:.3e} p99 {percentiles[2]:.3e}"
          f" p99.9 {percentiles[3]:.3e} max {Y.max():.3e};"
          f" damage: d>0.1 in {np.mean(beam.d > 0.1):.2%}, d>0.9 in {np.mean(beam.d > 0.9):.2%}"
          f" of elements, max d {beam.d.max():.3f}", flush=True)

  asymmetry = sp.linalg.norm(K_last - K_last.T) / sp.linalg.norm(K_last)
  summary = [
    f"# ELAST3D Newton sequence, generated {time.strftime('%Y-%m-%d %H:%M:%S')} in {time.time() - start_time:.0f} s",
    "# compressible neo-Hookean cantilever, Q1 hexahedra, clamped at x = 0, dead body load -g e_z",
    f"# grid {beam.nx} x {beam.ny} x {beam.nz} elements (h = 1/{beam.nz}), n = {n}, nnz = {beam.nnz}"
    f" ({beam.nnz / n:.2f}/row); node strides 3 / {3 * beam.nx} / {3 * beam.nx * (beam.ny + 1)}",
    f"# E {args.young}  nu {args.poisson}  contrast {args.contrast}  inclusions {beam.n_inc} (r {args.inclusion_radius},"
    f" stiff fraction {beam.inc_frac:.3f}, seed {args.seed})  g {args.gravity}  load steps {args.load_steps}"
    f"  newton tol {args.newton_tol}  min change {args.min_change}",
    f"# damage Y0 {args.damage_y0}  Yc {args.damage_yc}  d_max {args.damage_max}: at the end d>0.1 in"
    f" {np.mean(beam.d > 0.1):.2%} and d>0.9 in {np.mean(beam.d > 0.9):.2%} of elements",
    f"# max deflection at full load {max_deflection:.4f};  ||K - K^T||/||K|| of the last matrix {asymmetry:.2e}",
    "# k  load  newton_step  rel_R  drift_to_A1  change_from_prev",
  ] + [f"{k_} {l:.4f} {i} {r:.6e} {d:.6e} {c:.6e}" for k_, l, i, r, d, c in records]
  print("\n".join(summary))
  if not args.dry_run:
    with open(os.path.join(args.out_matrix, "sequence_info.txt"), "w") as file:
      file.write("\n".join(summary) + "\n")


if __name__ == "__main__":
  main()