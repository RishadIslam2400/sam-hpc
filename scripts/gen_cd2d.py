#!/usr/bin/env python3
"""Generate the CD2D sequence: Newton Jacobians of a nonlinear 2D convection-diffusion problem.

PDE, on the unit square with homogeneous Dirichlet boundary conditions:
  -div((eta + gamma u^2) grad u) + r u_x + s u_y + t u = lambda f

discretized with second-order central finite differences on an N x N grid of interior
points (h = 1/(N+1), n = N^2, lexicographic ordering with x varying fastest). The
diffusion term is conservative: the coefficient on the face between two nodes is the mean
of k(u) = eta + gamma u^2 at those nodes, so k_face = eta + gamma (u_P^2 + u_Q^2) / 2.

The nonlinearity is handled with load continuation (lambda rises from 1/L to 1 in L
steps) and damped Newton at each load level. Each written system is the Newton system at
one iterate u:
  matrix_k = J(u),   rhs_k = -F(u)

so every file is a linear system that a real Newton solve has to solve. Iterates whose
Jacobian differs from the last written one by less than --min-change are skipped, so k
counts written systems, not Newton steps. J is a 5-point stencil with the same structure
at every step and values that change with u: the diffusion coefficients through k(u), and
the Newton terms k'(u) (u_Q - u_P) make J nonsymmetric even before convection does.
"""

import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--grid", type=int, default=450, help="interior points per side N (n = N^2)")
  parser.add_argument("--eta", type=float, default=1.0, help="linear diffusion coefficient")
  parser.add_argument("--gamma", type=float, default=0.5, help="nonlinear diffusion coefficient (k = eta + gamma u^2)")
  parser.add_argument("--r", type=float, default=200.0, help="convection velocity in x")
  parser.add_argument("--s", type=float, default=100.0, help="convection velocity in y")
  parser.add_argument("--t", type=float, default=0.0, help="reaction coefficient")
  parser.add_argument("--f", type=float, default=3000.0, help="amplitude of the source term")
  parser.add_argument("--load-steps", type=int, default=10, help="load continuation levels (1 = plain Newton)")
  parser.add_argument("--newton-tol", type=float, default=1e-8, help="relative ||F|| at which Newton stops")
  parser.add_argument("--max-newton", type=int, default=30, help="Newton steps per load level")
  parser.add_argument("--min-change", type=float, default=1e-4,
                      help="skip a Jacobian whose relative change from the last written one is below this")
  parser.add_argument("--max-systems", type=int, default=0, help="stop after this many systems (0 = no limit)")
  parser.add_argument("--out-matrix", required=True, help="directory for matrix_<k>.txt")
  parser.add_argument("--out-rhs", required=True, help="directory for rhs_<k>.txt")
  parser.add_argument("--dry-run", action="store_true", help="report the sequence without writing files")
  return parser.parse_args()

class Problem:
  """The discretized PDE: grid, coefficients and source term, with F(u) and J(u).

  Grid arrays are indexed [y, x]: rows run in y, columns in x. Arrays named with a
  capital letter hold the grid padded with the boundary; P, Q and K are grids too.
  """

  def __init__(self, args):
    self.N = args.grid
    self.h = 1.0 / (args.grid + 1)
    self.eta, self.gamma, self.r, self.s, self.t = args.eta, args.gamma, args.r, args.s, args.t
    x = np.arange(1, self.N + 1) * self.h  # interior coordinates, the same in both directions
    X, Y = np.meshgrid(x, x)
    # Gaussian source centred at (0.35, 0.6).
    self.f = args.f * np.exp(-((X - 0.35) ** 2 + (Y - 0.6) ** 2) / 0.05)

  # The nonlinear diffusion coefficient k(u) = eta + gamma u^2. Not used below:
  # residual() and jacobian() compute it inline on the padded grid.
  def k(self, u):
    return self.eta + self.gamma * u * u

  # Turns the vector of interior unknowns into an (N+2) x (N+2) grid with a ring of
  # boundary values, all 0 by the homogeneous Dirichlet condition.
  def _pad(self, u):
    U = np.zeros((self.N + 2, self.N + 2))
    U[1:-1, 1:-1] = u.reshape(self.N, self.N)
    return U

  # The nonlinear residual F(u) at load parameter lam; the PDE is solved where F = 0.
  def residual(self, u, lam):
    U = self._pad(u)
    K = self.eta + self.gamma * U * U  # k(u) on the padded grid
    P = U[1:-1, 1:-1]   # u at the interior nodes
    Kp = K[1:-1, 1:-1]  # k(u) at the interior nodes
    h2 = self.h * self.h
    F = np.zeros_like(P)  # residual on the interior grid, flattened on return
    # East, west, north and south neighbours of every interior node.
    for neighbor_slice in ((slice(1, -1), slice(2, None)), (slice(1, -1), slice(0, -2)),
                           (slice(2, None), slice(1, -1)), (slice(0, -2), slice(1, -1))):
      Q, Kq = U[neighbor_slice], K[neighbor_slice]
      # Diffusive flux across the face to this neighbour, with the face coefficient.
      F -= 0.5 * (Kp + Kq) * (Q - P) / h2
    # Central differences for convection, then the reaction term and the scaled source.
    F += self.r * (U[1:-1, 2:] - U[1:-1, :-2]) / (2 * self.h)
    F += self.s * (U[2:, 1:-1] - U[:-2, 1:-1]) / (2 * self.h)
    F += self.t * P - lam * self.f
    return F.ravel()

  # The sparse Jacobian J(u) = dF/du: row P holds the derivatives of F_P with respect to u_P
  # and its four neighbours. It does not depend on lam, since the source term is constant.
  def jacobian(self, u):
    N, h = self.N, self.h
    h2 = h * h
    U = self._pad(u)
    K = self.eta + self.gamma * U * U  # k(u) on the padded grid
    P = U[1:-1, 1:-1]   # u at the interior nodes
    Kp = K[1:-1, 1:-1]  # k(u) at the interior nodes
    g = self.gamma
    diag = np.full((N, N), self.t)  # dF_P/du_P, starting from the reaction term
    neighbors = {  # slice of each neighbour, and the convection term of its coupling
      "E": ((slice(1, -1), slice(2, None)), self.r / (2 * h)),
      "W": ((slice(1, -1), slice(0, -2)), -self.r / (2 * h)),
      "N": ((slice(2, None), slice(1, -1)), self.s / (2 * h)),
      "S": ((slice(0, -2), slice(1, -1)), -self.s / (2 * h)),
    }

    off_diag = {}  # dF_P/du_Q for each neighbour direction, as an N x N grid
    for name, (neighbor_slice, convection) in neighbors.items():
      Q, Kq = U[neighbor_slice], K[neighbor_slice]  # the neighbour of every interior node (N x N)
      k_face = 0.5 * (Kp + Kq)  # face coefficient between P and Q
      # d/du_P of -k_face (u_Q - u_P) / h^2, where dk_face/du_P = gamma u_P.
      diag += (k_face - g * P * (Q - P)) / h2
      # d/du_Q of the same term, where dk_face/du_Q = gamma u_Q, plus convection.
      off_diag[name] = (-(k_face + g * Q * (Q - P)) / h2) + convection
    node_index = np.arange(N * N).reshape(N, N)  # unknown number of each interior node
    rows, cols, vals = [node_index.ravel()], [node_index.ravel()], [diag.ravel()]

    # Neighbours that are boundary nodes are Dirichlet zeros, not unknowns: drop those
    # couplings by keeping only the nodes whose neighbour in this direction is interior.
    for name, d_row, d_col in (("E", 0, 1), ("W", 0, -1), ("N", 1, 0), ("S", -1, 0)):
      row_begin, row_end = max(0, -d_row), N - max(0, d_row)
      col_begin, col_end = max(0, -d_col), N - max(0, d_col)
      row_nodes = node_index[row_begin:row_end, col_begin:col_end]
      col_nodes = node_index[row_begin + d_row:row_end + d_row, col_begin + d_col:col_end + d_col]
      rows.append(row_nodes.ravel())
      cols.append(col_nodes.ravel())
      vals.append(off_diag[name][row_begin:row_end, col_begin:col_end].ravel())
    J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(N * N, N * N))
    J.sort_indices()
    return J


# Writes a sparse matrix as text: "rows cols nnz", then the row pointers, the column
# indices and the values, one array per line. Values keep full double precision.
def write_csr(path, A):
  A = A.tocsr()
  A.sort_indices()
  with open(path, "w") as file:
    file.write(f"{A.shape[0]} {A.shape[1]} {A.nnz}\n")
    file.write(" ".join(map(str, A.indptr.tolist())) + "\n")
    file.write(" ".join(map(str, A.indices.tolist())) + "\n")
    file.write(" ".join(f"{value:.17g}" for value in A.data.tolist()) + "\n")


# Writes a vector as text, one value per line, at full double precision.
def write_vec(path, b):
  np.savetxt(path, b, fmt="%.17g")


def main():
  args = parse_args()
  problem = Problem(args)
  n = problem.N * problem.N
  if not args.dry_run:
    os.makedirs(args.out_matrix, exist_ok=True)
    os.makedirs(args.out_rhs, exist_ok=True)

  u = np.zeros(n)
  records = []  # (k, lam, newton_step, relative ||F||, drift, change) of each written system
  A_first = A_last = None  # first and last written Jacobians
  first_norm = None
  k = 0  # number of systems written so far
  start_time = time.time()
  done = False

  # Load continuation: solve for lam = 1/L, 2/L, ..., 1, each starting from the previous solution.
  for load_step in range(1, args.load_steps + 1):
    lam = load_step / args.load_steps
    F = problem.residual(u, lam)
    f_norm = np.linalg.norm(lam * problem.f.ravel())  # ||lam f||, the scale for the stopping test
    for newton_step in range(args.max_newton):
      F_norm = np.linalg.norm(F)
      if F_norm <= args.newton_tol * f_norm:
        break

      # Write the Newton system at this iterate, unless its Jacobian barely differs from
      # the last one written.
      J = problem.jacobian(u)
      change = np.inf if A_last is None else spla.norm(J - A_last) / spla.norm(A_last)
      if change >= args.min_change:
        k += 1
        if A_first is None:
          A_first, first_norm = J, spla.norm(J)
        drift = spla.norm(J - A_first) / first_norm  # relative Frobenius distance from A_1
        records.append((k, lam, newton_step, F_norm / f_norm, drift, change))
        if not args.dry_run:
          write_csr(os.path.join(args.out_matrix, f"matrix_{k}.txt"), J)
          write_vec(os.path.join(args.out_rhs, f"rhs_{k}.txt"), -F)
        A_last = J
        print(f"  system {k:3d}: load {lam:.3f} newton {newton_step:2d}  ||F||/||f|| {F_norm / f_norm:.3e}"
              f"  drift to A_1 {drift:.3e}  change {change:.3e}  max u {np.abs(u).max():.3f}",
              flush=True)
        if args.max_systems and k >= args.max_systems:
          done = True
          break

      # Newton step J delta = -F, solved directly, with backtracking: halve the step until
      # ||F|| decreases. Below a step length of 1e-4 the step is taken anyway.
      newton_update = spla.spsolve(J.tocsc(), -F)
      step_length = 1.0
      while True:
        u_new = u + step_length * newton_update
        F_new = problem.residual(u_new, lam)
        if np.linalg.norm(F_new) < F_norm or step_length < 1e-4:
          break
        step_length *= 0.5
      u, F = u_new, F_new
    else:
      # The Newton loop ran out of steps without converging; continue with the next load.
      print(f"warning: load {lam:.3f} did not converge in {args.max_newton} Newton steps", file=sys.stderr)
    if done:
      break

  asymmetry = spla.norm(A_last - A_last.T) / spla.norm(A_last)
  summary = [
    f"# CD2D Newton sequence, generated {time.strftime('%Y-%m-%d %H:%M:%S')} in {time.time() - start_time:.0f} s",
    f"# -div((eta + gamma u^2) grad u) + r u_x + s u_y + t u = lambda f on (0,1)^2, u = 0 on the boundary",
    f"# grid {problem.N} x {problem.N} (n = {n}), h = 1/{problem.N + 1}",
    f"# eta {args.eta}  gamma {args.gamma}  r {args.r}  s {args.s}  t {args.t}  f {args.f}"
    f"  load steps {args.load_steps}  newton tol {args.newton_tol}  min change {args.min_change}",
    f"# cell Peclet (eta only) {max(abs(args.r), abs(args.s)) * problem.h / (2 * args.eta):.3f}"
    f"   ||A - A^T||/||A|| of the last matrix {asymmetry:.3e}",
    "# k  load  newton_step  rel_F  drift_to_A1  change_from_prev",
  ] + [f"{k} {lam:.4f} {it} {rf:.6e} {d:.6e} {c:.6e}" for k, lam, it, rf, d, c in records]
  print("\n".join(summary))
  if not args.dry_run:
    with open(os.path.join(args.out_matrix, "sequence_info.txt"), "w") as file:
      file.write("\n".join(summary) + "\n")


if __name__ == "__main__":
  main()
