// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 F. Zacchei, A. Dall'Olio, M. Bucelli, P. C. Africa, P. Gervasio

#ifndef INTERNODES_INTERFACE_DOF_HANDLER_RBF_HPP
#define INTERNODES_INTERFACE_DOF_HANDLER_RBF_HPP

#include <deal.II/base/process_grid.h>

#include <deal.II/lac/lapack_full_matrix.h>
#ifdef DEAL_II_WITH_SCALAPACK
#  include <deal.II/lac/scalapack.h>
#endif
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/trilinos_precondition.h>

#include "internodes/interface_dof_handler.hpp"
#include "internodes/rtree_handler.hpp"

#include <map>
#include <memory>
#include <string>

namespace internodes
{
  /**
   * @brief Interface DoF handler for geometrically non-conforming
   * interfaces, using rescaled localized radial basis function (RL-RBF)
   * interpolation (Deparis et al. 2014) in place of Lagrange interpolation.
   *
   * Implements the @f$R_{12}@f$/@f$R_{21}@f$ operators of the paper's RBF
   * interpolation: given the RBF matrix @f$\Phi_{kk}@f$ (entries
   * @f$\phi_j^{(k)}(x_i^{\Gamma_k})@f$, assembled here as `Phi`) and its action
   * on the constant function 1 (the `scaling_factors` vector, i.e.
   * @f$\Phi_{kk}^{-1}\mathbf 1@f$), interpolate() evaluates
   * @f$(R_{lk})_{ij} = (\Phi_{lk}\Phi_{kk}^{-1})_{ij} /
   * (\Phi_{lk}\Phi_{kk}^{-1}\mathbf 1)_i@f$ implicitly, without ever forming
   * @f$\Phi_{kk}^{-1}@f$ explicitly.
   */
  class InterfaceDoFHandlerRBF : public InterfaceDoFHandler
  {
  public:
    /// RBF kernel choice; see evaluate_rbf().
    enum class Mode
    {
      Wendland, ///< Wendland @f$C^2@f$ compactly-supported kernel (as in the
                ///< paper; default).
      Gaussian, ///< Gaussian kernel.
      IMQ,      ///< Inverse multiquadric kernel.
    };

    InterfaceDoFHandlerRBF(
      const std::shared_ptr<const DoFHandler<dim>> &dof_handler,
      const std::shared_ptr<const MeshHandler>     &triangulation,
      const std::set<types::boundary_id>           &interface_id,
      const std::set<types::boundary_id>           &neumann_id,
      const std::set<types::boundary_id>           &dirichlet_id,
      double                                          radius,
      Mode                                            mode = Mode::Wendland);

    InterfaceDoFHandlerRBF() : InterfaceDoFHandler() {}

    ~InterfaceDoFHandlerRBF() override;

    /// Evaluates the chosen RBF kernel at @p distance (i.e. at @f$x -
    /// x_j^{\Gamma_k}@f$ for the node the kernel is centered at), with
    /// support radius `radius`.
    double
    evaluate_rbf(const Point<dim> &distance) const;

    void
    interpolate(TrilinosWrappers::MPI::Vector       &dst,
                const TrilinosWrappers::MPI::Vector &src,
                const std::vector<Point<dim>>       &points) const override;

    /// Computes the RBF weights (sparse, in `destination_points_map`) of the
    /// destination points owned by this rank. Unlike the Lagrange base
    /// class, this needs no geometric search: the weights of a destination
    /// point depend only on the (globally replicated) source support
    /// points, so every rank can compute the weights of the points it owns
    /// on its own, without a global gather of the full map.
    void
    setup_destination_points(const std::vector<Point<dim>> &points,
                             const IndexSet                &destination_owned) override;

    /// Number of nonzeros of the RBF matrix `Phi` (a diagnostic: its density
    /// relative to n_interface^2 is what drives the cost of the Phi solves).
    /// 64-bit: a (nearly) dense Phi at large radius exceeds 2^32 nonzeros.
    std::uint64_t
    phi_n_nonzero_elements() const
    {
      return Phi.n_nonzero_elements();
    }

    /// The Phi solve strategy actually used (after "auto" and fallbacks).
    const std::string &
    phi_solver_used() const
    {
      return phi_solver;
    }

  private:
    /// Name under which this handler's Phi solves are recorded in
    /// cg_statistics() (by interface size, to tell master from slave).
    std::string
    cg_tag() const
    {
      return "rbf_phi_n" + std::to_string(interface_dofs_owned().size());
    }

    void
    DoFs_values(const Point<dim>                                    &p,
                Vector<double>                                       &rhs_vector,
                const std::vector<std::pair<Point<dim>, unsigned int>> &results) const;

    double radius;
    Mode   mode = Mode::Wendland;

    SparsityPattern                 sp;
    TrilinosWrappers::SparseMatrix  Phi;
    TrilinosWrappers::MPI::Vector   scaling_factors;

    /// Phi solve strategy actually in use (see the constructor). At large
    /// radius Phi is close to dense (Test 5 at r_f=10: master 8%, slave
    /// 63%), so sparse factorizations fail (Amesos-KLU: fill-in; Ifpack
    /// ILU-T: crashed on the cluster) and CG needs thousands of iterations
    /// per solve; the default "auto" therefore uses a distributed dense
    /// factorization (ScaLAPACK) whenever Phi is at least 1% dense.
    std::string phi_solver;
    /// CG preconditioner for Phi (amg / amg_sub / none strategies).
    std::unique_ptr<TrilinosWrappers::PreconditionBase> phi_preconditioner;
    /// Replicated dense Cholesky factor of Phi ("dense" strategy).
    mutable LAPACKFullMatrix<double> Phi_dense;
#ifdef DEAL_II_WITH_SCALAPACK
    /// "scalapack" strategy: Phi^{-1}, dense, block-cyclically distributed
    /// over all ranks (only its lower triangle is valid after invert()).
    /// Sub-communicator of the ranks in the process grid (MPI_COMM_NULL on
    /// the others); freed in the destructor.
    MPI_Comm                                     phi_comm = MPI_COMM_NULL;
    std::shared_ptr<Utilities::MPI::ProcessGrid> phi_grid;
    std::unique_ptr<ScaLAPACKMatrix<double>>     Phi_inv;
    /// Global row/column of each local row/column of Phi_inv (cached so the
    /// per-solve mat-vec does not recompute them per entry).
    std::vector<unsigned int> phi_inv_rows, phi_inv_cols;
#endif

    /// Solves Phi x = b with the selected strategy; also fills @p x_full
    /// with the whole solution on every rank. @return CG iterations (0 for
    /// the direct strategy).
    unsigned int
    solve_Phi(TrilinosWrappers::MPI::Vector       &x,
              const TrilinosWrappers::MPI::Vector &b,
              Vector<double>                      &x_full) const;

    mutable TrilinosWrappers::MPI::Vector temp;
    mutable Vector<double>                temp_data;
    mutable Vector<double>                rhs;

    std::shared_ptr<RTreeHandler> rtree;

    /// Copy of `scaling_factors` as a serial Vector, for fast local dot
    /// products against sparse per-point RBF weight vectors in
    /// interpolate() (avoids repeated distributed-vector indexing).
    Vector<double> scaling_factor_vectors;
  };
} // namespace internodes

#endif // INTERNODES_INTERFACE_DOF_HANDLER_RBF_HPP
