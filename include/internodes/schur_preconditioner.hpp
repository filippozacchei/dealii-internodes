// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 F. Zacchei, A. Dall'Olio, M. Bucelli, P. C. Africa, P. Gervasio

#ifndef INTERNODES_SCHUR_PRECONDITIONER_HPP
#define INTERNODES_SCHUR_PRECONDITIONER_HPP

#include <deal.II/base/subscriptor.h>

#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include "internodes/multi_domain_problem.hpp"

#include <memory>
#include <vector>

namespace internodes
{
  /**
   * @brief Optimal Schur-complement preconditioner @f$P@f$ (paper's
   * "Optimal preconditioner" section): applies @f$P^{-1}@f$ by solving an
   * auxiliary Neumann-to-Dirichlet problem on the master subdomain, using
   * the *same bilinear form* as the master's own primal problem (via
   * `problem->master->localBilinearForm()`), then extracting the trace of
   * the solution back onto the interface.
   *
   * The bilinear form is not hardcoded (e.g. as mass + stiffness, which
   * coincides with it only for the paper's test problem @f$Lu=-\Delta u+u@f$):
   * it is taken from `problem->master->localBilinearForm()`, so the
   * auxiliary problem uses the same bilinear form as the primal problem
   * for any PDE model, as the paper's construction requires.
   */
  class SchurPreconditioner : public Subscriptor
  {
  public:
    void
    initialize(const std::shared_ptr<MultiDomainProblem> &problem);

    void
    vmult(TrilinosWrappers::MPI::Vector       &dst,
          const TrilinosWrappers::MPI::Vector &src) const;

    void
    assembly();

  private:
    std::shared_ptr<MultiDomainProblem> problem;

    TrilinosWrappers::PreconditionAMG preconditioner_problem;

    TrilinosWrappers::SparseMatrix        matrix;
    mutable TrilinosWrappers::MPI::Vector rhs;
    mutable TrilinosWrappers::MPI::Vector dst_global;

    std::vector<types::global_dof_index> owned_indices;
    std::vector<types::global_dof_index> interface_indices;
  };
} // namespace internodes

#endif // INTERNODES_SCHUR_PRECONDITIONER_HPP
