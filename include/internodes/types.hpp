// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 F. Zacchei, A. Dall'Olio, M. Bucelli, P. C. Africa, P. Gervasio

#ifndef INTERNODES_TYPES_HPP
#define INTERNODES_TYPES_HPP

namespace internodes
{
  /**
   * @brief Geometrical space dimension.
   *
   * All the paper's numerical results are 3D, so it is fixed here at
   * compile time; templating this on the dimension (as deal.II
   * tutorials typically do) is a natural follow-up if 2D support is ever
   * needed.
   */
  constexpr unsigned int dim = 3;
} // namespace internodes

#endif // INTERNODES_TYPES_HPP
