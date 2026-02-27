/*
    This file is part of EqVIO.

    EqVIO is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    EqVIO is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with EqVIO.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <gtsam/base/GroupAction.h>

#include "eqvio/gtsam/VIOTraits.h"
#include "eqvio/mathematical/VIOGroup.h"
#include "eqvio/mathematical/VIOState.h"

/**
 * @file VIOSymmetry.h
 * @brief GTSAM GroupAction wrapper for eqvio's stateGroupAction.
 *
 * Wraps the existing eqvio function stateGroupAction(VIOGroup, VIOState) -> VIOState
 * as a GTSAM GroupAction so it can be used with EquivariantFilter<VIOState, VIOSymmetry>.
 *
 * The VIO symmetry is a LEFT action: phi(X, xi) = stateGroupAction(X, xi).
 *
 * Note: This is a minimal wrapper. VIOFilter (the subclass of EquivariantFilter)
 * manages the group element directly, so the Orbit/Diffeomorphism helpers from
 * GroupAction are not used at runtime. The GroupAction base is provided for type
 * compatibility with the EquivariantFilter template.
 */
struct VIOSymmetry : public gtsam::GroupAction<VIOSymmetry, VIOGroup, VIOState> {
    static constexpr gtsam::ActionType type = gtsam::ActionType::Left;

    /// Left group action: phi(X, xi) = stateGroupAction(X, xi)
    VIOState operator()(const VIOGroup& X, const VIOState& xi,
                        gtsam::OptionalJacobian<Eigen::Dynamic, Eigen::Dynamic> /* H_X */ = {},
                        gtsam::OptionalJacobian<Eigen::Dynamic, Eigen::Dynamic> /* H_xi */ = {}) const {
        // Jacobians not computed — VIOFilter uses its own EqF matrices
        return stateGroupAction(X, xi);
    }
};
