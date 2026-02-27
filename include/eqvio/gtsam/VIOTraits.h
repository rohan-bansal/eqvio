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

#include <gtsam/base/Manifold.h>
#include <gtsam/base/Lie.h>

#include "eqvio/mathematical/VIOState.h"
#include "eqvio/mathematical/VIOGroup.h"
#include "eqvio/mathematical/EqFMatrices.h"

/**
 * @file VIOTraits.h
 * @brief GTSAM manifold/Lie traits specializations for eqvio's VIOState and VIOGroup.
 *
 * These traits allow VIOState and VIOGroup to work with GTSAM's EquivariantFilter
 * template. The types themselves remain in eqvio; only the traits wrappers live here.
 */

namespace gtsam {

// ============================================================================
// traits<VIOState> — Dynamic-dimension manifold
// ============================================================================

template <>
struct traits<VIOState> {
    // Dynamic dimension
    enum { dimension = Eigen::Dynamic };

    // Required typedefs for dynamic manifold
    using TangentVector = Eigen::VectorXd;
    using ManifoldType = VIOState;

    static int GetDimension(const VIOState& xi) {
        return xi.Dim();
    }

    /**
     * @brief Retract: move from xi along tangent vector v.
     *
     * Uses the inverse-depth coordinate chart by default.
     * chartInv(v, xi) maps tangent vector v at origin xi back to the manifold.
     */
    static VIOState Retract(const VIOState& xi, const Eigen::VectorXd& v) {
        return VIOChart_invdepth.chartInv(v, xi);
    }

    /**
     * @brief LocalCoordinates: compute tangent vector from xi to other.
     *
     * Uses the inverse-depth coordinate chart by default.
     * chart(other, xi) gives coordinates of 'other' in the chart centered at xi.
     */
    static Eigen::VectorXd Local(const VIOState& xi, const VIOState& other) {
        return VIOChart_invdepth.chart(other, xi);
    }

    // Testable requirements
    static void Print(const VIOState& xi, const std::string& str = "") {
        std::cout << str << "VIOState(dim=" << xi.Dim()
                  << ", landmarks=" << xi.cameraLandmarks.size() << ")" << std::endl;
    }

    static bool Equals(const VIOState& xi1, const VIOState& xi2, double tol = 1e-9) {
        if (xi1.Dim() != xi2.Dim()) return false;
        Eigen::VectorXd diff = Local(xi1, xi2);
        return diff.norm() < tol;
    }
};

// Mark VIOState as a manifold
template <>
struct IsManifold<VIOState> : public std::true_type {};

// ============================================================================
// traits<VIOGroup> — Dynamic-dimension Lie group
// ============================================================================

template <>
struct traits<VIOGroup> {
    // Dynamic dimension
    enum { dimension = Eigen::Dynamic };

    // Required typedefs
    using TangentVector = Eigen::VectorXd;
    using ManifoldType = VIOGroup;

    static int GetDimension(const VIOGroup& X) {
        // bias(6) + pose(6) + velocity(3) + camera(6) + landmarks(4 each)
        return 6 + 6 + 3 + 6 + 4 * static_cast<int>(X.Q.size());
    }

    static VIOGroup Identity() {
        return VIOGroup::Identity();
    }

    static VIOGroup Compose(const VIOGroup& g1, const VIOGroup& g2) {
        return g1 * g2;
    }

    static VIOGroup Between(const VIOGroup& g1, const VIOGroup& g2) {
        return g1.inverse() * g2;
    }

    static VIOGroup Inverse(const VIOGroup& g) {
        return g.inverse();
    }

    static VIOGroup Expmap(const Eigen::VectorXd& v) {
        // Convert flat vector to VIOAlgebra and exponentiate
        VIOAlgebra alg;
        alg.u_beta = v.segment<6>(0);
        alg.U_A = liepp::se3d(v.segment<6>(6));
        alg.u_w = v.segment<3>(12);
        alg.U_B = liepp::se3d(v.segment<6>(15));
        const int numLandmarks = (v.size() - 21) / 4;
        alg.W.resize(numLandmarks);
        for (int i = 0; i < numLandmarks; ++i) {
            alg.W[i] = v.segment<4>(21 + 4 * i);
        }
        return VIOExp(alg);
    }

    static Eigen::VectorXd Logmap(const VIOGroup& /* g */) {
        // Not needed for the EqF flow — eqvio uses its own lift functions.
        throw std::runtime_error("VIOGroup::Logmap not implemented");
    }

    // Retract/Local for manifold interface
    static VIOGroup Retract(const VIOGroup& g, const Eigen::VectorXd& v) {
        return Compose(g, Expmap(v));
    }

    static Eigen::VectorXd Local(const VIOGroup& g, const VIOGroup& other) {
        return Logmap(Between(g, other));
    }

    // Testable
    static void Print(const VIOGroup& X, const std::string& str = "") {
        std::cout << str << "VIOGroup(landmarks=" << X.Q.size() << ")" << std::endl;
    }

    static bool Equals(const VIOGroup& X1, const VIOGroup& X2, double /*tol*/ = 1e-9) {
        // Simple structural equality check
        return X1.id == X2.id;
    }
};

// Mark VIOGroup as a manifold (it's actually a Lie group but this suffices)
template <>
struct IsManifold<VIOGroup> : public std::true_type {};

}  // namespace gtsam
