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

#include <memory>
#include <ostream>

#include "eqvio/csv/CSVReader.h"
#include "eqvio/mathematical/EqFMatrices.h"
#include "eqvio/mathematical/IMUVelocity.h"
#include "eqvio/mathematical/VIOGroup.h"
#include "eqvio/mathematical/VIOState.h"
#include "eqvio/mathematical/VisionMeasurement.h"
#include "eqvio/gtsam/VIOSymmetry.h"

#include <gtsam/navigation/EquivariantFilter.h>

/** @brief The implementation of the EqF for VIO.
 *
 * This class implements the equivariant filter for visual inertial odometry as a
 * subclass of gtsam::EquivariantFilter<VIOState, VIOSymmetry>. The EqF dynamics
 * (group propagation, Riccati covariance, Kalman update, innovation lift) are
 * handled directly using eqvio's mathematical machinery, while the base class
 * provides the ManifoldEKF infrastructure (P_, I_, n_).
 *
 * This implementation also features methods for outlier rejection, state
 * augmentation, and buffering IMU measurements.
 */
class VIOFilter : public gtsam::EquivariantFilter<VIOState, VIOSymmetry> {
    using Base = gtsam::EquivariantFilter<VIOState, VIOSymmetry>;

  protected:
    EqFCoordinateSuite const* coordinateSuite_ = &EqFCoordinateSuite_euclid;

    double currentTime_ = -1; ///< The time of the filter states.

    bool initialisedFlag = false; ///< True once the EqF has been initialised from an IMU velocity measurement.
    std::vector<IMUVelocity> velocityBuffer; ///< The IMU velocity measurement buffer

    /** @brief Integrate the EqF dynamics to the given time without correction terms.
     *
     * @param newTime The time to which the EqF states should be integrated.
     * @return True iff the integration could be performed.
     */
    bool integrateUpToTime(const double& newTime);

    /** @brief Add new landmarks to the EqF state from the provided features. */
    void addNewLandmarks(const VisionMeasurement& measurement);

    /** @brief Removes all landmarks with id numbers that do not appear in measurementIds */
    void removeOldLandmarks(const std::vector<int>& measurementIds);

    /** @brief Identify landmarks with outlier measurements and remove them. */
    void removeOutliers(VisionMeasurement& measurement);

    /** @brief Compute the median of the depth values of all the landmarks. */
    double getMedianSceneDepth() const;

    // --- Methods absorbed from VIO_eqf ---

    /** @brief Add new landmarks to the internal state */
    void addNewLandmarksInternal(std::vector<Landmark>& newLandmarks, const Eigen::MatrixXd& newLandmarkCov);

    /** @brief Remove a landmark by its index */
    void removeLandmarkByIndex(const int& idx);

    /** @brief Remove a landmark by its id */
    void removeLandmarkById(const int& id);

    /** @brief Remove landmarks with invalid depth values */
    void removeInvalidLandmarks();

    /** @brief Get the marginalised covariance for a landmark */
    Eigen::Matrix3d getLandmarkCovById(const int& id) const;

    /** @brief Get the output covariance for a measurement */
    Eigen::Matrix2d getOutputCovById(const int& id, const Eigen::Vector2d& y, const GIFT::GICameraPtr& camPtr) const;

    /** @brief Helper to remove rows/cols from P_ */
    static void removeRows(Eigen::MatrixXd& mat, int startRow, int numRows);
    static void removeCols(Eigen::MatrixXd& mat, int startCol, int numCols);

  public:
    struct Settings;
    std::unique_ptr<VIOFilter::Settings>
        settings; ///< The filter settings, including noise parameters and discretisation settings.

    VIOFilter();

    /** @brief Create the filter using the given settings. */
    VIOFilter(const VIOFilter::Settings& settings);

    /** @brief Create the filter with given initial condition */
    VIOFilter(const VIOState& xi0, const VIOFilter::Settings& settings, const double& time = 0.0);

    /** @brief Initialise the EqF states using an IMU velocity measurement. */
    void initialiseFromIMUData(const IMUVelocity& imuVelocity);

    /** @brief Reset the EqF using the given state xi. */
    void setState(const VIOState& xi);

    void setLandmarks(const std::vector<Landmark>& cameraLandmarks);

    void augmentLandmarkStates(const std::vector<int>& newIds, const VIOState& providedState);

    //-------------------------
    // EqF internals (public for testing and direct access)
    //-------------------------

    /** @brief Integrate the observer state (group element) */
    void integrateObserverState(const IMUVelocity& imuVelocity, const double& dt, const bool& discreteLift = true);

    /** @brief Fast Riccati propagation (single-step averaged) */
    void integrateRiccatiStateFast(
        const IMUVelocity& imuVelocity, const double& dt,
        const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>& inputGainMatrix,
        const Eigen::MatrixXd& stateGainMatrix);

    /** @brief Accurate Riccati propagation (matrix exponential) */
    void integrateRiccatiStateAccurate(
        const IMUVelocity& imuVelocity, const double& dt,
        const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>& inputGainMatrix,
        const Eigen::MatrixXd& stateGainMatrix);

    /** @brief Discrete Riccati propagation */
    void integrateRiccatiStateDiscrete(
        const IMUVelocity& imuVelocity, const double& dt,
        const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>& inputGainMatrix,
        const Eigen::MatrixXd& stateGainMatrix);

    /** @brief Perform the EqF vision update */
    void performVisionUpdate(
        const VisionMeasurement& measurement, const Eigen::MatrixXd& outputGainMatrix,
        const bool& useEquivariantOutput = true, const bool& discreteCorrection = false);

    //-------------------------
    // Input
    //-------------------------

    /** @brief Process an IMU velocity measurement */
    void processIMUData(const IMUVelocity& imuVelocity);

    /** @brief Process a vision measurement */
    void processVisionData(const VisionMeasurement& measurement);

    //-------------------------
    // Output
    //-------------------------

    /** @brief Get the current filter time. */
    double getTime() const;

    /** @brief Return true once the filter is initialised from an IMU velocity. */
    bool isInitialised() const { return initialisedFlag; };

    /** @brief Provide estimated feature measurements. */
    VisionMeasurement getFeaturePredictions(const GIFT::GICameraPtr& camPtr, const double& stamp = -1);

    /** @brief Provide the current system state estimate. */
    VIOState stateEstimate() const;

    /** @brief Predict state at a future time stamp. */
    VIOState predictState(const double& stamp, const std::vector<IMUVelocity> imuVelocities) const;

    /** @brief Compute the NEES for a given true state. */
    double computeNEES(const VIOState& trueState) const;

    //-------------------------
    // Accessors for downstream (VIOWriter, etc.)
    //-------------------------

    /** @brief Access the reference state xi0 (origin). */
    const VIOState& xi0() const { return xi_ref_; }

    /** @brief Access the group element X. */
    const VIOGroup& X() const { return g_; }

    /** @brief Access the Riccati covariance Sigma. */
    const Eigen::MatrixXd& Sigma() const { return this->P_; }

    /** @brief Access the coordinate suite. */
    const EqFCoordinateSuite* getCoordinateSuite() const { return coordinateSuite_; }

    /** @brief Write the filter states to a file. */
    friend CSVLine& operator<<(CSVLine& line, const VIOFilter& filter);
};

CSVLine& operator<<(CSVLine& line, const VIOFilter& filter);
