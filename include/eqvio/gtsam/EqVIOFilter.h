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
#include <vector>

#include <gtsam/navigation/EquivariantFilter.h>
#include <gtsam_unstable/navigation/EqVIOSymmetry.h>
#include <gtsam_unstable/navigation/VIOEqFMatrices.h>

#include "eqvio/VIOFilter.h"
#include "eqvio/csv/CSVReader.h"
#include "eqvio/mathematical/IMUVelocity.h"
#include "eqvio/mathematical/VIOState.h"
#include "eqvio/mathematical/VisionMeasurement.h"

/** @brief GTSAM-backed EqVIO filter implementation.
 *
 * The external API mirrors VIOFilter to support backend switching in eqvio_opt.
 */
class EqVIOFilter
    : public gtsam::EquivariantFilter<gtsam::eqvio::VIOState,
                                      gtsam::eqvio::VIOSymmetry> {
 public:
  using Base = gtsam::EquivariantFilter<gtsam::eqvio::VIOState,
                                        gtsam::eqvio::VIOSymmetry>;
  using Settings = VIOFilter::Settings;

  struct EqFStateView {
    const gtsam::eqvio::EqFCoordinateSuite* coordinateSuite =
        &gtsam::eqvio::EqFCoordinateSuite_invdepth;
    gtsam::eqvio::VIOState xi0;
    gtsam::eqvio::VIOGroup X = gtsam::eqvio::makeVIOGroupIdentity();
    Eigen::MatrixXd Sigma = Eigen::MatrixXd::Identity(
        gtsam::eqvio::VIOSensorState::CompDim,
        gtsam::eqvio::VIOSensorState::CompDim);
    double currentTime = -1.0;
  };

 protected:
  EqFStateView filterState_;
  bool initialisedFlag_ = false;
  std::vector<IMUVelocity> velocityBuffer_;

  bool integrateUpToTime(const double& newTime);
  void addNewLandmarks(const VisionMeasurement& measurement);
  void removeOldLandmarks(const std::vector<int>& measurementIds);
  void removeOutliers(VisionMeasurement& measurement);
  double getMedianSceneDepth() const;

 public:
  std::unique_ptr<Settings> settings;

  EqVIOFilter();
  explicit EqVIOFilter(const Settings& settings);
  EqVIOFilter(const VIOState& xi0, const Settings& settings,
              const double& time = 0.0);

  void initialiseFromIMUData(const IMUVelocity& imuVelocity);
  void setState(const VIOState& xi);
  void setLandmarks(const std::vector<Landmark>& cameraLandmarks);
  void augmentLandmarkStates(const std::vector<int>& newIds,
                             const VIOState& providedState);

  void processIMUData(const IMUVelocity& imuVelocity);
  void processVisionData(const VisionMeasurement& measurement);

  double getTime() const;
  bool isInitialised() const { return initialisedFlag_; };

  VisionMeasurement getFeaturePredictions(const GIFT::GICameraPtr& camPtr,
                                          const double& stamp = -1);
  VIOState stateEstimate() const;

  const EqFStateView& viewEqFState() const;

  friend CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter);

 private:
  static gtsam::eqvio::CoordinateChoice toGtsamCoordinateChoice(
      const CoordinateChoice& coordinateChoice);
  static gtsam::Rot3 rotationFromTwoVectors(const gtsam::Vector3& from,
                                            const gtsam::Vector3& to);

  void syncBase(bool resetReference);
  gtsam::eqvio::VIOState stateEstimateGtsam() const;
  gtsam::eqvio::VIOState predictStateGtsam(
      const double& stamp, const std::vector<IMUVelocity>& velocityBuffer) const;

  void integrateObserverState(const gtsam::eqvio::IMUInput& imuVelocity,
                              const double& dt, bool discreteLift);
  void predict(const gtsam::eqvio::IMUInput& imuVelocity, const double& dt,
               bool discreteLift);
  void predictWithJacobian(const gtsam::eqvio::IMUInput& imuVelocity,
                           const double& dt, bool discreteLift,
                           const Eigen::MatrixXd& A,
                           const Eigen::MatrixXd& Qc);
  void update(const gtsam::eqvio::VisionMeasurement& measurement,
              const std::shared_ptr<const gtsam::eqvio::VIOCameraModel>& camera,
              const Eigen::MatrixXd& outputGainMatrix,
              bool useEquivariantOutput, bool discreteCorrection);
  void integrateRiccatiStateFast(
      const gtsam::eqvio::IMUInput& imuVelocity, const double& dt,
      const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
          inputGainMatrix,
      const Eigen::MatrixXd& stateGainMatrix);
  void integrateRiccatiStateAccurate(
      const gtsam::eqvio::IMUInput& imuVelocity, const double& dt,
      const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
          inputGainMatrix,
      const Eigen::MatrixXd& stateGainMatrix);
  void integrateRiccatiStateDiscrete(
      const gtsam::eqvio::IMUInput& imuVelocity, const double& dt,
      const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
          inputGainMatrix,
      const Eigen::MatrixXd& stateGainMatrix);

  void performVisionUpdate(const gtsam::eqvio::VisionMeasurement& measurement,
                           const std::shared_ptr<const gtsam::eqvio::VIOCameraModel>& camera,
                           const Eigen::MatrixXd& outputGainMatrix,
                           bool useEquivariantOutput, bool discreteCorrection);

  void removeLandmarkByIndex(int idx);
  void removeLandmarkById(int id);
  void removeInvalidLandmarks();
  void addNewLandmarksInternal(
      std::vector<gtsam::eqvio::Landmark>& newLandmarks,
      const Eigen::MatrixXd& newLandmarkCov);

  Eigen::Matrix3d getLandmarkCovById(int id) const;
  Eigen::Matrix2d getOutputCovById(
      int id, const gtsam::Point2& y,
      const std::shared_ptr<const gtsam::eqvio::VIOCameraModel>& camera) const;

  void syncFromBase();
};

CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter);
