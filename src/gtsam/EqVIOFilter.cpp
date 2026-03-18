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

#include "eqvio/gtsam/EqVIOFilter.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

#include "eigen3/unsupported/Eigen/MatrixFunctions"
#include "eqvio/VIOFilter.h"
#include "eqvio/VIOFilterSettings.h"
#include "eqvio/gtsam/GTSAMVIOAdapters.h"

namespace {

void removeRows(Eigen::MatrixXd& mat, int startRow, int numRows) {
  const int rows = mat.rows();
  const int cols = mat.cols();
  assert(startRow + numRows <= rows);
  mat.block(startRow, 0, rows - numRows - startRow, cols) =
      mat.block(startRow + numRows, 0, rows - numRows - startRow, cols);
  mat.conservativeResize(rows - numRows, Eigen::NoChange);
}

void removeCols(Eigen::MatrixXd& mat, int startCol, int numCols) {
  const int rows = mat.rows();
  const int cols = mat.cols();
  assert(startCol + numCols <= cols);
  mat.block(0, startCol, rows, cols - numCols - startCol) =
      mat.block(0, startCol + numCols, rows, cols - numCols - startCol);
  mat.conservativeResize(Eigen::NoChange, cols - numCols);
}

Eigen::MatrixXd defaultCovariance() {
  return Eigen::MatrixXd::Identity(gtsam::eqvio::VIOSensorState::CompDim,
                                   gtsam::eqvio::VIOSensorState::CompDim);
}

gtsam::eqvio::VIOState defaultOrigin() { return gtsam::eqvio::VIOState(); }

gtsam::Vector computeMeasurementResidualVector(
    const gtsam::eqvio::VisionMeasurement& measurement,
    const gtsam::eqvio::VisionMeasurement& prediction, const char* context) {
  try {
    return gtsam::eqvio::measurementDifference(measurement, prediction);
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string(context) + ": " + e.what());
  }
}

bool DebugQScaleEnabled() {
  const char* env = std::getenv("EQVIO_DEBUG_QSCALE");
  return env && env[0] != '\0' && env[0] != '0';
}

double SOT3Scale(const gtsam::eqvio::SOT3& Q) { return std::exp(Q.second); }

void PrintQScaleStats(const gtsam::eqvio::VIOGroup& X, double stamp,
                      const std::string& where) {
  if (!DebugQScaleEnabled()) return;

  if (gtsam::eqvio::N_landmarkCount(X) == 0) {
    std::cerr << "[EqVIOFilter] " << where << " t=" << stamp << " n=0"
              << std::endl;
    return;
  }

  double minA = std::numeric_limits<double>::infinity();
  double maxA = 0.0;
  int minId = -1;
  for (size_t i = 0; i < gtsam::eqvio::N_landmarkCount(X); ++i) {
    const double a = SOT3Scale(gtsam::eqvio::Q_landmarkTransforms(X)[i]);
    if (a < minA) {
      minA = a;
      minId = static_cast<int>(i);
    }
    if (a > maxA) maxA = a;
  }

  std::cerr << "[EqVIOFilter] " << where << " t=" << stamp
            << " n=" << gtsam::eqvio::N_landmarkCount(X)
            << " min_scale=" << minA << " min_id=" << minId
            << " max_scale=" << maxA << std::endl;
}

void ValidateGroupStateAlignment(const gtsam::eqvio::VIOGroup& X,
                                 const gtsam::eqvio::VIOState& xi0,
                                 const char* context) {
  if (gtsam::eqvio::N_landmarkCount(X) != xi0.n()) {
    throw std::invalid_argument(std::string(context) +
                                ": X and xi0 landmark counts differ");
  }
}

void ValidateMeasurementAlignment(const gtsam::eqvio::VIOGroup& X,
                                  const gtsam::eqvio::VisionMeasurement& y,
                                  const char* context) {
  (void)X;
  (void)y;
  (void)context;
}

}  // namespace

EqVIOFilter::EqVIOFilter()
    : Base(defaultOrigin(), defaultCovariance(),
           gtsam::eqvio::makeVIOGroupIdentity()) {}

EqVIOFilter::EqVIOFilter(const Settings& settings)
    : Base(defaultOrigin(), defaultCovariance(),
           gtsam::eqvio::makeVIOGroupIdentity()) {
  this->settings = std::make_unique<Settings>(settings);

  if (this->settings->coordinateChoice != CoordinateChoice::InvDepth) {
    throw std::runtime_error(
        "EqVIOFilter currently supports only InvDepth coordinates.");
  }

  filterState_.coordinateSuite = gtsam::eqvio::getCoordinates(
      toGtsamCoordinateChoice(this->settings->coordinateChoice));
  filterState_.xi0.sensor.inputBias = gtsam::eqvio::VIOBias::Identity();
  filterState_.xi0.sensor.pose = gtsam::Pose3::Identity();
  filterState_.xi0.sensor.velocity.setZero();
  filterState_.xi0.sensor.cameraOffset =
      eqvio_gtsam::LieppToPose3(settings.cameraOffset);
  filterState_.Sigma = this->settings->constructInitialStateCovariance();
  filterState_.X = gtsam::eqvio::makeVIOGroupIdentity();
  filterState_.currentTime = -1.0;
  syncBase(true);
}

EqVIOFilter::EqVIOFilter(const VIOState& xi0, const Settings& settings,
                         const double& time)
    : Base(defaultOrigin(), defaultCovariance(),
           gtsam::eqvio::makeVIOGroupIdentity()) {
  this->settings = std::make_unique<Settings>(settings);

  if (this->settings->coordinateChoice != CoordinateChoice::InvDepth) {
    throw std::runtime_error(
        "EqVIOFilter currently supports only InvDepth coordinates.");
  }

  filterState_.coordinateSuite = gtsam::eqvio::getCoordinates(
      toGtsamCoordinateChoice(this->settings->coordinateChoice));
  filterState_.xi0 = eqvio_gtsam::ToGtsam(xi0);
  filterState_.X = gtsam::eqvio::makeVIOGroupIdentity(filterState_.xi0.n());
  filterState_.Sigma =
      this->settings->constructInitialStateCovariance(xi0.cameraLandmarks.size());
  filterState_.currentTime = time;
  initialisedFlag_ = true;
  syncBase(true);
}

gtsam::eqvio::CoordinateChoice EqVIOFilter::toGtsamCoordinateChoice(
    const CoordinateChoice& coordinateChoice) {
  if (coordinateChoice == CoordinateChoice::Euclidean) {
    return gtsam::eqvio::CoordinateChoice::Euclidean;
  }
  if (coordinateChoice == CoordinateChoice::InvDepth) {
    return gtsam::eqvio::CoordinateChoice::InvDepth;
  }
  throw std::runtime_error("EqVIOFilter does not support Normal coordinates.");
}

gtsam::Rot3 EqVIOFilter::rotationFromTwoVectors(const gtsam::Vector3& from,
                                                const gtsam::Vector3& to) {
  gtsam::Quaternion q;
  q.setFromTwoVectors(from, to);
  return gtsam::Rot3(q);
}

void EqVIOFilter::syncBase(bool resetReference) {
  if (resetReference) {
    resetReferenceAndGroup(filterState_.xi0, filterState_.Sigma, filterState_.X);
    return;
  }
  if (referenceState().n() != gtsam::eqvio::N_landmarkCount(filterState_.X)) {
    throw std::invalid_argument(
        "EqVIOFilter::syncBase(false): referenceState.n()=" +
        std::to_string(referenceState().n()) + ", X.n()=" +
        std::to_string(gtsam::eqvio::N_landmarkCount(filterState_.X)) +
        ", xi0.n()=" + std::to_string(filterState_.xi0.n()));
  }
  setGroupEstimateAndSyncState(filterState_.X);
  setErrorCovariance(filterState_.Sigma);
}

gtsam::eqvio::VIOState EqVIOFilter::stateEstimateGtsam() const {
  ValidateGroupStateAlignment(filterState_.X, filterState_.xi0,
                              "EqVIOFilter::stateEstimateGtsam");
  return gtsam::eqvio::stateGroupAction(filterState_.X, filterState_.xi0);
}

VIOState EqVIOFilter::stateEstimate() const {
  return eqvio_gtsam::ToEqvio(stateEstimateGtsam());
}

const EqVIOFilter::EqFStateView& EqVIOFilter::viewEqFState() const {
  return filterState_;
}

void EqVIOFilter::processIMUData(const IMUVelocity& imuVelocity) {
  if (!initialisedFlag_) {
    initialiseFromIMUData(imuVelocity);
  }
  velocityBuffer_.push_back(imuVelocity);
}

void EqVIOFilter::initialiseFromIMUData(const IMUVelocity& imuVelocity) {
  filterState_.xi0.sensor.inputBias = gtsam::eqvio::VIOBias::Identity();
  filterState_.xi0.sensor.pose = gtsam::Pose3::Identity();
  filterState_.xi0.sensor.velocity.setZero();
  initialisedFlag_ = true;

  const gtsam::Vector3 approxGravity = imuVelocity.acc.normalized();
  const gtsam::Rot3 R0 =
      rotationFromTwoVectors(approxGravity, gtsam::Vector3::UnitZ());
  filterState_.xi0.sensor.pose = gtsam::Pose3(R0, gtsam::Point3::Zero());
  filterState_.currentTime = imuVelocity.stamp;
  syncBase(true);
}

void EqVIOFilter::setState(const VIOState& xi) {
  filterState_.xi0 = eqvio_gtsam::ToGtsam(xi);
  filterState_.X = gtsam::eqvio::makeVIOGroupIdentity(filterState_.xi0.n());

  const int N = static_cast<int>(xi.cameraLandmarks.size());
  filterState_.Sigma = Eigen::MatrixXd::Identity(
      gtsam::eqvio::VIOSensorState::CompDim + 3 * N,
      gtsam::eqvio::VIOSensorState::CompDim + 3 * N);
  filterState_
      .Sigma.block<gtsam::eqvio::VIOSensorState::CompDim,
                   gtsam::eqvio::VIOSensorState::CompDim>(0, 0) =
      settings->constructInitialStateCovariance();
  filterState_.Sigma.block(gtsam::eqvio::VIOSensorState::CompDim,
                           gtsam::eqvio::VIOSensorState::CompDim, 3 * N,
                           3 * N) *= settings->initialPointVariance;

  initialisedFlag_ = true;
  syncBase(true);
}

void EqVIOFilter::setLandmarks(const std::vector<Landmark>& cameraLandmarks) {
  Eigen::MatrixXd fullSigma0 =
      settings->constructInitialStateCovariance(cameraLandmarks.size());
  filterState_.Sigma.block(gtsam::eqvio::VIOSensorState::CompDim,
                           gtsam::eqvio::VIOSensorState::CompDim,
                           cameraLandmarks.size() * 3,
                           cameraLandmarks.size() * 3) =
      fullSigma0.block(gtsam::eqvio::VIOSensorState::CompDim,
                       gtsam::eqvio::VIOSensorState::CompDim,
                       cameraLandmarks.size() * 3,
                       cameraLandmarks.size() * 3);

  filterState_.xi0.cameraLandmarks.resize(cameraLandmarks.size());
  for (size_t i = 0; i < cameraLandmarks.size(); ++i) {
    filterState_.xi0.cameraLandmarks[i].p = cameraLandmarks[i].p;
    filterState_.xi0.cameraLandmarks[i].id = cameraLandmarks[i].id;
  }

  std::vector<gtsam::eqvio::SOT3> Q(
      cameraLandmarks.size(), gtsam::eqvio::SOT3::Identity());
  filterState_.X = gtsam::eqvio::makeVIOGroup(
      gtsam::eqvio::A_sensorKinematics(filterState_.X),
      gtsam::eqvio::Beta_biasOffset(filterState_.X),
      gtsam::eqvio::B_cameraExtrinsics(filterState_.X),
      gtsam::eqvio::VIOLandmarkGroup(Q));
  syncBase(true);
}

void EqVIOFilter::augmentLandmarkStates(const std::vector<int>& newIds,
                                        const VIOState& providedState) {
  removeOldLandmarks(newIds);

  std::vector<gtsam::eqvio::Landmark> newLandmarks;
  const gtsam::eqvio::VIOState providedStateG = eqvio_gtsam::ToGtsam(providedState);
  const std::vector<int> existingIds = filterState_.xi0.ids();
  for (const int& id : newIds) {
    const auto it = std::find(existingIds.begin(), existingIds.end(), id);
    if (it != existingIds.end()) continue;

    const auto it2 = std::find_if(
        providedStateG.cameraLandmarks.begin(), providedStateG.cameraLandmarks.end(),
        [&id](const auto& lm) { return lm.id == id; });
    if (it2 != providedStateG.cameraLandmarks.end()) {
      newLandmarks.push_back(*it2);
    }
  }

  const Eigen::MatrixXd newLandmarksCov =
      Eigen::MatrixXd::Identity(3 * newLandmarks.size(), 3 * newLandmarks.size()) *
      settings->initialPointVariance;
  addNewLandmarksInternal(newLandmarks, newLandmarksCov);
}

void EqVIOFilter::integrateObserverState(const gtsam::eqvio::IMUInput& imuVelocity,
                                         const double& dt, bool discreteLift) {
  predict(imuVelocity, dt, discreteLift);
}

void EqVIOFilter::predict(const gtsam::eqvio::IMUInput& imuVelocity,
                          const double& dt, bool discreteLift) {
  const Eigen::MatrixXd A =
      Eigen::MatrixXd::Zero(filterState_.xi0.dim(), filterState_.xi0.dim());
  const Eigen::MatrixXd Qc =
      Eigen::MatrixXd::Zero(filterState_.xi0.dim(), filterState_.xi0.dim());
  predictWithJacobian(imuVelocity, dt, discreteLift, A, Qc);
}

void EqVIOFilter::predictWithJacobian(const gtsam::eqvio::IMUInput& imuVelocity,
                                      const double& dt, bool discreteLift,
                                      const Eigen::MatrixXd& A,
                                      const Eigen::MatrixXd& Qc) {
  auto liftFunctor =
      [imuVelocity, dt, discreteLift](const gtsam::eqvio::VIOState& xi) -> gtsam::Vector {
    if (discreteLift) {
      return (gtsam::eqvio::VIOGroup::Logmap(
                  gtsam::eqvio::liftVelocityDiscrete(xi, imuVelocity, dt)) /
              dt)
          .eval();
    }
    return gtsam::eqvio::liftVelocity(xi, imuVelocity);
  };

  Base::template predictWithJacobian<1>(liftFunctor, A, Qc, dt);
  syncFromBase();
}

void EqVIOFilter::update(
    const gtsam::eqvio::VisionMeasurement& measurement,
    const std::shared_ptr<const gtsam::eqvio::VIOCameraModel>& camera,
    const Eigen::MatrixXd& outputGainMatrix, bool useEquivariantOutput,
    bool discreteCorrection) {
  const gtsam::eqvio::VisionMeasurement estimatedMeasurement =
      gtsam::eqvio::measureSystemState(stateEstimateGtsam(), camera);
  const gtsam::Vector yTilde = computeMeasurementResidualVector(
      measurement, estimatedMeasurement, "EqVIOFilter::update");
  const Eigen::MatrixXd Ct = filterState_.coordinateSuite->outputMatrixC(
      filterState_.xi0, filterState_.X, measurement, camera, useEquivariantOutput);
  const Eigen::MatrixXd SInv =
      (Ct * filterState_.Sigma * Ct.transpose() + outputGainMatrix).inverse();
  const Eigen::MatrixXd K = filterState_.Sigma * Ct.transpose() * SInv;
  const Eigen::VectorXd Gamma = K * yTilde;

  if (DebugQScaleEnabled()) {
    std::cerr << "[EqVIOFilter] update_stats t=" << filterState_.currentTime
              << " meas_n=" << measurement.size()
              << " ||yTilde||=" << yTilde.norm()
              << " ||Gamma||=" << Gamma.norm()
              << " max|Gamma|=" << Gamma.cwiseAbs().maxCoeff() << std::endl;
  }

  gtsam::eqvio::VIOGroup delta;
  if (discreteCorrection) {
    delta = filterState_.coordinateSuite->liftInnovationDiscrete(
        Gamma, filterState_.xi0);
  } else {
    const gtsam::Vector liftedInnovation =
        filterState_.coordinateSuite->liftInnovation(Gamma, filterState_.xi0);
    delta = gtsam::eqvio::VIOGroup::Expmap(liftedInnovation);
  }

  setGroupEstimateAndSyncState(delta * filterState_.X);
  setErrorCovariance(filterState_.Sigma - K * Ct * filterState_.Sigma);
  syncFromBase();
}

void EqVIOFilter::integrateRiccatiStateFast(
    const gtsam::eqvio::IMUInput& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
        inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {
  const Eigen::MatrixXd A0t = filterState_.coordinateSuite->stateMatrixA(
      filterState_.X, filterState_.xi0, imuVelocity);
  const Eigen::MatrixXd Bt =
      filterState_.coordinateSuite->inputMatrixB(filterState_.X, filterState_.xi0);
  const Eigen::MatrixXd A0tExp = Eigen::MatrixXd::Identity(
                                     filterState_.xi0.dim(), filterState_.xi0.dim()) +
                                 dt * A0t;
  filterState_.Sigma = A0tExp * filterState_.Sigma * A0tExp.transpose() +
                       dt * (Bt * inputGainMatrix * Bt.transpose() + stateGainMatrix);
}

void EqVIOFilter::integrateRiccatiStateAccurate(
    const gtsam::eqvio::IMUInput& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
        inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {
  const Eigen::MatrixXd A0t = filterState_.coordinateSuite->stateMatrixA(
      filterState_.X, filterState_.xi0, imuVelocity);
  const Eigen::MatrixXd Bt =
      filterState_.coordinateSuite->inputMatrixB(filterState_.X, filterState_.xi0);

  Eigen::MatrixXd AB =
      Eigen::MatrixXd::Zero(A0t.cols() + Bt.cols(), A0t.cols() + Bt.cols());
  AB.block(0, 0, A0t.rows(), A0t.cols()) = A0t;
  AB.block(0, A0t.rows(), Bt.rows(), Bt.cols()) = Bt;
  const Eigen::MatrixXd ABExp = (dt * AB).exp();
  const Eigen::MatrixXd A0tExp = ABExp.block(0, 0, A0t.rows(), A0t.cols());
  const Eigen::MatrixXd BtExp = ABExp.block(0, A0t.rows(), Bt.rows(), Bt.cols());
  filterState_.Sigma = A0tExp * filterState_.Sigma * A0tExp.transpose() +
                       BtExp * (inputGainMatrix / dt) * BtExp.transpose() +
                       dt * stateGainMatrix;
}

void EqVIOFilter::integrateRiccatiStateDiscrete(
    const gtsam::eqvio::IMUInput& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
        inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {
  const Eigen::MatrixXd Bt =
      filterState_.coordinateSuite->inputMatrixB(filterState_.X, filterState_.xi0);
  const Eigen::MatrixXd A0tDiscrete = filterState_.coordinateSuite->stateMatrixADiscrete(
      filterState_.X, filterState_.xi0, imuVelocity, dt);
  filterState_.Sigma =
      A0tDiscrete * filterState_.Sigma * A0tDiscrete.transpose() +
      dt * (Bt * inputGainMatrix * Bt.transpose() + stateGainMatrix);
}

bool EqVIOFilter::integrateUpToTime(const double& newTime) {
  if (newTime <= filterState_.currentTime || filterState_.currentTime < 0 ||
      velocityBuffer_.empty()) {
    return false;
  }

  if (settings->fastRiccati) {
    double accumulatedTime = 0.0;
    IMUVelocity accumulatedVelocity = IMUVelocity::Zero();
    for (size_t i = 0; i < velocityBuffer_.size(); ++i) {
      const double t0 =
          std::max(velocityBuffer_.at(i).stamp, filterState_.currentTime);
      const double t1 = i + 1 < velocityBuffer_.size()
                            ? std::min(velocityBuffer_.at(i + 1).stamp, newTime)
                            : newTime;
      const double dt = std::max(t1 - t0, 0.0);
      accumulatedTime += dt;
      accumulatedVelocity = accumulatedVelocity + velocityBuffer_.at(i) * dt;
    }

    if (accumulatedTime > 0.0) {
      accumulatedVelocity = accumulatedVelocity * (1.0 / accumulatedTime);
      integrateRiccatiStateFast(
          eqvio_gtsam::ToGtsam(accumulatedVelocity), accumulatedTime,
          settings->constructInputGainMatrix(),
          settings->constructStateGainMatrix(filterState_.xi0.n()));
      setErrorCovariance(filterState_.Sigma);
    }
  }

  const auto inputGain = settings->constructInputGainMatrix();
  for (size_t i = 0; i < velocityBuffer_.size(); ++i) {
    const double t0 =
        std::max(velocityBuffer_.at(i).stamp, filterState_.currentTime);
    const double t1 = i + 1 < velocityBuffer_.size()
                          ? std::min(velocityBuffer_.at(i + 1).stamp, newTime)
                          : newTime;
    const double dt = std::max(t1 - t0, 0.0);
    if (dt <= 0.0) continue;

    const gtsam::eqvio::IMUInput imuVelocity =
        eqvio_gtsam::ToGtsam(velocityBuffer_.at(i));

    if (settings->fastRiccati) {
      integrateObserverState(imuVelocity, dt, settings->useDiscreteVelocityLift);
      continue;
    }

    const Eigen::MatrixXd stateGain =
        settings->constructStateGainMatrix(filterState_.xi0.n());
    if (settings->useDiscreteStateMatrix) {
      integrateRiccatiStateDiscrete(imuVelocity, dt, inputGain, stateGain);
    } else {
      integrateRiccatiStateAccurate(imuVelocity, dt, inputGain, stateGain);
    }
    setErrorCovariance(filterState_.Sigma);
    integrateObserverState(imuVelocity, dt, settings->useDiscreteVelocityLift);
  }

  filterState_.currentTime = newTime;

  auto it = std::find_if(
      velocityBuffer_.begin(), velocityBuffer_.end(),
      [this](const IMUVelocity& imuVel) {
        return imuVel.stamp >= this->filterState_.currentTime;
      });
  if (it != velocityBuffer_.begin()) {
    --it;
    velocityBuffer_.erase(velocityBuffer_.begin(), it);
  }

  syncFromBase();
  return true;
}

void EqVIOFilter::processVisionData(const VisionMeasurement& measurement) {
  const bool integrationFlag = integrateUpToTime(measurement.stamp);
  if (!integrationFlag || !initialisedFlag_) return;

  PrintQScaleStats(filterState_.X, measurement.stamp, "before_preprocess");

  if (settings->removeLostLandmarks) {
    removeOldLandmarks(measurement.getIds());
  }

  VisionMeasurement matchedMeasurement = measurement;
  removeOutliers(matchedMeasurement);
  addNewLandmarks(matchedMeasurement);

  if (matchedMeasurement.camCoordinates.empty()) {
    syncBase(false);
    return;
  }

  const auto cameraModel =
      std::make_shared<eqvio_gtsam::GiftCameraAdapter>(matchedMeasurement.cameraPtr);
  const gtsam::eqvio::VisionMeasurement measurementG =
      eqvio_gtsam::ToGtsam(matchedMeasurement);

  performVisionUpdate(
      measurementG, cameraModel,
      settings->constructOutputGainMatrix(matchedMeasurement.camCoordinates.size()),
      settings->useEquivariantOutput, settings->useDiscreteInnovationLift);

  PrintQScaleStats(filterState_.X, measurement.stamp, "after_update");
  removeInvalidLandmarks();
  PrintQScaleStats(filterState_.X, measurement.stamp, "after_remove_invalid");
  syncBase(false);

  assert(!filterState_.Sigma.hasNaN());
}

void EqVIOFilter::performVisionUpdate(
    const gtsam::eqvio::VisionMeasurement& measurement,
    const std::shared_ptr<const gtsam::eqvio::VIOCameraModel>& camera,
    const Eigen::MatrixXd& outputGainMatrix, bool useEquivariantOutput,
    bool discreteCorrection) {
  (void)discreteCorrection;
  if (measurement.empty()) return;
  ValidateGroupStateAlignment(filterState_.X, filterState_.xi0,
                              "EqVIOFilter::performVisionUpdate");
  ValidateMeasurementAlignment(filterState_.X, measurement,
                               "EqVIOFilter::performVisionUpdate");
  update(measurement, camera, outputGainMatrix, useEquivariantOutput,
         discreteCorrection);
}

VisionMeasurement EqVIOFilter::getFeaturePredictions(const GIFT::GICameraPtr& camPtr,
                                                     const double& stamp) {
  if (!settings->useFeaturePredictions) return VisionMeasurement();
  const auto cameraModel = std::make_shared<eqvio_gtsam::GiftCameraAdapter>(camPtr);
  const gtsam::eqvio::VIOState predictedState = predictStateGtsam(stamp, velocityBuffer_);
  const gtsam::eqvio::VisionMeasurement pred =
      gtsam::eqvio::measureSystemState(predictedState, cameraModel);

  VisionMeasurement out = eqvio_gtsam::ToEqvio(pred);
  out.cameraPtr = camPtr;
  return out;
}

gtsam::eqvio::VIOState EqVIOFilter::predictStateGtsam(
    const double& stamp, const std::vector<IMUVelocity>& velocityBuffer) const {
  gtsam::eqvio::VIOState statePrediction = stateEstimateGtsam();
  const double predictStamp = (stamp < 0) ? filterState_.currentTime : stamp;
  assert(predictStamp >= filterState_.currentTime);

  for (size_t i = 0; i < velocityBuffer.size(); ++i) {
    const double t0 = std::max(velocityBuffer.at(i).stamp, filterState_.currentTime);
    const double t1 = i + 1 < velocityBuffer.size()
                          ? std::min(velocityBuffer.at(i + 1).stamp, predictStamp)
                          : predictStamp;
    const double dt = std::max(t1 - t0, 0.0);
    if (dt <= 0.0) continue;
    statePrediction = gtsam::eqvio::integrateSystemFunction(
        statePrediction, eqvio_gtsam::ToGtsam(velocityBuffer.at(i)), dt);
  }

  return statePrediction;
}

double EqVIOFilter::getTime() const { return filterState_.currentTime; }

void EqVIOFilter::addNewLandmarks(const VisionMeasurement& measurement) {
  std::vector<gtsam::eqvio::Landmark> newLandmarks;
  const std::vector<int> existingIds = filterState_.xi0.ids();
  for (const auto& [id, coord] : measurement.camCoordinates) {
    if (std::find(existingIds.begin(), existingIds.end(), id) !=
        existingIds.end()) {
      continue;
    }
    const gtsam::Vector3 bearing = measurement.cameraPtr->undistortPoint(coord);
    newLandmarks.push_back(gtsam::eqvio::Landmark{bearing, id});
  }

  if (newLandmarks.empty()) return;

  const double initialDepth =
      settings->useMedianDepth ? getMedianSceneDepth() : settings->initialSceneDepth;
  for (gtsam::eqvio::Landmark& lm : newLandmarks) lm.p *= initialDepth;

  const Eigen::MatrixXd newLandmarksCov = Eigen::MatrixXd::Identity(
      3 * newLandmarks.size(), 3 * newLandmarks.size()) *
      settings->initialPointVariance;
  addNewLandmarksInternal(newLandmarks, newLandmarksCov);
}

void EqVIOFilter::addNewLandmarksInternal(
    std::vector<gtsam::eqvio::Landmark>& newLandmarks,
    const Eigen::MatrixXd& newLandmarkCov) {
  if (newLandmarks.empty()) return;

  filterState_.xi0.cameraLandmarks.insert(filterState_.xi0.cameraLandmarks.end(),
                                          newLandmarks.begin(),
                                          newLandmarks.end());

  std::vector<gtsam::eqvio::SOT3> q;
  q.reserve(gtsam::eqvio::N_landmarkCount(filterState_.X) + newLandmarks.size());
  for (size_t i = 0; i < gtsam::eqvio::N_landmarkCount(filterState_.X); ++i) {
    q.push_back(gtsam::eqvio::Q_landmarkTransforms(filterState_.X)[i]);
  }
  for (size_t i = 0; i < newLandmarks.size(); ++i) {
    q.push_back(gtsam::eqvio::SOT3::Identity());
  }

  filterState_.X = gtsam::eqvio::makeVIOGroup(
      gtsam::eqvio::A_sensorKinematics(filterState_.X),
      gtsam::eqvio::Beta_biasOffset(filterState_.X),
      gtsam::eqvio::B_cameraExtrinsics(filterState_.X),
      gtsam::eqvio::VIOLandmarkGroup(q));

  const int oldSize = filterState_.Sigma.rows();
  const int newN = static_cast<int>(newLandmarks.size());
  filterState_.Sigma.conservativeResize(oldSize + 3 * newN, oldSize + 3 * newN);
  filterState_.Sigma.block(oldSize, 0, 3 * newN, oldSize).setZero();
  filterState_.Sigma.block(0, oldSize, oldSize, 3 * newN).setZero();
  filterState_.Sigma.block(oldSize, oldSize, 3 * newN, 3 * newN) =
      newLandmarkCov;

  syncBase(true);
}

void EqVIOFilter::removeOldLandmarks(const std::vector<int>& measurementIds) {
  const std::vector<int> existingIds = filterState_.xi0.ids();
  std::vector<int> lostIndices(existingIds.size());
  std::iota(lostIndices.begin(), lostIndices.end(), 0);
  if (lostIndices.empty()) return;

  const auto lostIndicesEnd = std::remove_if(
      lostIndices.begin(), lostIndices.end(), [&](const int& lidx) {
        const int oldId = existingIds[static_cast<size_t>(lidx)];
        return std::any_of(measurementIds.begin(), measurementIds.end(),
                           [&oldId](const int& measId) { return measId == oldId; });
      });
  lostIndices.erase(lostIndicesEnd, lostIndices.end());

  if (lostIndices.empty()) return;

  std::reverse(lostIndices.begin(), lostIndices.end());
  for (const int idx : lostIndices) {
    removeLandmarkByIndex(idx);
  }
}

void EqVIOFilter::removeLandmarkByIndex(int idx) {
  filterState_.xi0.cameraLandmarks.erase(filterState_.xi0.cameraLandmarks.begin() + idx);

  std::vector<gtsam::eqvio::SOT3> q;
  q.reserve(gtsam::eqvio::N_landmarkCount(filterState_.X) - 1);
  for (size_t i = 0; i < gtsam::eqvio::N_landmarkCount(filterState_.X); ++i) {
    if (static_cast<int>(i) == idx) continue;
    q.push_back(gtsam::eqvio::Q_landmarkTransforms(filterState_.X)[i]);
  }

  filterState_.X = gtsam::eqvio::makeVIOGroup(
      gtsam::eqvio::A_sensorKinematics(filterState_.X),
      gtsam::eqvio::Beta_biasOffset(filterState_.X),
      gtsam::eqvio::B_cameraExtrinsics(filterState_.X),
      gtsam::eqvio::VIOLandmarkGroup(q));

  removeRows(filterState_.Sigma, gtsam::eqvio::VIOSensorState::CompDim + 3 * idx,
             3);
  removeCols(filterState_.Sigma, gtsam::eqvio::VIOSensorState::CompDim + 3 * idx,
             3);

  syncBase(true);
}

void EqVIOFilter::removeLandmarkById(int id) {
  const auto it = std::find_if(
      filterState_.xi0.cameraLandmarks.begin(), filterState_.xi0.cameraLandmarks.end(),
      [&id](const gtsam::eqvio::Landmark& lm) { return lm.id == id; });
  assert(it != filterState_.xi0.cameraLandmarks.end());
  removeLandmarkByIndex(static_cast<int>(
      std::distance(filterState_.xi0.cameraLandmarks.begin(), it)));
}

Eigen::Matrix3d EqVIOFilter::getLandmarkCovById(int id) const {
  const auto it = std::find_if(
      filterState_.xi0.cameraLandmarks.begin(), filterState_.xi0.cameraLandmarks.end(),
      [&id](const gtsam::eqvio::Landmark& lm) { return lm.id == id; });
  assert(it != filterState_.xi0.cameraLandmarks.end());
  const int i = static_cast<int>(
      std::distance(filterState_.xi0.cameraLandmarks.begin(), it));
  return filterState_.Sigma.block<3, 3>(gtsam::eqvio::VIOSensorState::CompDim + 3 * i,
                                        gtsam::eqvio::VIOSensorState::CompDim + 3 * i);
}

Eigen::Matrix2d EqVIOFilter::getOutputCovById(
    int id, [[maybe_unused]] const gtsam::Point2& y,
    const std::shared_ptr<const gtsam::eqvio::VIOCameraModel>& camera) const {
  const Eigen::Matrix3d lmCov = getLandmarkCovById(id);
  const auto it = std::find_if(
      filterState_.xi0.cameraLandmarks.begin(), filterState_.xi0.cameraLandmarks.end(),
      [&id](const gtsam::eqvio::Landmark& lm) { return lm.id == id; });
  assert(it != filterState_.xi0.cameraLandmarks.end());

  const size_t i = static_cast<size_t>(
      std::distance(filterState_.xi0.cameraLandmarks.begin(), it));
  const gtsam::eqvio::SOT3& Q_i = gtsam::eqvio::Q_landmarkTransforms(filterState_.X)[i];

  const gtsam::Matrix23 C0i =
      filterState_.coordinateSuite->outputMatrixCi(it->p, Q_i, camera);
  return C0i * lmCov * C0i.transpose();
}

void EqVIOFilter::removeInvalidLandmarks() {
  std::set<int> invalidIds;
  for (size_t i = 0; i < gtsam::eqvio::N_landmarkCount(filterState_.X); ++i) {
    const double a = SOT3Scale(gtsam::eqvio::Q_landmarkTransforms(filterState_.X)[i]);
    if (a <= 1e-8 || a > 1e8) {
      invalidIds.insert(filterState_.xi0.cameraLandmarks[i].id);
    }
  }
  for (const int id : invalidIds) {
    removeLandmarkById(id);
  }
}

void EqVIOFilter::removeOutliers(VisionMeasurement& measurement) {
  const size_t maxOutliers = static_cast<size_t>(
      (1.0 - settings->featureRetention) * measurement.camCoordinates.size());
  if (!measurement.cameraPtr) return;

  const auto cameraModel =
      std::make_shared<eqvio_gtsam::GiftCameraAdapter>(measurement.cameraPtr);
  const gtsam::eqvio::VisionMeasurement measurementG = eqvio_gtsam::ToGtsam(measurement);
  const gtsam::eqvio::VisionMeasurement yHat =
      gtsam::eqvio::measureSystemState(stateEstimateGtsam(), cameraModel);

  std::vector<int> proposedOutliers;
  std::map<int, double> absoluteOutliers;
  for (const auto& [lmId, yHatI] : yHat) {
    if (measurementG.count(lmId) == 0) continue;
    const double errAbs = (measurementG.at(lmId) - yHatI).norm();
    if (errAbs > settings->outlierThresholdAbs) {
      absoluteOutliers[lmId] = errAbs;
      proposedOutliers.push_back(lmId);
    }
  }

  std::map<int, double> probabilisticOutliers;
  for (const auto& [lmId, yI] : measurementG) {
    if (absoluteOutliers.count(lmId)) continue;
    const auto itHat = yHat.find(lmId);
    if (itHat == yHat.end()) continue;
    const gtsam::Point2 yTildeI = yI - itHat->second;

    const Eigen::Matrix2d outputCov =
        getOutputCovById(lmId, measurementG.at(lmId), cameraModel);
    const double errProb = yTildeI.transpose() * outputCov.inverse() * yTildeI;
    if (errProb > settings->outlierThresholdProb) {
      probabilisticOutliers[lmId] = errProb;
      proposedOutliers.push_back(lmId);
    }
  }

  std::sort(proposedOutliers.begin(), proposedOutliers.end(),
            [&absoluteOutliers, &probabilisticOutliers](int lmId1, int lmId2) {
              if (absoluteOutliers.count(lmId1)) {
                if (absoluteOutliers.count(lmId2)) {
                  return absoluteOutliers.at(lmId1) <
                         absoluteOutliers.at(lmId2);
                }
                return false;
              }
              if (absoluteOutliers.count(lmId2)) return true;
              return probabilisticOutliers.at(lmId1) <
                     probabilisticOutliers.at(lmId2);
            });
  std::reverse(proposedOutliers.begin(), proposedOutliers.end());
  if (proposedOutliers.size() > maxOutliers) {
    proposedOutliers.erase(proposedOutliers.begin() + maxOutliers,
                           proposedOutliers.end());
  }

  for (const int lmId : proposedOutliers) {
    removeLandmarkById(lmId);
    measurement.camCoordinates.erase(lmId);
  }
}

double EqVIOFilter::getMedianSceneDepth() const {
  const std::vector<Landmark> landmarks = stateEstimate().cameraLandmarks;
  std::vector<double> depthsSquared(landmarks.size());
  std::transform(landmarks.begin(), landmarks.end(), depthsSquared.begin(),
                 [](const Landmark& lm) { return lm.p.squaredNorm(); });
  const auto midway = depthsSquared.begin() + depthsSquared.size() / 2;
  std::nth_element(depthsSquared.begin(), midway, depthsSquared.end());

  double medianDepth = settings->initialSceneDepth;
  if (midway != depthsSquared.end()) {
    medianDepth = std::pow(*midway, 0.5);
  }
  return medianDepth;
}

CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter) {
  const VIOState xi0 = eqvio_gtsam::ToEqvio(filter.filterState_.xi0);
  const VIOGroup X = eqvio_gtsam::ToEqvio(filter.filterState_.X);
  return line << xi0 << X << filter.filterState_.Sigma;
}

void EqVIOFilter::syncFromBase() {
  filterState_.X = groupEstimate();
  filterState_.Sigma = errorCovariance();
}
