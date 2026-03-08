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
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <set>
#include <string>
#include <stdexcept>
#include <limits>
#include <iostream>

#include "eigen3/unsupported/Eigen/MatrixFunctions"
#include "eqvio/gtsam/GTSAMVIOAdapters.h"
#include "eqvio/VIOFilter.h"
#include "eqvio/VIOFilterSettings.h"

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
  return Eigen::MatrixXd::Identity(gtsam::VIOSensorState::CompDim,
                                   gtsam::VIOSensorState::CompDim);
}

gtsam::VIOState defaultOrigin() { return gtsam::VIOState(); }

gtsam::Vector ComputeMeasurementResidualVector(
    const gtsam::VisionMeasurement& measurement,
    const gtsam::VisionMeasurement& prediction, const char* context) {
  gtsam::Vector residual = gtsam::Vector::Zero(measurement.dim());
  int i = 0;
  for (const auto& [id, y] : measurement.camCoordinates) {
    const auto it = prediction.camCoordinates.find(id);
    if (it == prediction.camCoordinates.end()) {
      throw std::invalid_argument(std::string(context) +
                                  ": prediction missing measurement id " +
                                  std::to_string(id));
    }
    residual.segment<2>(2 * i) = y - it->second;
    ++i;
  }
  return residual;
}

bool DebugQScaleEnabled() {
  const char* env = std::getenv("EQVIO_DEBUG_QSCALE");
  return env && env[0] != '\0' && env[0] != '0';
}

void PrintQScaleStats(const gtsam::VIOGroup& X, double stamp,
                      const std::string& where) {
  if (!DebugQScaleEnabled()) return;

  if (X.n() == 0) {
    std::cerr << "[EqVIOFilter] " << where << " t=" << stamp
              << " n=0" << std::endl;
    return;
  }

  double minA = std::numeric_limits<double>::infinity();
  double maxA = 0.0;
  int minId = -1;
  for (size_t i = 0; i < X.n(); ++i) {
    const double a = X.Q()[i].scalar();
    if (a < minA) {
      minA = a;
      minId = X.ids().empty() ? static_cast<int>(i) : X.ids()[i];
    }
    if (a > maxA) maxA = a;
  }

  std::cerr << "[EqVIOFilter] " << where << " t=" << stamp << " n=" << X.n()
            << " min_scale=" << minA << " min_id=" << minId
            << " max_scale=" << maxA << std::endl;
}

void ValidateGroupStateAlignment(const gtsam::VIOGroup& X,
                                 const gtsam::VIOState& xi0,
                                 const char* context) {
  if (X.n() != xi0.n()) {
    throw std::invalid_argument(std::string(context) +
                                ": X and xi0 landmark counts differ");
  }

  if (X.ids().empty()) return;
  for (size_t i = 0; i < X.n(); ++i) {
    if (X.ids()[i] != xi0.cameraLandmarks[i].id) {
      throw std::invalid_argument(std::string(context) +
                                  ": X ids and xi0 ids are not aligned");
    }
  }
}

void ValidateMeasurementAlignment(const gtsam::VIOGroup& X,
                                  const gtsam::VisionMeasurement& y,
                                  const char* context) {
  if (X.ids().empty()) return;
  if (X.n() != y.n()) {
    throw std::invalid_argument(std::string(context) +
                                ": measurement and state landmark counts differ");
  }
  for (const int id : X.ids()) {
    if (y.camCoordinates.count(id) == 0) {
      throw std::invalid_argument(std::string(context) +
                                  ": measurement missing state landmark id " +
                                  std::to_string(id));
    }
  }
}

}  // namespace

EqVIOFilter::EqVIOFilter()
    : Base(defaultOrigin(), defaultCovariance(), gtsam::VIOGroup::Identity()) {}

EqVIOFilter::EqVIOFilter(const Settings& settings)
    : Base(defaultOrigin(), defaultCovariance(), gtsam::VIOGroup::Identity()) {
  this->settings = std::make_unique<Settings>(settings);

  if (this->settings->coordinateChoice != CoordinateChoice::InvDepth) {
    throw std::runtime_error(
        "EqVIOFilter currently supports only InvDepth coordinates.");
  }

  filterState_.coordinateSuite =
      gtsam::getCoordinates(toGtsamCoordinateChoice(this->settings->coordinateChoice));
  filterState_.xi0.sensor.inputBias.setZero();
  filterState_.xi0.sensor.pose = gtsam::Pose3::Identity();
  filterState_.xi0.sensor.velocity.setZero();
  filterState_.xi0.sensor.cameraOffset =
      eqvio_gtsam::LieppToPose3(settings.cameraOffset);
  filterState_.Sigma = this->settings->constructInitialStateCovariance();
  filterState_.X = gtsam::VIOGroup::Identity();
  filterState_.currentTime = -1.0;
  syncBase(true);
}

EqVIOFilter::EqVIOFilter(const VIOState& xi0, const Settings& settings,
                         const double& time)
    : Base(defaultOrigin(), defaultCovariance(), gtsam::VIOGroup::Identity()) {
  this->settings = std::make_unique<Settings>(settings);

  if (this->settings->coordinateChoice != CoordinateChoice::InvDepth) {
    throw std::runtime_error(
        "EqVIOFilter currently supports only InvDepth coordinates.");
  }

  filterState_.coordinateSuite =
      gtsam::getCoordinates(toGtsamCoordinateChoice(this->settings->coordinateChoice));
  filterState_.xi0 = eqvio_gtsam::ToGtsam(xi0);
  filterState_.X = gtsam::VIOGroup::Identity(filterState_.xi0.ids());
  filterState_.Sigma = this->settings->constructInitialStateCovariance(xi0.cameraLandmarks.size());
  filterState_.currentTime = time;
  initialisedFlag_ = true;
  syncBase(true);
}

gtsam::CoordinateChoice EqVIOFilter::toGtsamCoordinateChoice(
    const CoordinateChoice& coordinateChoice) {
  if (coordinateChoice == CoordinateChoice::Euclidean) {
    return gtsam::CoordinateChoice::Euclidean;
  }
  if (coordinateChoice == CoordinateChoice::InvDepth) {
    return gtsam::CoordinateChoice::InvDepth;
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
  if (referenceState().n() != filterState_.X.n()) {
    throw std::invalid_argument(
        "EqVIOFilter::syncBase(false): referenceState.n()=" +
        std::to_string(referenceState().n()) +
        ", X.n()=" + std::to_string(filterState_.X.n()) +
        ", xi0.n()=" + std::to_string(filterState_.xi0.n()));
  }
  setGroupEstimateAndSyncState(filterState_.X);
  setErrorCovariance(filterState_.Sigma);
}

gtsam::VIOState EqVIOFilter::stateEstimateGtsam() const {
  ValidateGroupStateAlignment(filterState_.X, filterState_.xi0,
                              "EqVIOFilter::stateEstimateGtsam");
  return gtsam::stateGroupAction(filterState_.X, filterState_.xi0);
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
  filterState_.xi0.sensor.inputBias.setZero();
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
  filterState_.X = gtsam::VIOGroup::Identity(filterState_.xi0.ids());

  const int N = static_cast<int>(xi.cameraLandmarks.size());
  filterState_.Sigma = Eigen::MatrixXd::Identity(
      gtsam::VIOSensorState::CompDim + 3 * N, gtsam::VIOSensorState::CompDim + 3 * N);
  filterState_.Sigma.block<gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim>(0, 0) =
      settings->constructInitialStateCovariance();
  filterState_.Sigma.block(gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim,
                           3 * N, 3 * N) *= settings->initialPointVariance;

  initialisedFlag_ = true;
  syncBase(true);
}

void EqVIOFilter::setLandmarks(const std::vector<Landmark>& cameraLandmarks) {
  Eigen::MatrixXd fullSigma0 =
      settings->constructInitialStateCovariance(cameraLandmarks.size());
  filterState_.Sigma.block(
      gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim,
      cameraLandmarks.size() * 3, cameraLandmarks.size() * 3) =
      fullSigma0.block(
          gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim,
          cameraLandmarks.size() * 3, cameraLandmarks.size() * 3);

  filterState_.xi0.cameraLandmarks.resize(cameraLandmarks.size());
  for (size_t i = 0; i < cameraLandmarks.size(); ++i) {
    filterState_.xi0.cameraLandmarks[i].p = cameraLandmarks[i].p;
    filterState_.xi0.cameraLandmarks[i].id = cameraLandmarks[i].id;
  }

  std::vector<gtsam::SOT3> Q(cameraLandmarks.size(), gtsam::SOT3::Identity());
  std::vector<int> ids;
  ids.reserve(cameraLandmarks.size());
  for (const Landmark& lm : cameraLandmarks) ids.push_back(lm.id);

  filterState_.X = gtsam::VIOGroup(filterState_.X.A(), filterState_.X.beta(),
                                   filterState_.X.B(),
                                   gtsam::VIOGroup::LandmarkGroup(Q), ids);
  syncBase(true);
}

void EqVIOFilter::augmentLandmarkStates(const std::vector<int>& newIds,
                                        const VIOState& providedState) {
  removeOldLandmarks(newIds);

  std::vector<gtsam::Landmark> newLandmarks;
  const gtsam::VIOState providedStateG = eqvio_gtsam::ToGtsam(providedState);
  for (const int& id : newIds) {
    const auto it =
        std::find(filterState_.X.ids().begin(), filterState_.X.ids().end(), id);
    if (it != filterState_.X.ids().end()) continue;

    const auto it2 = std::find_if(
        providedStateG.cameraLandmarks.begin(), providedStateG.cameraLandmarks.end(),
        [&id](const auto& lm) { return lm.id == id; });
    if (it2 != providedStateG.cameraLandmarks.end()) {
      newLandmarks.push_back(*it2);
    }
  }

  const Eigen::MatrixXd newLandmarksCov = Eigen::MatrixXd::Identity(
      3 * newLandmarks.size(), 3 * newLandmarks.size()) *
      settings->initialPointVariance;
  addNewLandmarksInternal(newLandmarks, newLandmarksCov);
}

void EqVIOFilter::integrateObserverState(const gtsam::IMUVelocity& imuVelocity,
                                         const double& dt, bool discreteLift) {
  predict(imuVelocity, dt, discreteLift);
}

void EqVIOFilter::predict(const gtsam::IMUVelocity& imuVelocity,
                          const double& dt, bool discreteLift) {
  const Eigen::MatrixXd A =
      Eigen::MatrixXd::Zero(filterState_.xi0.dim(), filterState_.xi0.dim());
  const Eigen::MatrixXd Qc =
      Eigen::MatrixXd::Zero(filterState_.xi0.dim(), filterState_.xi0.dim());
  predictWithJacobian(imuVelocity, dt, discreteLift, A, Qc);
}

void EqVIOFilter::predictWithJacobian(const gtsam::IMUVelocity& imuVelocity,
                                      const double& dt, bool discreteLift,
                                      const Eigen::MatrixXd& A,
                                      const Eigen::MatrixXd& Qc) {
  auto liftFunctor = [imuVelocity, dt,
                      discreteLift](const gtsam::VIOState& xi) -> gtsam::Vector {
    if (discreteLift) {
      return (gtsam::VIOGroup::Logmap(
                  gtsam::liftVelocityDiscrete(xi, imuVelocity, dt)) /
              dt)
          .eval();
    }
    return gtsam::liftVelocity(xi, imuVelocity);
  };

  Base::template predictWithJacobian<1>(liftFunctor, A, Qc, dt);
  syncFromBase();
}

void EqVIOFilter::update(const gtsam::VisionMeasurement& measurement,
                         const Eigen::MatrixXd& outputGainMatrix,
                         bool useEquivariantOutput, bool discreteCorrection) {
  const gtsam::VisionMeasurement estimatedMeasurement =
      gtsam::measureSystemState(stateEstimateGtsam(), measurement.camera);
  const gtsam::Vector yTilde = ComputeMeasurementResidualVector(
      measurement, estimatedMeasurement, "EqVIOFilter::update");
  const Eigen::MatrixXd Ct = filterState_.coordinateSuite->outputMatrixC(
      filterState_.xi0, filterState_.X, measurement, useEquivariantOutput);
  const Eigen::MatrixXd SInv =
      (Ct * filterState_.Sigma * Ct.transpose() + outputGainMatrix).inverse();
  const Eigen::MatrixXd K = filterState_.Sigma * Ct.transpose() * SInv;
  const Eigen::VectorXd Gamma = K * yTilde;

  if (DebugQScaleEnabled()) {
    std::cerr << "[EqVIOFilter] update_stats t=" << measurement.stamp
              << " meas_n=" << measurement.n()
              << " ||yTilde||=" << yTilde.norm()
              << " ||Gamma||=" << Gamma.norm()
              << " max|Gamma|=" << Gamma.cwiseAbs().maxCoeff() << std::endl;
  }

  gtsam::VIOGroup delta;
  if (discreteCorrection) {
    delta = filterState_.coordinateSuite->liftInnovationDiscrete(
        Gamma, filterState_.xi0);
  } else {
    const gtsam::Vector liftedInnovation =
        filterState_.coordinateSuite->liftInnovation(Gamma, filterState_.xi0);
    delta = gtsam::VIOGroup::Expmap(liftedInnovation);
  }

  setGroupEstimateAndSyncState(delta * filterState_.X);
  setErrorCovariance(filterState_.Sigma - K * Ct * filterState_.Sigma);
  syncFromBase();
}

void EqVIOFilter::integrateRiccatiStateFast(
    const gtsam::IMUVelocity& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
        inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {
  const Eigen::MatrixXd A0t =
      filterState_.coordinateSuite->stateMatrixA(filterState_.X, filterState_.xi0, imuVelocity);
  const Eigen::MatrixXd Bt =
      filterState_.coordinateSuite->inputMatrixB(filterState_.X, filterState_.xi0);
  const Eigen::MatrixXd A0tExp =
      Eigen::MatrixXd::Identity(filterState_.xi0.dim(), filterState_.xi0.dim()) + dt * A0t;
  filterState_.Sigma =
      A0tExp * filterState_.Sigma * A0tExp.transpose() +
      dt * (Bt * inputGainMatrix * Bt.transpose() + stateGainMatrix);
}

void EqVIOFilter::integrateRiccatiStateAccurate(
    const gtsam::IMUVelocity& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
        inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {
  const Eigen::MatrixXd A0t =
      filterState_.coordinateSuite->stateMatrixA(filterState_.X, filterState_.xi0, imuVelocity);
  const Eigen::MatrixXd Bt =
      filterState_.coordinateSuite->inputMatrixB(filterState_.X, filterState_.xi0);

  Eigen::MatrixXd AB = Eigen::MatrixXd::Zero(A0t.cols() + Bt.cols(), A0t.cols() + Bt.cols());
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
    const gtsam::IMUVelocity& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>&
        inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {
  const Eigen::MatrixXd Bt =
      filterState_.coordinateSuite->inputMatrixB(filterState_.X, filterState_.xi0);
  const Eigen::MatrixXd A0tDiscrete =
      filterState_.coordinateSuite->stateMatrixADiscrete(
          filterState_.X, filterState_.xi0, imuVelocity, dt);
  filterState_.Sigma = A0tDiscrete * filterState_.Sigma * A0tDiscrete.transpose() +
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
      const double t0 = std::max(velocityBuffer_.at(i).stamp, filterState_.currentTime);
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

  for (size_t i = 0; i < velocityBuffer_.size(); ++i) {
    const double t0 = std::max(velocityBuffer_.at(i).stamp, filterState_.currentTime);
    const double t1 = i + 1 < velocityBuffer_.size()
                          ? std::min(velocityBuffer_.at(i + 1).stamp, newTime)
                          : newTime;
    const double dt = std::max(t1 - t0, 0.0);
    if (dt <= 0.0) continue;

    const gtsam::IMUVelocity imuVelocity = eqvio_gtsam::ToGtsam(velocityBuffer_.at(i));

    if (settings->fastRiccati) {
      integrateObserverState(imuVelocity, dt, settings->useDiscreteVelocityLift);
      continue;
    }

    const Eigen::MatrixXd A =
        settings->useDiscreteStateMatrix
            ? (filterState_.coordinateSuite->stateMatrixADiscrete(
                   filterState_.X, filterState_.xi0, imuVelocity, dt) -
               Eigen::MatrixXd::Identity(filterState_.xi0.dim(),
                                         filterState_.xi0.dim())) /
                  dt
            : filterState_.coordinateSuite->stateMatrixA(filterState_.X,
                                                         filterState_.xi0,
                                                         imuVelocity);
    const Eigen::MatrixXd Bt = filterState_.coordinateSuite->inputMatrixB(
        filterState_.X, filterState_.xi0);
    const Eigen::MatrixXd Qc =
        Bt * settings->constructInputGainMatrix() * Bt.transpose() +
        settings->constructStateGainMatrix(filterState_.xi0.n());

    predictWithJacobian(imuVelocity, dt, settings->useDiscreteVelocityLift, A,
                        Qc);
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

  const auto cameraModel = std::make_shared<eqvio_gtsam::GiftCameraAdapter>(
      matchedMeasurement.cameraPtr);
  const gtsam::VisionMeasurement measurementG =
      eqvio_gtsam::ToGtsam(matchedMeasurement, cameraModel);

  performVisionUpdate(
      measurementG,
      settings->constructOutputGainMatrix(matchedMeasurement.camCoordinates.size()),
      settings->useEquivariantOutput, settings->useDiscreteInnovationLift);

  PrintQScaleStats(filterState_.X, measurement.stamp, "after_update");
  removeInvalidLandmarks();
  PrintQScaleStats(filterState_.X, measurement.stamp, "after_remove_invalid");
  syncBase(false);

  assert(!filterState_.Sigma.hasNaN());
}

void EqVIOFilter::performVisionUpdate(
    const gtsam::VisionMeasurement& measurement,
    const Eigen::MatrixXd& outputGainMatrix, bool useEquivariantOutput,
    bool discreteCorrection) {
  (void)discreteCorrection;
  if (measurement.camCoordinates.empty()) return;
  ValidateGroupStateAlignment(filterState_.X, filterState_.xi0,
                              "EqVIOFilter::performVisionUpdate");
  ValidateMeasurementAlignment(filterState_.X, measurement,
                               "EqVIOFilter::performVisionUpdate");
  update(measurement, outputGainMatrix, useEquivariantOutput,
         discreteCorrection);
}

VisionMeasurement EqVIOFilter::getFeaturePredictions(const GIFT::GICameraPtr& camPtr,
                                                     const double& stamp) {
  if (!settings->useFeaturePredictions) return VisionMeasurement();
  const auto cameraModel = std::make_shared<eqvio_gtsam::GiftCameraAdapter>(camPtr);
  const gtsam::VIOState predictedState =
      predictStateGtsam(stamp, velocityBuffer_);
  const gtsam::VisionMeasurement pred =
      gtsam::measureSystemState(predictedState, cameraModel);

  VisionMeasurement out = eqvio_gtsam::ToEqvio(pred);
  out.cameraPtr = camPtr;
  return out;
}

gtsam::VIOState EqVIOFilter::predictStateGtsam(
    const double& stamp, const std::vector<IMUVelocity>& velocityBuffer) const {
  gtsam::VIOState statePrediction = stateEstimateGtsam();
  const double predictStamp = (stamp < 0) ? filterState_.currentTime : stamp;
  assert(predictStamp >= filterState_.currentTime);

  for (size_t i = 0; i < velocityBuffer.size(); ++i) {
    const double t0 = std::max(velocityBuffer.at(i).stamp, filterState_.currentTime);
    const double t1 = i + 1 < velocityBuffer.size()
                          ? std::min(velocityBuffer.at(i + 1).stamp, predictStamp)
                          : predictStamp;
    const double dt = std::max(t1 - t0, 0.0);
    if (dt <= 0.0) continue;
    statePrediction = gtsam::integrateSystemFunction(
        statePrediction, eqvio_gtsam::ToGtsam(velocityBuffer.at(i)), dt);
  }

  return statePrediction;
}

double EqVIOFilter::getTime() const { return filterState_.currentTime; }

void EqVIOFilter::addNewLandmarks(const VisionMeasurement& measurement) {
  std::vector<gtsam::Landmark> newLandmarks;
  const std::vector<int>& existingIds = filterState_.X.ids();
  for (const auto& [id, coord] : measurement.camCoordinates) {
    if (std::find(existingIds.begin(), existingIds.end(), id) != existingIds.end()) {
      continue;
    }
    const gtsam::Vector3 bearing = measurement.cameraPtr->undistortPoint(coord);
    newLandmarks.push_back(gtsam::Landmark{bearing, id});
  }

  if (newLandmarks.empty()) return;

  const double initialDepth =
      settings->useMedianDepth ? getMedianSceneDepth() : settings->initialSceneDepth;
  for (gtsam::Landmark& lm : newLandmarks) lm.p *= initialDepth;

  const Eigen::MatrixXd newLandmarksCov =
      Eigen::MatrixXd::Identity(3 * newLandmarks.size(), 3 * newLandmarks.size()) *
      settings->initialPointVariance;
  addNewLandmarksInternal(newLandmarks, newLandmarksCov);
}

void EqVIOFilter::addNewLandmarksInternal(
    std::vector<gtsam::Landmark>& newLandmarks, const Eigen::MatrixXd& newLandmarkCov) {
  if (newLandmarks.empty()) return;

  filterState_.xi0.cameraLandmarks.insert(
      filterState_.xi0.cameraLandmarks.end(), newLandmarks.begin(), newLandmarks.end());

  std::vector<int> ids = filterState_.X.ids();
  std::vector<gtsam::SOT3> q;
  q.reserve(filterState_.X.n() + newLandmarks.size());
  for (size_t i = 0; i < filterState_.X.n(); ++i) q.push_back(filterState_.X.Q()[i]);

  for (const gtsam::Landmark& lm : newLandmarks) {
    ids.push_back(lm.id);
    q.push_back(gtsam::SOT3::Identity());
  }

  filterState_.X = gtsam::VIOGroup(
      filterState_.X.A(), filterState_.X.beta(), filterState_.X.B(),
      gtsam::VIOGroup::LandmarkGroup(q), ids);

  const int oldSize = filterState_.Sigma.rows();
  const int newN = static_cast<int>(newLandmarks.size());
  filterState_.Sigma.conservativeResize(oldSize + 3 * newN, oldSize + 3 * newN);
  filterState_.Sigma.block(oldSize, 0, 3 * newN, oldSize).setZero();
  filterState_.Sigma.block(0, oldSize, oldSize, 3 * newN).setZero();
  filterState_.Sigma.block(oldSize, oldSize, 3 * newN, 3 * newN) = newLandmarkCov;

  syncBase(true);
}

void EqVIOFilter::removeOldLandmarks(const std::vector<int>& measurementIds) {
  std::vector<int> lostIndices(filterState_.X.ids().size());
  std::iota(lostIndices.begin(), lostIndices.end(), 0);
  if (lostIndices.empty()) return;

  const auto lostIndicesEnd = std::remove_if(
      lostIndices.begin(), lostIndices.end(), [&](const int& lidx) {
        const int oldId = filterState_.X.ids()[static_cast<size_t>(lidx)];
        return std::any_of(
            measurementIds.begin(), measurementIds.end(),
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

  std::vector<int> ids;
  std::vector<gtsam::SOT3> q;
  ids.reserve(filterState_.X.n() - 1);
  q.reserve(filterState_.X.n() - 1);
  for (size_t i = 0; i < filterState_.X.n(); ++i) {
    if (static_cast<int>(i) == idx) continue;
    ids.push_back(filterState_.X.ids()[i]);
    q.push_back(filterState_.X.Q()[i]);
  }

  filterState_.X = gtsam::VIOGroup(
      filterState_.X.A(), filterState_.X.beta(), filterState_.X.B(),
      gtsam::VIOGroup::LandmarkGroup(q), ids);

  removeRows(filterState_.Sigma, gtsam::VIOSensorState::CompDim + 3 * idx, 3);
  removeCols(filterState_.Sigma, gtsam::VIOSensorState::CompDim + 3 * idx, 3);

  syncBase(true);
}

void EqVIOFilter::removeLandmarkById(int id) {
  const auto it = std::find_if(
      filterState_.xi0.cameraLandmarks.begin(), filterState_.xi0.cameraLandmarks.end(),
      [&id](const gtsam::Landmark& lm) { return lm.id == id; });
  assert(it != filterState_.xi0.cameraLandmarks.end());
  removeLandmarkByIndex(static_cast<int>(std::distance(filterState_.xi0.cameraLandmarks.begin(), it)));
}

Eigen::Matrix3d EqVIOFilter::getLandmarkCovById(int id) const {
  const auto it = std::find_if(
      filterState_.xi0.cameraLandmarks.begin(), filterState_.xi0.cameraLandmarks.end(),
      [&id](const gtsam::Landmark& lm) { return lm.id == id; });
  assert(it != filterState_.xi0.cameraLandmarks.end());
  const int i = static_cast<int>(std::distance(filterState_.xi0.cameraLandmarks.begin(), it));
  return filterState_.Sigma.block<3, 3>(gtsam::VIOSensorState::CompDim + 3 * i,
                                        gtsam::VIOSensorState::CompDim + 3 * i);
}

Eigen::Matrix2d EqVIOFilter::getOutputCovById(
    int id, [[maybe_unused]] const gtsam::Point2& y,
    const std::shared_ptr<const gtsam::VIOCameraModel>& camera) const {
  const Eigen::Matrix3d lmCov = getLandmarkCovById(id);
  const auto it = std::find_if(
      filterState_.xi0.cameraLandmarks.begin(), filterState_.xi0.cameraLandmarks.end(),
      [&id](const gtsam::Landmark& lm) { return lm.id == id; });
  assert(it != filterState_.xi0.cameraLandmarks.end());

  const auto itX = std::find(filterState_.X.ids().begin(), filterState_.X.ids().end(), id);
  assert(itX != filterState_.X.ids().end());
  const gtsam::SOT3& Q_i = filterState_.X.Q()[std::distance(filterState_.X.ids().begin(), itX)];

  const gtsam::Matrix23 C0i =
      filterState_.coordinateSuite->outputMatrixCi(it->p, Q_i, camera);
  return C0i * lmCov * C0i.transpose();
}

void EqVIOFilter::removeInvalidLandmarks() {
  std::set<int> invalidIds;
  for (size_t i = 0; i < filterState_.X.n(); ++i) {
    const double a = filterState_.X.Q()[i].scalar();
    if (a <= 1e-8 || a > 1e8) invalidIds.insert(filterState_.X.ids()[i]);
  }
  for (const int id : invalidIds) {
    removeLandmarkById(id);
  }
}

void EqVIOFilter::removeOutliers(VisionMeasurement& measurement) {
  const size_t maxOutliers =
      static_cast<size_t>((1.0 - settings->featureRetention) * measurement.camCoordinates.size());
  if (!measurement.cameraPtr) return;

  const auto cameraModel =
      std::make_shared<eqvio_gtsam::GiftCameraAdapter>(measurement.cameraPtr);
  const gtsam::VisionMeasurement measurementG =
      eqvio_gtsam::ToGtsam(measurement, cameraModel);
  const gtsam::VisionMeasurement yHat =
      gtsam::measureSystemState(stateEstimateGtsam(), cameraModel);

  std::vector<int> proposedOutliers;
  std::map<int, double> absoluteOutliers;
  for (const auto& [lmId, yHatI] : yHat.camCoordinates) {
    if (measurementG.camCoordinates.count(lmId) == 0) continue;
    const double errAbs = (measurementG.camCoordinates.at(lmId) - yHatI).norm();
    if (errAbs > settings->outlierThresholdAbs) {
      absoluteOutliers[lmId] = errAbs;
      proposedOutliers.push_back(lmId);
    }
  }

  std::map<int, double> probabilisticOutliers;
  for (const auto& [lmId, yI] : measurementG.camCoordinates) {
    if (absoluteOutliers.count(lmId)) {
      continue;
    }
    const auto itHat = yHat.camCoordinates.find(lmId);
    if (itHat == yHat.camCoordinates.end()) continue;
    const gtsam::Point2 yTildeI = yI - itHat->second;

    const Eigen::Matrix2d outputCov = getOutputCovById(
        lmId, measurementG.camCoordinates.at(lmId), cameraModel);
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
                  return absoluteOutliers.at(lmId1) < absoluteOutliers.at(lmId2);
                }
                return false;
              }
              if (absoluteOutliers.count(lmId2)) return true;
              return probabilisticOutliers.at(lmId1) < probabilisticOutliers.at(lmId2);
            });
  std::reverse(proposedOutliers.begin(), proposedOutliers.end());
  if (proposedOutliers.size() > maxOutliers) {
    proposedOutliers.erase(proposedOutliers.begin() + maxOutliers, proposedOutliers.end());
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
