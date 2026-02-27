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

#include <numeric>

#include "eqvio/EqVIOFilter.h"
#include "eqvio/EqVIOFilterSettings.h"
#include "eqvio/LoopTimer.h"
#include "eqvio/mathematical/VisionMeasurement.h"

using namespace Eigen;
using namespace std;

// ============================================================================
// Constructors
// ============================================================================

EqVIOFilter::EqVIOFilter() : gtsam::VIOFilter() {}

EqVIOFilter::EqVIOFilter(const EqVIOFilter::Settings& settings)
    : gtsam::VIOFilter() {
  this->settings = make_unique<EqVIOFilter::Settings>(settings);

  mutableXi0().sensor.inputBias.setZero();
  mutableXi0().sensor.pose = gtsam::Pose3::Identity();
  mutableXi0().sensor.velocity.setZero();
  mutableXi0().sensor.cameraOffset = settings.cameraOffset;

  mutableSigma() = settings.constructInitialStateCovariance();
  this->n_ = mutableSigma().rows();
  this->I_ = MatrixXd::Identity(this->n_, this->n_);

  coordinateSuite_ = gtsam::getCoordinates(settings.coordinateChoice);
}

EqVIOFilter::EqVIOFilter(const gtsam::VIOState& xi0,
                         const EqVIOFilter::Settings& settings,
                         const double& time)
    : gtsam::VIOFilter(xi0,
                       settings.constructInitialStateCovariance(xi0.cameraLandmarks.size()),
                       gtsam::getCoordinates(settings.coordinateChoice)) {
  this->settings = make_unique<EqVIOFilter::Settings>(settings);
  currentTime_ = time;
  initialisedFlag = true;
}

// ============================================================================
// Initialization
// ============================================================================

void EqVIOFilter::processIMUData(const gtsam::IMUVelocity& imuVelocity) {
  if (!initialisedFlag) {
    initialiseFromIMUData(imuVelocity);
  }
  velocityBuffer.emplace_back(imuVelocity);
}

void EqVIOFilter::initialiseFromIMUData(const gtsam::IMUVelocity& imuVelocity) {
  mutableXi0().sensor.inputBias.setZero();
  mutableXi0().sensor.pose = gtsam::Pose3::Identity();
  mutableXi0().sensor.velocity.setZero();
  initialisedFlag = true;

  // Compute the attitude from the gravity vector
  const Vector3d approxGravity = imuVelocity.acc.normalized();
  Quaterniond q;
  q.setFromTwoVectors(approxGravity, Vector3d::Unit(2));
  mutableXi0().sensor.pose = gtsam::Pose3(gtsam::Rot3(q), gtsam::Point3::Zero());
  currentTime_ = imuVelocity.stamp;
}

void EqVIOFilter::setState(const gtsam::VIOState& xi) {
  const int N = xi.cameraLandmarks.size();
  VIOFilter::setState(xi, settings->initialPointVariance);

  mutableSigma().block<gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim>(0, 0) =
      settings->constructInitialStateCovariance();
}

void EqVIOFilter::setLandmarks(const std::vector<gtsam::Landmark>& cameraLandmarks) {
  MatrixXd landmarkCov =
      settings->constructInitialStateCovariance(cameraLandmarks.size())
          .block(gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim,
                 cameraLandmarks.size() * 3, cameraLandmarks.size() * 3);
  VIOFilter::setLandmarks(cameraLandmarks, landmarkCov);
}

void EqVIOFilter::augmentLandmarkStates(const std::vector<int>& newIds,
                                        const gtsam::VIOState& providedState) {
  removeOldLandmarks(newIds);

  std::vector<gtsam::Landmark> newLandmarks;
  for (const int& id : newIds) {
    const auto it = std::find(mutableX().id.begin(), mutableX().id.end(), id);
    if (it != mutableX().id.end()) continue;

    const auto it2 = std::find_if(
        providedState.cameraLandmarks.begin(), providedState.cameraLandmarks.end(),
        [&id](const auto& lm) { return lm.id == id; });
    newLandmarks.emplace_back(*it2);
  }

  const MatrixXd newLandmarksCov =
      MatrixXd::Identity(3 * newLandmarks.size(), 3 * newLandmarks.size()) *
      settings->initialPointVariance;
  VIOFilter::addNewLandmarks(newLandmarks, newLandmarksCov);
}

// ============================================================================
// Integration pipeline
// ============================================================================

bool EqVIOFilter::integrateUpToTime(const double& newTime) {
  if (newTime <= currentTime_ || currentTime_ < 0 || velocityBuffer.empty())
    return false;

  if (settings->fastRiccati) {
    double accumulatedTime = 0;
    gtsam::IMUVelocity accumulatedVelocity = gtsam::IMUVelocity::Zero();
    for (size_t i = 0; i < velocityBuffer.size(); ++i) {
      const double t0 = max(velocityBuffer.at(i).stamp, currentTime_);
      const double t1 =
          i + 1 < velocityBuffer.size() ? min(velocityBuffer.at(i + 1).stamp, newTime) : newTime;
      const double dt = max(t1 - t0, 0.0);
      accumulatedTime += dt;
      accumulatedVelocity = accumulatedVelocity + velocityBuffer.at(i) * dt;
    }
    accumulatedVelocity = accumulatedVelocity * (1.0 / accumulatedTime);

    integrateRiccatiStateFast(
        accumulatedVelocity, accumulatedTime, settings->constructInputGainMatrix(),
        settings->constructStateGainMatrix(xi0().cameraLandmarks.size()));
  }

  for (size_t i = 0; i < velocityBuffer.size(); ++i) {
    const double t0 = max(velocityBuffer.at(i).stamp, currentTime_);
    const double t1 = i + 1 < velocityBuffer.size() ? min(velocityBuffer.at(i + 1).stamp, newTime) : newTime;
    const double dt = max(t1 - t0, 0.0);

    if (!settings->fastRiccati && dt > 0) {
      if (settings->useDiscreteStateMatrix) {
        integrateRiccatiStateDiscrete(
            velocityBuffer.at(i), dt, settings->constructInputGainMatrix(),
            settings->constructStateGainMatrix(xi0().cameraLandmarks.size()));
      } else {
        integrateRiccatiStateAccurate(
            velocityBuffer.at(i), dt, settings->constructInputGainMatrix(),
            settings->constructStateGainMatrix(xi0().cameraLandmarks.size()));
      }
    }

    integrateObserverState(velocityBuffer.at(i), dt, settings->useDiscreteVelocityLift);
  }

  currentTime_ = newTime;

  // Clear velocity buffer from the front
  auto it = find_if(velocityBuffer.begin(), velocityBuffer.end(),
                    [this](const gtsam::IMUVelocity& imuVel) {
                      return imuVel.stamp >= this->currentTime_;
                    });
  if (it != velocityBuffer.begin()) {
    --it;
    velocityBuffer.erase(velocityBuffer.begin(), it);
  }

  return true;
}

void EqVIOFilter::processVisionData(const VisionMeasurement& measurement) {
  loopTimer.startTiming("propagation");
  bool integrationFlag = integrateUpToTime(measurement.stamp);
  if (!integrationFlag || !initialisedFlag) return;
  loopTimer.endTiming("propagation");

  loopTimer.startTiming("preprocessing");
  if (settings->removeLostLandmarks) {
    removeOldLandmarks(measurement.getIds());
  }

  VisionMeasurement matchedMeasurement = measurement;
  removeOutliers(matchedMeasurement);
  addNewLandmarks(matchedMeasurement);
  loopTimer.endTiming("preprocessing");

  if (matchedMeasurement.camCoordinates.empty()) return;

  loopTimer.startTiming("correction");

  // Build the decomposed parameters for the core filter's performVisionUpdate
  const auto camAdapter = makeGTSAMCamera(matchedMeasurement.cameraPtr);
  const VisionMeasurement estimatedMeasurement =
      measureSystemState(stateEstimate(), matchedMeasurement.cameraPtr);
  const VectorXd yTilde = matchedMeasurement - estimatedMeasurement;

  std::vector<int> measurementIds;
  for (const auto& [id, _] : matchedMeasurement.camCoordinates) {
    measurementIds.push_back(id);
  }

  VIOFilter::performVisionUpdate(
      measurementIds, matchedMeasurement.camCoordinates, camAdapter, yTilde,
      settings->constructOutputGainMatrix(matchedMeasurement.camCoordinates.size()),
      settings->useEquivariantOutput, settings->useDiscreteInnovationLift);

  removeInvalidLandmarks();
  loopTimer.endTiming("correction");
}

VisionMeasurement EqVIOFilter::getFeaturePredictions(
    const GIFT::GICameraPtr& camPtr, const double& stamp) {
  if (settings->useFeaturePredictions) {
    return measureSystemState(predictState(stamp), camPtr);
  }
  return VisionMeasurement();
}

gtsam::VIOState EqVIOFilter::predictState(const double& stamp) const {
  return VIOFilter::predictState(stamp, velocityBuffer, currentTime_);
}

CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter) {
  return line << filter.xi0() << filter.X() << filter.Sigma();
}

double EqVIOFilter::getTime() const { return currentTime_; }

void EqVIOFilter::addNewLandmarks(const VisionMeasurement& measurement) {
  std::vector<gtsam::Landmark> newLandmarks;
  for (const pair<const int, Vector2d>& cc : measurement.camCoordinates) {
    const int& ccId = cc.first;
    if (none_of(X().id.begin(), X().id.end(), [&ccId](const int& i) { return i == ccId; })) {
      Vector3d bearing = measurement.cameraPtr->undistortPoint(cc.second);
      newLandmarks.emplace_back(gtsam::Landmark{bearing, ccId});
    }
  }
  if (newLandmarks.empty()) return;

  double initialDepth = settings->useMedianDepth ? getMedianSceneDepth() : settings->initialSceneDepth;
  for_each(newLandmarks.begin(), newLandmarks.end(),
           [&initialDepth](gtsam::Landmark& blm) { blm.p *= initialDepth; });
  const int newN = newLandmarks.size();
  const MatrixXd newLandmarksCov =
      MatrixXd::Identity(3 * newN, 3 * newN) * settings->initialPointVariance;
  VIOFilter::addNewLandmarks(newLandmarks, newLandmarksCov);
}

void EqVIOFilter::removeOldLandmarks(const vector<int>& measurementIds) {
  vector<int> lostIndices(X().id.size());
  iota(lostIndices.begin(), lostIndices.end(), 0);
  if (lostIndices.empty()) return;

  const auto lostIndicesEnd = remove_if(lostIndices.begin(), lostIndices.end(), [&](const int& lidx) {
    const int& oldId = X().id[lidx];
    return any_of(
        measurementIds.begin(), measurementIds.end(), [&oldId](const int& measId) { return measId == oldId; });
  });
  lostIndices.erase(lostIndicesEnd, lostIndices.end());
  if (lostIndices.empty()) return;

  reverse(lostIndices.begin(), lostIndices.end());
  for (const int li : lostIndices) {
    removeLandmarkByIndex(li);
  }
}

void EqVIOFilter::removeOutliers(VisionMeasurement& measurement) {
  const size_t maxOutliers = (1.0 - settings->featureRetention) * measurement.camCoordinates.size();
  const gtsam::VIOState xiHat = stateEstimate();
  const VisionMeasurement yHat = measureSystemState(xiHat, measurement.cameraPtr);
  std::vector<int> proposedOutliers;
  std::map<int, double> absoluteOutliers;
  for (const auto& [lmId, yHat_i] : yHat.camCoordinates) {
    if (measurement.camCoordinates.count(lmId) == 0) continue;
    double bearingErrorAbs = (measurement.camCoordinates.at(lmId) - yHat_i).norm();
    if (bearingErrorAbs > settings->outlierThresholdAbs) {
      absoluteOutliers[lmId] = bearingErrorAbs;
      proposedOutliers.emplace_back(lmId);
    }
  }

  std::map<int, double> probabilisticOutliers;
  const VisionMeasurement measurementResidual = measurement - yHat;
  for (const auto& [lmId, yTilde_i] : measurementResidual.camCoordinates) {
    if (absoluteOutliers.count(lmId) || measurement.camCoordinates.count(lmId) == 0) continue;
    const auto camAdapter = makeGTSAMCamera(measurement.cameraPtr);
    const Matrix2d outputCov =
        VIOFilter::getOutputCovById(lmId, measurement.camCoordinates[lmId], camAdapter);
    double bearingErrorProb = yTilde_i.transpose() * outputCov.inverse() * yTilde_i;
    if (bearingErrorProb > settings->outlierThresholdProb) {
      probabilisticOutliers[lmId] = bearingErrorProb;
      proposedOutliers.emplace_back(lmId);
    }
  }

  sort(proposedOutliers.begin(), proposedOutliers.end(),
       [&absoluteOutliers, &probabilisticOutliers](const int& lmId1, const int& lmId2) {
         if (absoluteOutliers.count(lmId1)) {
           if (absoluteOutliers.count(lmId2)) {
             return absoluteOutliers.at(lmId1) < absoluteOutliers.at(lmId2);
           } else {
             return false;
           }
         } else {
           if (absoluteOutliers.count(lmId2)) {
             return true;
           } else {
             return probabilisticOutliers.at(lmId1) < probabilisticOutliers.at(lmId2);
           }
         }
       });
  reverse(proposedOutliers.begin(), proposedOutliers.end());
  if (proposedOutliers.size() > maxOutliers) {
    proposedOutliers.erase(proposedOutliers.begin() + maxOutliers, proposedOutliers.end());
  }

  for_each(proposedOutliers.begin(), proposedOutliers.end(), [this, &measurement](const int& lmId) {
    removeLandmarkById(lmId);
    measurement.camCoordinates.erase(lmId);
  });
}

double EqVIOFilter::getMedianSceneDepth() const {
  const vector<gtsam::Landmark> landmarks = stateEstimate().cameraLandmarks;
  vector<double> depthsSquared(landmarks.size());
  transform(landmarks.begin(), landmarks.end(), depthsSquared.begin(),
            [](const gtsam::Landmark& blm) { return blm.p.squaredNorm(); });
  const auto midway = depthsSquared.begin() + depthsSquared.size() / 2;
  nth_element(depthsSquared.begin(), midway, depthsSquared.end());
  double medianDepth = settings->initialSceneDepth;
  if (!(midway == depthsSquared.end())) {
    medianDepth = pow(*midway, 0.5);
  }
  return medianDepth;
}

Eigen::Matrix2d EqVIOFilter::getOutputCovById(
    const int& id, const Eigen::Vector2d& y,
    const GIFT::GICameraPtr& camPtr) const {
  return VIOFilter::getOutputCovById(id, y, makeGTSAMCamera(camPtr));
}
