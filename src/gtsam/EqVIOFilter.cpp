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
#include <stdexcept>

#include "eqvio/gtsam/GTSAMVIOAdapters.h"

EqVIOFilter::EqVIOFilter()
    : EqVIOFilter([] {
        Settings s;
        s.coordinateChoice = CoordinateChoice::InvDepth;
        s.filterBackend = FilterBackend::Gtsam;
        return s;
      }()) {}

EqVIOFilter::EqVIOFilter(const Settings& settingsIn)
    : settings(std::make_unique<Settings>(settingsIn)),
      backend_(toGtsamParams(settingsIn)) {
  if (settings->coordinateChoice != CoordinateChoice::InvDepth) {
    throw std::runtime_error(
        "EqVIOFilter currently supports only InvDepth coordinates.");
  }

  gtsam::eqvio::VIOState xi0;
  xi0.sensor.inputBias = gtsam::eqvio::VIOBias::Identity();
  xi0.sensor.pose = gtsam::Pose3::Identity();
  xi0.sensor.velocity.setZero();
  xi0.sensor.cameraOffset = eqvio_gtsam::LieppToPose3(settings->cameraOffset);
  backend_.setReferenceState(xi0, settings->constructInitialStateCovariance());
}

EqVIOFilter::EqVIOFilter(const VIOState& xi0, const Settings& settingsIn,
                         const double& time)
    : settings(std::make_unique<Settings>(settingsIn)),
      backend_(eqvio_gtsam::ToGtsam(xi0),
               settingsIn.constructInitialStateCovariance(
                   xi0.cameraLandmarks.size()),
               toGtsamParams(settingsIn), time) {
  if (settings->coordinateChoice != CoordinateChoice::InvDepth) {
    throw std::runtime_error(
        "EqVIOFilter currently supports only InvDepth coordinates.");
  }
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

gtsam::eqvio::EqVIOFilterParams EqVIOFilter::toGtsamParams(
    const Settings& settings) {
  gtsam::eqvio::EqVIOFilterParams params;
  params.coordinateChoice = toGtsamCoordinateChoice(settings.coordinateChoice);
  params.fastRiccati = settings.fastRiccati;
  params.useDiscreteStateMatrix = settings.useDiscreteStateMatrix;
  params.useDiscreteVelocityLift = settings.useDiscreteVelocityLift;
  params.useDiscreteInnovationLift = settings.useDiscreteInnovationLift;
  params.useEquivariantOutput = settings.useEquivariantOutput;
  params.removeLostLandmarks = settings.removeLostLandmarks;
  params.removeInvalidLandmarks = true;
  params.useMedianDepth = settings.useMedianDepth;

  params.initialPointDepth = settings.initialSceneDepth;
  params.initialPointVariance = settings.initialPointVariance;
  params.measurementNoiseVariance = settings.measurementNoise * settings.measurementNoise;
  params.outlierThresholdAbs = settings.outlierThresholdAbs;
  params.outlierThresholdProb = settings.outlierThresholdProb;
  params.featureRetention = settings.featureRetention;

  params.biasOmegaProcessVariance = settings.biasOmegaProcessVariance;
  params.biasAccelProcessVariance = settings.biasAccelProcessVariance;
  params.attitudeProcessVariance = settings.attitudeProcessVariance;
  params.positionProcessVariance = settings.positionProcessVariance;
  params.velocityProcessVariance = settings.velocityProcessVariance;
  params.cameraAttitudeProcessVariance = settings.cameraAttitudeProcessVariance;
  params.cameraPositionProcessVariance = settings.cameraPositionProcessVariance;
  params.pointProcessVariance = settings.pointProcessVariance;
  params.inputNoise = settings.constructInputGainMatrix();
  return params;
}

void EqVIOFilter::initialiseFromIMUData(const IMUVelocity& imuVelocity) {
  backend_.initializeFromIMU(eqvio_gtsam::ToGtsam(imuVelocity));
}

void EqVIOFilter::setState(const VIOState& xi) {
  const int N = static_cast<int>(xi.cameraLandmarks.size());
  Eigen::MatrixXd Sigma = Eigen::MatrixXd::Identity(
      gtsam::eqvio::VIOSensorState::CompDim + 3 * N,
      gtsam::eqvio::VIOSensorState::CompDim + 3 * N);
  Sigma.block<gtsam::eqvio::VIOSensorState::CompDim,
              gtsam::eqvio::VIOSensorState::CompDim>(0, 0) =
      settings->constructInitialStateCovariance();
  Sigma.block(gtsam::eqvio::VIOSensorState::CompDim,
              gtsam::eqvio::VIOSensorState::CompDim, 3 * N, 3 * N) *=
      settings->initialPointVariance;

  backend_.setReferenceState(eqvio_gtsam::ToGtsam(xi), Sigma);
  velocityBuffer_.clear();
}

void EqVIOFilter::setLandmarks(const std::vector<Landmark>& cameraLandmarks) {
  VIOState xi = stateEstimate();
  xi.cameraLandmarks = cameraLandmarks;
  setState(xi);
}

void EqVIOFilter::augmentLandmarkStates(const std::vector<int>& newIds,
                                        const VIOState& providedState) {
  VIOState xi = stateEstimate();
  std::vector<Landmark> merged;
  merged.reserve(newIds.size());
  for (const int id : newIds) {
    const auto itCurrent =
        std::find_if(xi.cameraLandmarks.begin(), xi.cameraLandmarks.end(),
                     [id](const Landmark& lm) { return lm.id == id; });
    if (itCurrent != xi.cameraLandmarks.end()) {
      merged.push_back(*itCurrent);
      continue;
    }
    const auto itProvided =
        std::find_if(providedState.cameraLandmarks.begin(),
                     providedState.cameraLandmarks.end(),
                     [id](const Landmark& lm) { return lm.id == id; });
    if (itProvided != providedState.cameraLandmarks.end()) {
      merged.push_back(*itProvided);
    }
  }
  xi.cameraLandmarks = std::move(merged);
  setState(xi);
}

void EqVIOFilter::processIMUData(const IMUVelocity& imuVelocity) {
  backend_.processIMUData(eqvio_gtsam::ToGtsam(imuVelocity));
  velocityBuffer_.push_back(imuVelocity);
}

void EqVIOFilter::processVisionData(const VisionMeasurement& measurement) {
  if (!measurement.cameraPtr) {
    if (measurement.camCoordinates.empty()) {
      return;
    }
    throw std::invalid_argument("EqVIOFilter::processVisionData: null camera");
  }

  const auto cameraModel =
      std::make_shared<eqvio_gtsam::GiftCameraAdapter>(measurement.cameraPtr);
  const gtsam::eqvio::VisionMeasurement measurementG =
      eqvio_gtsam::ToGtsam(measurement);
  const Eigen::MatrixXd R =
      settings->constructOutputGainMatrix(measurement.camCoordinates.size());
  backend_.processVisionData(measurement.stamp, measurementG, cameraModel, R);
  trimVelocityBuffer();
}

double EqVIOFilter::getTime() const { return backend_.currentTime(); }

bool EqVIOFilter::isInitialised() const { return backend_.isInitialized(); }

gtsam::eqvio::VIOState EqVIOFilter::predictStateGtsam(
    const double& stamp, const std::vector<IMUVelocity>& velocityBuffer) const {
  gtsam::eqvio::VIOState statePrediction = backend_.stateEstimate();
  const double predictStamp = (stamp < 0) ? backend_.currentTime() : stamp;
  if (predictStamp < backend_.currentTime()) {
    throw std::invalid_argument(
        "EqVIOFilter::predictStateGtsam: predict stamp before current time");
  }

  for (size_t i = 0; i < velocityBuffer.size(); ++i) {
    const double t0 = std::max(velocityBuffer.at(i).stamp, backend_.currentTime());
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

VisionMeasurement EqVIOFilter::getFeaturePredictions(const GIFT::GICameraPtr& camPtr,
                                                     const double& stamp) {
  if (!settings->useFeaturePredictions || !camPtr) return VisionMeasurement();
  const auto cameraModel = std::make_shared<eqvio_gtsam::GiftCameraAdapter>(camPtr);
  const gtsam::eqvio::VIOState predictedState =
      predictStateGtsam(stamp, velocityBuffer_);
  const gtsam::eqvio::VisionMeasurement pred =
      gtsam::eqvio::measureSystemState(predictedState, cameraModel);

  VisionMeasurement out = eqvio_gtsam::ToEqvio(pred);
  out.cameraPtr = camPtr;
  out.stamp = (stamp < 0) ? getTime() : stamp;
  return out;
}

VIOState EqVIOFilter::stateEstimate() const {
  return eqvio_gtsam::ToEqvio(backend_.stateEstimate());
}

const EqVIOFilter::EqFStateView& EqVIOFilter::viewEqFState() const {
  return backend_.view();
}

void EqVIOFilter::trimVelocityBuffer() {
  const double currentTime = backend_.currentTime();
  auto it = std::find_if(
      velocityBuffer_.begin(), velocityBuffer_.end(),
      [currentTime](const IMUVelocity& imuVel) { return imuVel.stamp >= currentTime; });
  if (it != velocityBuffer_.begin()) {
    --it;
    velocityBuffer_.erase(velocityBuffer_.begin(), it);
  }
}

CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter) {
  const auto& view = filter.viewEqFState();
  const VIOState xi0 = eqvio_gtsam::ToEqvio(view.xi0);
  const VIOGroup X = eqvio_gtsam::ToEqvio(view.X);
  return line << xi0 << X << view.Sigma;
}
