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
#include <string>

#include "eqvio/common/LieYaml.h"
#include "yaml-cpp/yaml.h"

#include "eqvio/EqVIOFilter.h"
#include "eqvio/common/safeConfig.h"

/** @brief Choose coordinates for the EqF based on a YAML node */
static gtsam::CoordinateChoice coordinateSelection(const YAML::Node& ccNode) {
  std::string choice;
  safeConfig(ccNode, "settings:coordinateChoice", choice);

  if (choice == "Euclidean") return gtsam::CoordinateChoice::Euclidean;
  else if (choice == "InvDepth") return gtsam::CoordinateChoice::InvDepth;
  else if (choice == "Normal") return gtsam::CoordinateChoice::Normal;
  else throw std::runtime_error("Invalid coordinate choice. Valid choices are Euclidean, InvDepth, Normal.");
}

struct EqVIOFilter::Settings {
  double biasOmegaProcessVariance = 0.001;
  double biasAccelProcessVariance = 0.001;
  double attitudeProcessVariance = 0.001;
  double positionProcessVariance = 0.001;
  double velocityProcessVariance = 0.001;
  double cameraAttitudeProcessVariance = 0.001;
  double cameraPositionProcessVariance = 0.001;
  double pointProcessVariance = 0.001;

  double velGyrNoise = 1e-4;
  double velAccNoise = 1e-3;
  double velGyrBiasWalk = 1e-5;
  double velAccBiasWalk = 1e-3;

  double measurementNoise = 2.0;
  double outlierThresholdAbs = 1e8;
  double outlierThresholdProb = 1e8;
  double featureRetention = 0.3;

  double initialAttitudeVariance = 1.0e-4;
  double initialPositionVariance = 1.0e-4;
  double initialVelocityVariance = 1.0e-2;
  double initialCameraAttitudeVariance = 1.0e-5;
  double initialCameraPositionVariance = 1.0e-4;
  double initialPointVariance = 1.0;
  double initialPointDepthVariance = -1.0;
  double initialBiasOmegaVariance = 0.1;
  double initialBiasAccelVariance = 0.1;
  double initialSceneDepth = 1.0;

  bool useDiscreteInnovationLift = true;
  bool useDiscreteVelocityLift = true;
  bool useDiscreteStateMatrix = false;
  bool fastRiccati = false;
  bool useMedianDepth = true;
  bool useFeaturePredictions = false;
  bool useEquivariantOutput = true;
  bool removeLostLandmarks = true;
  gtsam::CoordinateChoice coordinateChoice = gtsam::CoordinateChoice::Euclidean;
  gtsam::Pose3 cameraOffset = gtsam::Pose3::Identity();

  Settings() = default;

  Settings(const YAML::Node& configNode);

  Eigen::MatrixXd constructInitialStateCovariance(const size_t& numLandmarks = 0) const;
  Eigen::MatrixXd constructStateGainMatrix(const size_t& numLandmarks) const;
  Eigen::Matrix<double, gtsam::IMUVelocity::CompDim, gtsam::IMUVelocity::CompDim>
      constructInputGainMatrix() const;
  Eigen::MatrixXd constructOutputGainMatrix(const size_t& numLandmarks) const;
};

inline EqVIOFilter::Settings::Settings(const YAML::Node& configNode) {
  safeConfig(configNode, "processVariance:biasGyr", biasOmegaProcessVariance);
  safeConfig(configNode, "processVariance:biasAcc", biasAccelProcessVariance);
  safeConfig(configNode, "processVariance:attitude", attitudeProcessVariance);
  safeConfig(configNode, "processVariance:position", positionProcessVariance);
  safeConfig(configNode, "processVariance:velocity", velocityProcessVariance);
  safeConfig(configNode, "processVariance:point", pointProcessVariance);
  safeConfig(configNode, "processVariance:cameraAttitude", cameraAttitudeProcessVariance);
  safeConfig(configNode, "processVariance:cameraPosition", cameraPositionProcessVariance);

  safeConfig(configNode, "measurementNoise:feature", measurementNoise);
  safeConfig(configNode, "measurementNoise:featureOutlierAbs", outlierThresholdAbs);
  safeConfig(configNode, "measurementNoise:featureOutlierProb", outlierThresholdProb);
  safeConfig(configNode, "measurementNoise:featureRetention", featureRetention);

  safeConfig(configNode, "velocityNoise:gyr", velGyrNoise);
  safeConfig(configNode, "velocityNoise:acc", velAccNoise);
  safeConfig(configNode, "velocityNoise:gyrBias", velGyrBiasWalk);
  safeConfig(configNode, "velocityNoise:accBias", velAccBiasWalk);

  safeConfig(configNode, "initialVariance:attitude", initialAttitudeVariance);
  safeConfig(configNode, "initialVariance:position", initialPositionVariance);
  safeConfig(configNode, "initialVariance:velocity", initialVelocityVariance);
  safeConfig(configNode, "initialVariance:point", initialPointVariance);
  safeConfig(configNode, "initialVariance:pointDepth", initialPointDepthVariance);
  safeConfig(configNode, "initialVariance:biasGyr", initialBiasOmegaVariance);
  safeConfig(configNode, "initialVariance:biasAcc", initialBiasAccelVariance);
  safeConfig(configNode, "initialVariance:cameraAttitude", initialCameraAttitudeVariance);
  safeConfig(configNode, "initialVariance:cameraPosition", initialCameraPositionVariance);

  safeConfig(configNode, "settings:useDiscreteInnovationLift", useDiscreteInnovationLift);
  safeConfig(configNode, "settings:useDiscreteVelocityLift", useDiscreteVelocityLift);
  safeConfig(configNode, "settings:useDiscreteStateMatrix", useDiscreteStateMatrix);
  safeConfig(configNode, "settings:fastRiccati", fastRiccati);
  safeConfig(configNode, "settings:useMedianDepth", useMedianDepth);
  safeConfig(configNode, "settings:useFeaturePredictions", useFeaturePredictions);
  safeConfig(configNode, "settings:useEquivariantOutput", useEquivariantOutput);
  safeConfig(configNode, "settings:removeLostLandmarks", removeLostLandmarks);

  coordinateChoice = coordinateSelection(configNode);

  safeConfig(configNode, "initialValue:sceneDepth", initialSceneDepth);
  safeConfig(configNode, "initialValue:cameraOffset", cameraOffset);
}

inline Eigen::MatrixXd EqVIOFilter::Settings::constructStateGainMatrix(const size_t& numLandmarks) const {
  Eigen::MatrixXd PMat = Eigen::MatrixXd::Identity(
      gtsam::VIOSensorState::CompDim + 3 * numLandmarks,
      gtsam::VIOSensorState::CompDim + 3 * numLandmarks);
  PMat.block<3, 3>(0, 0) *= this->biasOmegaProcessVariance;
  PMat.block<3, 3>(3, 3) *= this->biasAccelProcessVariance;
  PMat.block<3, 3>(6, 6) *= this->attitudeProcessVariance;
  PMat.block<3, 3>(9, 9) *= this->positionProcessVariance;
  PMat.block<3, 3>(12, 12) *= this->velocityProcessVariance;
  PMat.block<3, 3>(15, 15) *= this->cameraAttitudeProcessVariance;
  PMat.block<3, 3>(18, 18) *= this->cameraPositionProcessVariance;
  PMat.block(gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim,
             3 * numLandmarks, 3 * numLandmarks) *= this->pointProcessVariance;
  return PMat;
}

inline Eigen::Matrix<double, gtsam::IMUVelocity::CompDim, gtsam::IMUVelocity::CompDim>
EqVIOFilter::Settings::constructInputGainMatrix() const {
  Eigen::Matrix<double, gtsam::IMUVelocity::CompDim, gtsam::IMUVelocity::CompDim> R =
      Eigen::Matrix<double, gtsam::IMUVelocity::CompDim, gtsam::IMUVelocity::CompDim>::Identity();
  R.block<3, 3>(0, 0) *= this->velGyrNoise * this->velGyrNoise;
  R.block<3, 3>(3, 3) *= this->velAccNoise * this->velAccNoise;
  R.block<3, 3>(6, 6) *= this->velGyrBiasWalk * this->velGyrBiasWalk;
  R.block<3, 3>(9, 9) *= this->velAccBiasWalk * this->velAccBiasWalk;
  return R;
}

inline Eigen::MatrixXd EqVIOFilter::Settings::constructOutputGainMatrix(const size_t& numLandmarks) const {
  return this->measurementNoise * this->measurementNoise *
         Eigen::MatrixXd::Identity(2 * numLandmarks, 2 * numLandmarks);
}

inline Eigen::MatrixXd EqVIOFilter::Settings::constructInitialStateCovariance(const size_t& numLandmarks) const {
  Eigen::MatrixXd Sigma(gtsam::VIOSensorState::CompDim + 3 * numLandmarks,
                        gtsam::VIOSensorState::CompDim + 3 * numLandmarks);
  Sigma.setIdentity();
  Sigma.block<3, 3>(0, 0) *= this->initialBiasOmegaVariance;
  Sigma.block<3, 3>(3, 3) *= this->initialBiasAccelVariance;
  Sigma.block<3, 3>(6, 6) *= this->initialAttitudeVariance;
  Sigma.block<3, 3>(9, 9) *= this->initialPositionVariance;
  Sigma.block<3, 3>(12, 12) *= this->initialVelocityVariance;
  Sigma.block<3, 3>(15, 15) *= this->initialCameraAttitudeVariance;
  Sigma.block<3, 3>(18, 18) *= this->initialCameraPositionVariance;

  Sigma.block(gtsam::VIOSensorState::CompDim, gtsam::VIOSensorState::CompDim,
              3 * numLandmarks, 3 * numLandmarks) *= this->initialPointVariance;

  if (initialPointDepthVariance > 0) {
    for (size_t i = 0; i < numLandmarks; ++i) {
      Sigma(gtsam::VIOSensorState::CompDim + 3 * i + 2,
            gtsam::VIOSensorState::CompDim + 3 * i + 2) = initialPointDepthVariance;
    }
  }

  return Sigma;
}
