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
#include "eqvio/GIFTCameraAdapter.h"
#include "eqvio/mathematical/VisionMeasurement.h"

#include <gtsam_unstable/navigation/VIOFilter.h>

/** @brief EqVIO data-processing wrapper around gtsam::VIOFilter.
 *
 * This class provides the full VIO pipeline: IMU buffering, initialisation,
 * landmark management (outlier rejection, adding/removing), and GIFT integration.
 * The core EqF math lives in gtsam::VIOFilter; this class only handles
 * data-processing tasks that depend on eqvio types (VisionMeasurement, GIFT, Settings).
 */
class EqVIOFilter : public gtsam::VIOFilter {
 protected:
  double currentTime_ = -1;
  bool initialisedFlag = false;
  std::vector<gtsam::IMUVelocity> velocityBuffer;

  bool integrateUpToTime(const double& newTime);

  void addNewLandmarks(const VisionMeasurement& measurement);
  void removeOldLandmarks(const std::vector<int>& measurementIds);
  void removeOutliers(VisionMeasurement& measurement);
  double getMedianSceneDepth() const;

 public:
  struct Settings;
  std::unique_ptr<EqVIOFilter::Settings> settings;

  EqVIOFilter();
  explicit EqVIOFilter(const EqVIOFilter::Settings& settings);
  EqVIOFilter(const gtsam::VIOState& xi0, const EqVIOFilter::Settings& settings,
              const double& time = 0.0);

  void initialiseFromIMUData(const gtsam::IMUVelocity& imuVelocity);

  void setState(const gtsam::VIOState& xi);
  void setLandmarks(const std::vector<gtsam::Landmark>& cameraLandmarks);
  void augmentLandmarkStates(const std::vector<int>& newIds,
                             const gtsam::VIOState& providedState);

  void processIMUData(const gtsam::IMUVelocity& imuVelocity);
  void processVisionData(const VisionMeasurement& measurement);

  double getTime() const;
  bool isInitialised() const { return initialisedFlag; }

  VisionMeasurement getFeaturePredictions(const GIFT::GICameraPtr& camPtr,
                                          const double& stamp = -1);

  gtsam::VIOState predictState(const double& stamp) const;

  Eigen::Matrix2d getOutputCovById(const int& id, const Eigen::Vector2d& y,
                                   const GIFT::GICameraPtr& camPtr) const;

  friend CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter);
};

CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter);
