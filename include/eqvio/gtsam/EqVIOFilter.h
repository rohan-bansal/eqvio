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

#include <gtsam_unstable/navigation/EqVIOFilter.h>

#include "eqvio/VIOFilterSettings.h"
#include "eqvio/csv/CSVReader.h"
#include "eqvio/mathematical/IMUVelocity.h"
#include "eqvio/mathematical/VIOState.h"
#include "eqvio/mathematical/VisionMeasurement.h"

/** @brief GTSAM-backed EqVIO filter implementation.
 *
 * The external API mirrors VIOFilter to support backend switching in eqvio_opt.
 */
class EqVIOFilter {
 public:
  using Settings = VIOFilter::Settings;
  using EqFStateView = gtsam::eqvio::EqVIOFilter::View;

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
  bool isInitialised() const;

  VisionMeasurement getFeaturePredictions(const GIFT::GICameraPtr& camPtr,
                                          const double& stamp = -1);
  VIOState stateEstimate() const;

  const EqFStateView& viewEqFState() const;

  friend CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter);

 private:
  gtsam::eqvio::EqVIOFilter backend_;
  std::vector<IMUVelocity> velocityBuffer_;
  double currentTime_ = -1.0;
  std::shared_ptr<const gtsam::eqvio::CameraModel> normalizedCamera_;

  static gtsam::eqvio::EqVIOFilterParams toGtsamParams(
      const Settings& settings);
  static gtsam::eqvio::VisionMeasurement toNormalizedMeasurement(
      const VisionMeasurement& measurement);
  gtsam::eqvio::State predictStateGtsam(
      const double& stamp, const std::vector<IMUVelocity>& velocityBuffer) const;
  void propagateUpToTime(double stamp);
  void trimVelocityBuffer(double targetTime);
};

CSVLine& operator<<(CSVLine& line, const EqVIOFilter& filter);
