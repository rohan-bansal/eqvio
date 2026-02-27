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

#include <gtsam_unstable/navigation/CameraInterface.h>
#include "GIFT/camera/camera.h"

/// Adapts GIFT::GICamera to gtsam::CameraInterface.
class GIFTCameraAdapter : public gtsam::CameraInterface {
  GIFT::GICameraPtr cam_;

 public:
  explicit GIFTCameraAdapter(GIFT::GICameraPtr cam) : cam_(std::move(cam)) {}

  gtsam::Vector3 undistortPoint(const gtsam::Vector2& px) const override {
    return cam_->undistortPoint(px);
  }

  Eigen::Matrix<double, 2, 3> projectionJacobian(
      const gtsam::Vector3& bearing) const override {
    return cam_->projectionJacobian(bearing);
  }

  gtsam::Vector2 projectPoint(const gtsam::Vector3& point) const override {
    return cam_->projectPoint(point);
  }

  /// Access the underlying GIFT camera.
  const GIFT::GICameraPtr& giftCamera() const { return cam_; }
};

/// Create a CameraInterfacePtr from a GIFT camera pointer.
inline gtsam::CameraInterfacePtr makeGTSAMCamera(const GIFT::GICameraPtr& cam) {
  return std::make_shared<GIFTCameraAdapter>(cam);
}
