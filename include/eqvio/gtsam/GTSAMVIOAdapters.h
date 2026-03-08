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

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam_unstable/navigation/VIOCommon.h>
#include <gtsam_unstable/navigation/VIOGroup.h>
#include <gtsam_unstable/navigation/VIOState.h>

#include "GIFT/camera/camera.h"
#include "eqvio/mathematical/IMUVelocity.h"
#include "eqvio/mathematical/VIOGroup.h"
#include "eqvio/mathematical/VIOState.h"
#include "eqvio/mathematical/VisionMeasurement.h"

namespace eqvio_gtsam {

class GiftCameraAdapter final : public gtsam::VIOCameraModel {
 public:
  explicit GiftCameraAdapter(const GIFT::GICameraPtr& camera);

  gtsam::Point2 projectPoint(const gtsam::Point3& p) const override;
  gtsam::Vector3 undistortPoint(const gtsam::Point2& y) const override;
  gtsam::Matrix23 projectionJacobian(const gtsam::Vector3& y) const override;

  const GIFT::GICameraPtr& camera() const { return camera_; }

 private:
  GIFT::GICameraPtr camera_;
};

gtsam::Rot3 LieppToRot3(const liepp::SO3d& R);
liepp::SO3d Rot3ToLiepp(const gtsam::Rot3& R);

gtsam::Pose3 LieppToPose3(const liepp::SE3d& P);
liepp::SE3d Pose3ToLiepp(const gtsam::Pose3& P);

gtsam::SOT3 LieppToSOT3(const liepp::SOT3d& Q);
liepp::SOT3d SOT3ToLiepp(const gtsam::SOT3& Q);

gtsam::IMUVelocity ToGtsam(const IMUVelocity& imu);
IMUVelocity ToEqvio(const gtsam::IMUVelocity& imu);

gtsam::VisionMeasurement ToGtsam(const VisionMeasurement& y);
gtsam::VisionMeasurement ToGtsam(
    const VisionMeasurement& y,
    const std::shared_ptr<const gtsam::VIOCameraModel>& cameraModel);
VisionMeasurement ToEqvio(const gtsam::VisionMeasurement& y);

gtsam::VIOState ToGtsam(const VIOState& xi);
VIOState ToEqvio(const gtsam::VIOState& xi);

gtsam::VIOGroup ToGtsam(const VIOGroup& X);
VIOGroup ToEqvio(const gtsam::VIOGroup& X);

}  // namespace eqvio_gtsam

