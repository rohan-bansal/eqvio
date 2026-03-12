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

#include "eqvio/gtsam/GTSAMVIOAdapters.h"

#include <cmath>
#include <stdexcept>

namespace eqvio_gtsam {

namespace {

double SOT3Scale(const gtsam::SOT3& Q) { return std::exp(Q.second); }

const gtsam::SO3& SOT3Rotation(const gtsam::SOT3& Q) { return Q.first; }

}  // namespace

GiftCameraAdapter::GiftCameraAdapter(const GIFT::GICameraPtr& camera)
    : camera_(camera) {
  if (!camera_) {
    throw std::invalid_argument("GiftCameraAdapter: camera pointer is null");
  }
}

gtsam::Point2 GiftCameraAdapter::projectPoint(const gtsam::Point3& p) const {
  return camera_->projectPoint(p);
}

gtsam::Vector3 GiftCameraAdapter::undistortPoint(const gtsam::Point2& y) const {
  return camera_->undistortPoint(y);
}

gtsam::Matrix23 GiftCameraAdapter::projectionJacobian(
    const gtsam::Vector3& y) const {
  return camera_->projectionJacobian(y);
}

gtsam::Rot3 LieppToRot3(const liepp::SO3d& R) { return gtsam::Rot3(R.asMatrix()); }

liepp::SO3d Rot3ToLiepp(const gtsam::Rot3& R) { return liepp::SO3d(R.matrix()); }

gtsam::Pose3 LieppToPose3(const liepp::SE3d& P) {
  return gtsam::Pose3(LieppToRot3(P.R), P.x);
}

liepp::SE3d Pose3ToLiepp(const gtsam::Pose3& P) {
  return liepp::SE3d(Rot3ToLiepp(P.rotation()), P.translation());
}

gtsam::SOT3 LieppToSOT3(const liepp::SOT3d& Q) {
  return gtsam::SOT3(gtsam::SO3(Q.R.asMatrix()), std::log(Q.a));
}

liepp::SOT3d SOT3ToLiepp(const gtsam::SOT3& Q) {
  return liepp::SOT3d(liepp::SO3d(SOT3Rotation(Q).matrix()), SOT3Scale(Q));
}

gtsam::IMUVelocity ToGtsam(const IMUVelocity& imu) {
  gtsam::IMUVelocity out;
  out.stamp = imu.stamp;
  out.gyr = imu.gyr;
  out.acc = imu.acc;
  out.gyrBiasVel = imu.gyrBiasVel;
  out.accBiasVel = imu.accBiasVel;
  return out;
}

IMUVelocity ToEqvio(const gtsam::IMUVelocity& imu) {
  IMUVelocity out;
  out.stamp = imu.stamp;
  out.gyr = imu.gyr;
  out.acc = imu.acc;
  out.gyrBiasVel = imu.gyrBiasVel;
  out.accBiasVel = imu.accBiasVel;
  return out;
}

gtsam::VisionMeasurement ToGtsam(const VisionMeasurement& y) {
  gtsam::VisionMeasurement out;
  out.stamp = y.stamp;
  out.camCoordinates = y.camCoordinates;
  if (y.cameraPtr) {
    out.camera = std::make_shared<GiftCameraAdapter>(y.cameraPtr);
  }
  return out;
}

gtsam::VisionMeasurement ToGtsam(
    const VisionMeasurement& y,
    const std::shared_ptr<const gtsam::VIOCameraModel>& cameraModel) {
  gtsam::VisionMeasurement out;
  out.stamp = y.stamp;
  out.camCoordinates = y.camCoordinates;
  out.camera = cameraModel;
  return out;
}

VisionMeasurement ToEqvio(const gtsam::VisionMeasurement& y) {
  VisionMeasurement out;
  out.stamp = y.stamp;
  out.camCoordinates = y.camCoordinates;

  if (y.camera) {
    const auto adapter = std::dynamic_pointer_cast<const GiftCameraAdapter>(y.camera);
    if (adapter) out.cameraPtr = adapter->camera();
  }
  return out;
}

gtsam::VIOState ToGtsam(const VIOState& xi) {
  gtsam::VIOState out;
  out.sensor.inputBias = xi.sensor.inputBias;
  out.sensor.pose = LieppToPose3(xi.sensor.pose);
  out.sensor.velocity = xi.sensor.velocity;
  out.sensor.cameraOffset = LieppToPose3(xi.sensor.cameraOffset);

  out.cameraLandmarks.resize(xi.cameraLandmarks.size());
  for (size_t i = 0; i < xi.cameraLandmarks.size(); ++i) {
    out.cameraLandmarks[i].p = xi.cameraLandmarks[i].p;
    out.cameraLandmarks[i].id = xi.cameraLandmarks[i].id;
  }

  return out;
}

VIOState ToEqvio(const gtsam::VIOState& xi) {
  VIOState out;
  out.sensor.inputBias = xi.sensor.inputBias;
  out.sensor.pose = Pose3ToLiepp(xi.sensor.pose);
  out.sensor.velocity = xi.sensor.velocity;
  out.sensor.cameraOffset = Pose3ToLiepp(xi.sensor.cameraOffset);

  out.cameraLandmarks.resize(xi.cameraLandmarks.size());
  for (size_t i = 0; i < xi.cameraLandmarks.size(); ++i) {
    out.cameraLandmarks[i].p = xi.cameraLandmarks[i].p;
    out.cameraLandmarks[i].id = xi.cameraLandmarks[i].id;
  }

  return out;
}

gtsam::VIOGroup ToGtsam(const VIOGroup& X) {
  gtsam::VIOSE23::Matrix3K x;
  x.col(0) = X.A.x;
  x.col(1) = X.w;

  std::vector<gtsam::SOT3> q;
  q.reserve(X.Q.size());
  for (const liepp::SOT3d& Qi : X.Q) {
    q.emplace_back(LieppToSOT3(Qi));
  }

  return gtsam::makeVIOGroup(gtsam::VIOSE23(gtsam::Rot3(X.A.R.asMatrix()), x),
                             X.beta, LieppToPose3(X.B),
                             gtsam::VIOLandmarkGroup(q));
}

VIOGroup ToEqvio(const gtsam::VIOGroup& X) {
  VIOGroup out;
  out.beta = gtsam::groupBeta(X);
  out.A = liepp::SE3d(liepp::SO3d(gtsam::groupA(X).rotation().matrix()),
                      gtsam::groupA(X).x(0));
  out.w = gtsam::groupA(X).x(1);
  out.B = Pose3ToLiepp(gtsam::groupB(X));
  out.id.clear();

  out.Q.resize(gtsam::groupQ(X).size());
  for (size_t i = 0; i < gtsam::groupQ(X).size(); ++i) {
    out.Q[i] = SOT3ToLiepp(gtsam::groupQ(X)[i]);
  }

  return out;
}

}  // namespace eqvio_gtsam
