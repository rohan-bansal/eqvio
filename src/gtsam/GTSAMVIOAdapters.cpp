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

double SOT3Scale(const gtsam::eqvio::SOT3& Q) { return std::exp(Q.second); }

const gtsam::SO3& SOT3Rotation(const gtsam::eqvio::SOT3& Q) {
  return Q.first;
}

gtsam::eqvio::VIOBias VectorToBias(const Eigen::Matrix<double, 6, 1>& v) {
  return gtsam::eqvio::VIOBias(v.segment<3>(3), v.segment<3>(0));
}

Eigen::Matrix<double, 6, 1> BiasToVector(const gtsam::eqvio::VIOBias& bias) {
  Eigen::Matrix<double, 6, 1> v;
  v << bias.gyroscope(), bias.accelerometer();
  return v;
}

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

gtsam::eqvio::SOT3 LieppToSOT3(const liepp::SOT3d& Q) {
  return gtsam::eqvio::SOT3(gtsam::SO3(Q.R.asMatrix()), std::log(Q.a));
}

liepp::SOT3d SOT3ToLiepp(const gtsam::eqvio::SOT3& Q) {
  return liepp::SOT3d(liepp::SO3d(SOT3Rotation(Q).matrix()), SOT3Scale(Q));
}

gtsam::eqvio::IMUInput ToGtsam(const IMUVelocity& imu) {
  gtsam::eqvio::IMUInput out;
  out.stamp = imu.stamp;
  out.gyr = imu.gyr;
  out.acc = imu.acc;
  out.gyrBiasVel = imu.gyrBiasVel;
  out.accBiasVel = imu.accBiasVel;
  return out;
}

IMUVelocity ToEqvio(const gtsam::eqvio::IMUInput& imu) {
  IMUVelocity out;
  out.stamp = imu.stamp;
  out.gyr = imu.gyr;
  out.acc = imu.acc;
  out.gyrBiasVel = imu.gyrBiasVel;
  out.accBiasVel = imu.accBiasVel;
  return out;
}

gtsam::eqvio::VisionMeasurement ToGtsam(const VisionMeasurement& y) {
  return y.camCoordinates;
}

VisionMeasurement ToEqvio(const gtsam::eqvio::VisionMeasurement& y) {
  VisionMeasurement out;
  out.stamp = -1.0;
  out.camCoordinates = y;
  return out;
}

gtsam::eqvio::VIOState ToGtsam(const VIOState& xi) {
  gtsam::eqvio::VIOState out;
  out.sensor.inputBias = VectorToBias(xi.sensor.inputBias);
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

VIOState ToEqvio(const gtsam::eqvio::VIOState& xi) {
  VIOState out;
  out.sensor.inputBias = BiasToVector(xi.sensor.inputBias);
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

gtsam::eqvio::VIOGroup ToGtsam(const VIOGroup& X) {
  gtsam::eqvio::VIOSE23::Matrix3K x;
  x.col(0) = X.A.x;
  x.col(1) = X.w;

  std::vector<gtsam::eqvio::SOT3> q;
  q.reserve(X.Q.size());
  for (const liepp::SOT3d& Qi : X.Q) {
    q.emplace_back(LieppToSOT3(Qi));
  }

  return gtsam::eqvio::makeVIOGroup(
      gtsam::eqvio::VIOSE23(gtsam::Rot3(X.A.R.asMatrix()), x),
      VectorToBias(X.beta), LieppToPose3(X.B), gtsam::eqvio::VIOLandmarkGroup(q));
}

VIOGroup ToEqvio(const gtsam::eqvio::VIOGroup& X) {
  VIOGroup out;
  out.beta = BiasToVector(gtsam::eqvio::Beta_biasOffset(X));
  out.A = liepp::SE3d(
      liepp::SO3d(gtsam::eqvio::A_sensorKinematics(X).rotation().matrix()),
      gtsam::eqvio::A_sensorKinematics(X).x(0));
  out.w = gtsam::eqvio::A_sensorKinematics(X).x(1);
  out.B = Pose3ToLiepp(gtsam::eqvio::B_cameraExtrinsics(X));
  out.id.clear();

  out.Q.resize(gtsam::eqvio::Q_landmarkTransforms(X).size());
  for (size_t i = 0; i < gtsam::eqvio::Q_landmarkTransforms(X).size(); ++i) {
    out.Q[i] = SOT3ToLiepp(gtsam::eqvio::Q_landmarkTransforms(X)[i]);
  }

  return out;
}

}  // namespace eqvio_gtsam
