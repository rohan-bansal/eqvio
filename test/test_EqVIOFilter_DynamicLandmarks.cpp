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
#include "eqvio/VIOFilterSettings.h"

#include "gtest/gtest.h"
#include "testing_utilities.h"

TEST(EqVIOFilter, DynamicLandmarksAddRemove) {
  VIOFilter::Settings settings;
  settings.coordinateChoice = CoordinateChoice::InvDepth;
  settings.filterBackend = FilterBackend::Gtsam;
  settings.useMedianDepth = false;
  settings.initialSceneDepth = 5.0;
  settings.removeLostLandmarks = true;

  EqVIOFilter filter(settings);

  IMUVelocity imu0 = IMUVelocity::Zero();
  imu0.stamp = 0.0;
  imu0.acc = Eigen::Vector3d(0, 0, GRAVITY_CONSTANT);
  filter.processIMUData(imu0);

  IMUVelocity imu1 = IMUVelocity::Zero();
  imu1.stamp = 0.01;
  imu1.acc = Eigen::Vector3d(0, 0, GRAVITY_CONSTANT);
  filter.processIMUData(imu1);

  VisionMeasurement meas1 = randomVisionMeasurement({1, 2});
  meas1.stamp = 0.02;
  filter.processVisionData(meas1);
  EXPECT_EQ(filter.stateEstimate().cameraLandmarks.size(), 2u);

  IMUVelocity imu2 = IMUVelocity::Zero();
  imu2.stamp = 0.02;
  imu2.acc = Eigen::Vector3d(0, 0, GRAVITY_CONSTANT);
  filter.processIMUData(imu2);

  VisionMeasurement meas2;
  meas2.stamp = 0.03;
  meas2.cameraPtr = meas1.cameraPtr;
  meas2.camCoordinates[1] = meas1.camCoordinates.at(1);
  filter.processVisionData(meas2);
  EXPECT_EQ(filter.stateEstimate().cameraLandmarks.size(), 1u);
  EXPECT_EQ(filter.stateEstimate().cameraLandmarks.front().id, 1);
}

