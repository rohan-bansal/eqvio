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

TEST(EqVIOFilter, InitAndPropagation) {
  VIOFilter::Settings settings;
  settings.coordinateChoice = CoordinateChoice::InvDepth;
  settings.filterBackend = FilterBackend::Gtsam;
  settings.fastRiccati = true;

  EqVIOFilter filter(settings);
  EXPECT_FALSE(filter.isInitialised());

  IMUVelocity imu0 = IMUVelocity::Zero();
  imu0.stamp = 1.0;
  imu0.acc = Eigen::Vector3d(0, 0, GRAVITY_CONSTANT);
  filter.processIMUData(imu0);
  EXPECT_TRUE(filter.isInitialised());

  IMUVelocity imu1 = IMUVelocity::Zero();
  imu1.stamp = 1.01;
  imu1.acc = Eigen::Vector3d(0, 0, GRAVITY_CONSTANT);
  filter.processIMUData(imu1);

  VisionMeasurement meas;
  meas.stamp = 1.02;
  meas.cameraPtr = createDefaultCamera();
  filter.processVisionData(meas);

  EXPECT_NEAR(filter.getTime(), 1.02, 1e-12);
}

