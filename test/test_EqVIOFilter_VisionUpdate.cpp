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

TEST(EqVIOFilter, VisionUpdate) {
  VIOFilter::Settings settings;
  settings.coordinateChoice = CoordinateChoice::InvDepth;
  settings.filterBackend = FilterBackend::Gtsam;
  settings.fastRiccati = false;
  settings.removeLostLandmarks = false;

  const std::vector<int> ids = {10};
  const VIOState xi0 = reasonableStateElement(ids);
  EqVIOFilter filter(xi0, settings, 0.0);

  IMUVelocity imu = IMUVelocity::Zero();
  imu.stamp = 0.0;
  imu.acc = Eigen::Vector3d(0, 0, GRAVITY_CONSTANT);
  filter.processIMUData(imu);

  VisionMeasurement meas = measureSystemState(filter.stateEstimate(), createDefaultCamera());
  meas.stamp = 0.01;
  filter.processVisionData(meas);

  EXPECT_NEAR(filter.getTime(), 0.01, 1e-12);
  EXPECT_EQ(filter.stateEstimate().cameraLandmarks.size(), 1u);
}

