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
#include "eqvio/VIOFilter.h"
#include "eqvio/VIOFilterSettings.h"

#include "gtest/gtest.h"
#include "testing_utilities.h"

TEST(EqVIOFilter, ParityShortSequence) {
  VIOFilter::Settings legacySettings;
  legacySettings.coordinateChoice = CoordinateChoice::InvDepth;
  legacySettings.filterBackend = FilterBackend::Legacy;
  legacySettings.fastRiccati = false;
  legacySettings.useDiscreteStateMatrix = false;
  legacySettings.useDiscreteInnovationLift = false;
  legacySettings.useDiscreteVelocityLift = true;
  legacySettings.removeLostLandmarks = true;

  VIOFilter::Settings gtsamSettings = legacySettings;
  gtsamSettings.filterBackend = FilterBackend::Gtsam;

  VIOFilter legacyFilter(legacySettings);
  EqVIOFilter gtsamFilter(gtsamSettings);

  const auto camera = createDefaultCamera();
  for (int k = 0; k < 8; ++k) {
    const double t0 = 0.01 * k;
    const double t1 = t0 + 0.01;

    IMUVelocity imu = IMUVelocity::Zero();
    imu.stamp = t0;
    imu.gyr = Eigen::Vector3d(0.01, -0.02, 0.015);
    imu.acc = Eigen::Vector3d(0.0, 0.0, GRAVITY_CONSTANT);
    legacyFilter.processIMUData(imu);
    gtsamFilter.processIMUData(imu);

    VisionMeasurement y;
    y.stamp = t1;
    y.cameraPtr = camera;
    legacyFilter.processVisionData(y);
    gtsamFilter.processVisionData(y);
  }

  const VIOState legacyState = legacyFilter.stateEstimate();
  const VIOState gtsamState = gtsamFilter.stateEstimate();
  EXPECT_NEAR(stateDistance(legacyState, gtsamState), 0.0, 5e-3);
  EXPECT_NEAR(legacyFilter.getTime(), gtsamFilter.getTime(), 1e-12);
}

