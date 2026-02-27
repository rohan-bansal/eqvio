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

#include "eqvio/csv/CSVReader.h"
#include "GIFT/camera/camera.h"
#include <gtsam_unstable/navigation/VIOGroup.h>

#include "eigen3/Eigen/Eigen"

#include <map>
#include <memory>

/** @brief A measurement of features from an image. */
struct VisionMeasurement {
    double stamp;
    std::map<int, Eigen::Vector2d> camCoordinates;
    GIFT::GICameraPtr cameraPtr;

    constexpr static int CompDim = Eigen::Dynamic;

    std::vector<int> getIds() const;
    operator Eigen::VectorXd() const;
    std::map<int, cv::Point2f> ocvCoordinates() const;
};

VisionMeasurement operator-(const VisionMeasurement& y1, const VisionMeasurement& y2);
VisionMeasurement operator+(const VisionMeasurement& y, const Eigen::VectorXd& eta);

CSVLine& operator<<(CSVLine& line, const VisionMeasurement& vision);
CSVLine& operator>>(CSVLine& line, VisionMeasurement& vision);

/// Compute the expected measurement from a VIO state using the given camera.
[[nodiscard]] VisionMeasurement measureSystemState(const gtsam::VIOState& state, const GIFT::GICameraPtr& cameraPtr);

/// Output group action on measurements (transforms landmarks under VIOGroup symmetry).
VisionMeasurement outputGroupAction(const gtsam::VIOGroup& X, const VisionMeasurement& measurement);
