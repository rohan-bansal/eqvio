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

#include "eqvio/LoopTimer.h"
#include "eqvio/common/aofstream.h"
#include <gtsam_unstable/navigation/VIOState.h>
#include "eqvio/EqVIOFilter.h"

/** @brief A class to handle writing output for the VIO system
 *
 * The output is distributed over a number of files, which are organised in a given directory. The use of aofstream
 * rather than ofstream means that the VIO system usually does not have to slow down or wait for the OS to write to
 * files.
 */
class VIOWriter {
  protected:
    std::string outputDir;

    aofstream IMUStateFile; ///< The file for recording the IMU states
    aofstream cameraFile;   ///< The file for recording the camera offset
    aofstream biasFile;     ///< The file for recording the IMU biases
    aofstream pointsFile;   ///< The file for recording the landmark points

    aofstream landmarkErrorFile;     ///< The file for recording landmark depth errors
    aofstream trueStateFile;         ///< The file for recording the true states (from simulation)
    aofstream neesFile;              ///< The file for recording NEES
    aofstream poseConsistencyFile;   ///< The file for recording pose consistency
    aofstream cameraConsistencyFile; ///< The file for recording camera consistency
    aofstream biasConsistencyFile;   ///< The file for recording bias consistency

    aofstream featuresFile; ///< The file for recording the image features

    aofstream timingFile; ///< The file for recording processing times

  public:
    /** @brief Create a number of files in the output directory to record VIO data. */
    VIOWriter(const std::string& outputDir);

    /** @brief Write the VIO states to the relevant files. */
    void writeStates(const double& stamp, const gtsam::VIOState& xi);

    /** @brief Write the feature measurements to file. */
    void writeFeatures(const VisionMeasurement& y);

    /** @brief Write the system processing time to file. */
    void writeTiming(const LoopTimer::LoopTimingData& timingData);

    void writeLandmarkError(const double& stamp, const gtsam::VIOState& trueState, const gtsam::VIOState& estState);
    void writeConsistency(const double& stamp, const gtsam::VIOState& trueState, const EqVIOFilter& filter);
};
