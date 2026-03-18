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

#include "eqvio/LoopTimer.h"
#include "eqvio/VIOFilter.h"
#include "eqvio/VIOFilterSettings.h"
#if EQVIO_ENABLE_GTSAM_BACKEND
#include "eqvio/gtsam/EqVIOFilter.h"
#endif
#include "eqvio/VIOSimulator.h"
#include "eqvio/VIOWriter.h"
#include "eqvio/dataserver/dataservers.h"

#include "GIFT/KeyPointFeatureTracker.h"
#include "GIFT/PointFeatureTracker.h"
#include "GIFT/Visualisation.h"
#include "opencv2/highgui/highgui.hpp"

#include "yaml-cpp/yaml.h"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#include <memory>

#include "argparse/argparse.hpp"

#include "eqvio/VIOVisualiser.h"

VisionMeasurement convertGIFTFeatures(const std::vector<GIFT::Feature>& GIFTFeatures, const double& stamp);

int main(int argc, char const* argv[]) {
    // TODO: Add options for writing state and images
    argparse::ArgumentParser program("EqVIO standalone");
    program.add_argument("-d", "--display")
        .help("Display a live plot of the system state")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--mode").default_value(std::string("asl")).action([](const std::string& value) {
#if EQVIO_BUILD_ROSBAG
        static const std::vector<std::string> choices = {"asl", "uzhfpv", "anu", "ros", "hilti"};
#else
        static const std::vector<std::string> choices = {"asl", "uzhfpv", "anu"};
#endif
        if (std::find(choices.begin(), choices.end(), value) != choices.end()) {
            return value;
        }
#if !EQVIO_BUILD_ROSBAG
        if (value == "ros" || value == "hilti") {
            throw std::invalid_argument(
                "Mode '" + value +
                "' requires rosbag support, but this binary was built with "
                "EQVIO_BUILD_ROSBAG=OFF.");
        }
#endif
        throw std::invalid_argument("Invalid mode requested.");
    });
    program.add_argument("--simvis")
        .help("Simulate the vision measurements from ground truth.")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--simimu")
        .help("Simulate the IMU measurements from ground truth.")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("dataset").help("The name of the dataset.");
    program.add_argument("config").help("The yaml file with the filter and feature tracker configuration.");
    program.add_argument("-o", "--output")
        .help("Directory for storing the filter output files.")
        .default_value(std::string("-"));
    program.add_argument("-c", "--camera")
        .help("File containing camera intrinsics and extrinsics.")
        .default_value(std::string("-"));
    program.add_argument("--timing")
        .help("Record the processing time information.")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--start")
        .help("Start processing a number of seconds after the start of the data.")
        .default_value(0.0)
        .scan<'g', double>();
    program.add_argument("--stop")
        .help("Stop processing a number of seconds after the start of the data.")
        .default_value(-1.0)
        .scan<'g', double>();
    program.add_argument("--limitRate")
        .help("Limit the playback rate of the data. Default 0.0 (no limit).")
        .default_value(0.0)
        .scan<'g', double>();

    // Read the arguments
    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cout << err.what() << '\n' << program;
        exit(0);
    }

    const std::string configFileName = program.get("config");
    YAML::Node eqvioConfig = YAML::LoadFile(configFileName);
    bool writeStateFlag = configOrDefault(eqvioConfig, "main:writeState", true);
    const double cameraLag = configOrDefault(eqvioConfig, "main:cameraLag", 0.0);

    const bool displayFlag = program.get<bool>("--display");
    const bool simvisFlag = program.get<bool>("--simvis");
    const bool simimuFlag = program.get<bool>("--simimu");
    const bool writeTimeFlag = program.get<bool>("--timing");

    std::unique_ptr<DataServerBase> dataServer;
    dataServer = std::make_unique<ThreadedDataServer>(
        createDatasetReader(program.get("--mode"), program.get("dataset"), cameraLag), eqvioConfig["sim"]);

    // Read the camera file if provided
    if (program.is_used("--camera")) {
        dataServer->readCamera(program.get<std::string>("--camera"));
    }

    // Set up the timer.
    loopTimer.initialise(
        {"correction", "features", "preprocessing", "propagation", "total", "total vision update", "write output"});

    const double limitRateSetting = program.get<double>("--limitRate");
    double startTime = program.get<double>("--start");
    double stopTime = program.get<double>("--stop");
    {
        double initialDataTime = dataServer->nextTime();
        startTime = startTime > 0 ? initialDataTime + startTime : startTime;
        stopTime = stopTime > 0 ? initialDataTime + stopTime : stopTime;
    }

    // Read I/O settings

    if (displayFlag && !EQVIO_BUILD_VISUALISATION) {
        std::cout << "Visualisations have been requested, but the necessary module is not set to be built."
                  << std::endl;
    }
    VIOVisualiser visualiser(displayFlag);
    visualiser.setGroundTruthTrajectory(dataServer->getTrajectory());

    // Initialise the filter
    VIOFilter::Settings filterSettings(eqvioConfig["eqf"]);
    if (dataServer->cameraExtrinsics()) {
        std::cout << "Camera extrinsics were provided by the dataset, overriding those in the filter settings."
                  << std::endl;
        filterSettings.cameraOffset = *dataServer->cameraExtrinsics();
    }
    std::cout << "The camera extrinsics (pose of the camera w.r.t. the IMU) are:\n"
              << filterSettings.cameraOffset.asMatrix() << std::endl;
    std::unique_ptr<VIOFilter> legacyFilter;
#if EQVIO_ENABLE_GTSAM_BACKEND
    std::unique_ptr<EqVIOFilter> gtsamFilter;
#endif

    const bool useGtsamBackend = filterSettings.filterBackend == FilterBackend::Gtsam;
    if (useGtsamBackend) {
#if EQVIO_ENABLE_GTSAM_BACKEND
        if (filterSettings.coordinateChoice != CoordinateChoice::InvDepth) {
            throw std::runtime_error(
                "filterBackend=gtsam currently requires coordinateChoice=InvDepth.");
        }
        gtsamFilter = std::make_unique<EqVIOFilter>(filterSettings);
#else
        throw std::runtime_error(
            "Config requested filterBackend=gtsam but this build does not enable the GTSAM backend.");
#endif
    } else {
        legacyFilter = std::make_unique<VIOFilter>(filterSettings);
    }

    auto processVisionData = [&](const VisionMeasurement& meas) {
        if (legacyFilter) {
            legacyFilter->processVisionData(meas);
        }
#if EQVIO_ENABLE_GTSAM_BACKEND
        else {
            gtsamFilter->processVisionData(meas);
        }
#endif
    };

    auto processIMUData = [&](const IMUVelocity& imu) {
        if (legacyFilter) {
            legacyFilter->processIMUData(imu);
        }
#if EQVIO_ENABLE_GTSAM_BACKEND
        else {
            gtsamFilter->processIMUData(imu);
        }
#endif
    };

    auto getFeaturePredictions = [&](const GIFT::GICameraPtr& camera, const double stamp) {
        if (legacyFilter) {
            return legacyFilter->getFeaturePredictions(camera, stamp);
        }
#if EQVIO_ENABLE_GTSAM_BACKEND
        return gtsamFilter->getFeaturePredictions(camera, stamp);
#else
        return VisionMeasurement();
#endif
    };

    auto getStateEstimate = [&]() {
        if (legacyFilter) {
            return legacyFilter->stateEstimate();
        }
#if EQVIO_ENABLE_GTSAM_BACKEND
        return gtsamFilter->stateEstimate();
#else
        return VIOState();
#endif
    };

    auto getFilterTime = [&]() {
        if (legacyFilter) {
            return legacyFilter->getTime();
        }
#if EQVIO_ENABLE_GTSAM_BACKEND
        return gtsamFilter->getTime();
#else
        return -1.0;
#endif
    };

    // Initialise the feature tracker
    GIFT::PointFeatureTracker featureTracker = GIFT::PointFeatureTracker(dataServer->camera());
    // GIFT::KeyPointFeatureTracker featureTracker = GIFT::KeyPointFeatureTracker(dataServer->camera);
    featureTracker.settings.configure(eqvioConfig["GIFT"]);

    // Set up output files

    std::stringstream outputFileNameStream, internalFileNameStream;
    std::time_t t0 = std::time(nullptr);
    if (program.is_used("--output")) {
        outputFileNameStream << program.get<std::string>("--output");
        if (!writeStateFlag) {
            writeStateFlag = true;
            std::cout
                << "User provided an output file, so the output writing flag from the configuration will be ignored."
                << std::endl;
        }
    } else {
        outputFileNameStream << "EQVIO_output_" << std::put_time(std::localtime(&t0), "%F_%T") << "/";
    }
    VIOWriter vioWriter(outputFileNameStream.str());

    int imuDataCounter = 0, visionDataCounter = 0;
    const std::chrono::steady_clock::time_point loopStartTime = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point rateLimitTimer = std::chrono::steady_clock::now();

    while (true) {
        MeasurementType measType = dataServer->nextMeasurementType();

        if (measType == MeasurementType::None) {
            // End of data
            break;
        }

        if (measType == MeasurementType::Image) {
            loopTimer.startLoop();

            StampedImage imageData;
            VisionMeasurement measData;

            loopTimer.startTiming("total");

            if (simvisFlag) {
                measData = dataServer->getSimVision();
                if (startTime > 0 && measData.stamp < startTime) {
                    continue;
                }
            } else {
                imageData = dataServer->getImage();
                if (startTime > 0 && imageData.stamp < startTime) {
                    continue;
                }
                loopTimer.startTiming("features");
                const VisionMeasurement& featurePrediction =
                    getFeaturePredictions(dataServer->camera(), imageData.stamp);
                featureTracker.processImage(imageData.image, featurePrediction.ocvCoordinates());
                measData = convertGIFTFeatures(featureTracker.outputFeatures(), imageData.stamp);
                measData.cameraPtr = dataServer->camera();
                loopTimer.endTiming("features");
            }

            loopTimer.startTiming("total vision update");
            processVisionData(measData);
            loopTimer.endTiming("total vision update");
            loopTimer.endTiming("total");
            ++visionDataCounter;

            if (displayFlag && !simvisFlag) {
                visualiser.displayFeatureImage(featureTracker.outputFeatures(), imageData.image);
            }

            // Output filter data
            loopTimer.startTiming("write output");
            VIOState estimatedState = getStateEstimate();
            if (writeStateFlag) {
                vioWriter.writeStates(getFilterTime(), estimatedState);
                vioWriter.writeFeatures(measData);
            }

            loopTimer.endTiming("write output");
            if (writeTimeFlag) {
                vioWriter.writeTiming(loopTimer.getLoopTimingData());
            }

            // Optionally visualise the filter data
            if (displayFlag) {
                visualiser.updateMapDisplay(estimatedState, getFilterTime());
            }

            // Limit the loop rate
            if (limitRateSetting > 0) {
                std::this_thread::sleep_until(rateLimitTimer + std::chrono::duration<double>(1.0 / limitRateSetting));
                rateLimitTimer = std::chrono::steady_clock::now();
            }

        } else if (measType == MeasurementType::IMU) {
            IMUVelocity imuData;
            if (simimuFlag) {
                imuData = dataServer->getSimIMU();
            } else {
                imuData = dataServer->getIMU();
            }
            assert(!imuData.acc.hasNaN());
            assert(!imuData.gyr.hasNaN());
            assert(imuData.stamp > 0);

            if (startTime > 0 && imuData.stamp < startTime) {
                continue;
            }

            processIMUData(imuData);
            ++imuDataCounter;
        }

        if (stopTime > 0 && getFilterTime() > stopTime) {
            break;
        }
    }

    const auto elapsedTime =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - loopStartTime);
    std::cout << "Processed " << imuDataCounter << " IMU and " << visionDataCounter << " vision measurements.\n"
              << "Time taken: " << elapsedTime.count() * 1e-3 << " seconds." << std::endl;

    return 0;
}

VisionMeasurement convertGIFTFeatures(const std::vector<GIFT::Feature>& GIFTFeatures, const double& stamp) {
    VisionMeasurement measurement;
    measurement.stamp = stamp;
    std::transform(
        GIFTFeatures.begin(), GIFTFeatures.end(),
        std::inserter(measurement.camCoordinates, measurement.camCoordinates.begin()),
        [](const GIFT::Feature& f) { return std::make_pair(f.idNumber, f.camCoordinatesEigen()); });
    return measurement;
}
