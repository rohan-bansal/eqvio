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

#include "eqvio/dataserver/dataservers.h"
#include "eqvio/mathematical/IMUVelocity.h"
#include "eqvio/mathematical/VisionMeasurement.h"
#include "eqvio/VIOFilterSettings.h"

#include "GIFT/PointFeatureTracker.h"
#include "GIFT/camera/PinholeCamera.h"
#include "argparse/argparse.hpp"
#include "yaml-cpp/yaml.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

enum ColumnIndex {
    kRowType = 0,
    kTAbs = 1,
    kTRel = 2,
    kSeq = 3,
    kFrameIdx = 4,
    kLandmarkId = 5,
    kGx = 6,
    kGy = 7,
    kGz = 8,
    kAx = 9,
    kAy = 10,
    kAz = 11,
    kBgx = 12,
    kBgy = 13,
    kBgz = 14,
    kBax = 15,
    kBay = 16,
    kBaz = 17,
    kUNorm = 18,
    kVNorm = 19,
    kKey = 20,
    kValue = 21,
    kNumCols = 22
};

using CsvRow = std::array<std::string, kNumCols>;

std::string strDouble(const double value) {
    std::ostringstream oss;
    oss << std::setprecision(17) << value;
    return oss.str();
}

std::string strSize(const size_t value) {
    std::ostringstream oss;
    oss << value;
    return oss.str();
}

CsvRow emptyRow() {
    CsvRow row;
    row.fill("");
    return row;
}

void writeHeader(std::ofstream& out) {
    out << "row_type,t_abs,t_rel,seq,frame_idx,landmark_id,"
           "gx,gy,gz,ax,ay,az,bgx,bgy,bgz,bax,bay,baz,"
           "u_norm,v_norm,key,value\n";
}

void writeRow(std::ofstream& out, const CsvRow& row) {
    for (size_t i = 0; i < row.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        out << row[i];
    }
    out << "\n";
}

void writeMeta(std::ofstream& out, const std::string& key, const std::string& value) {
    CsvRow row = emptyRow();
    row[kRowType] = "meta";
    row[kKey] = key;
    row[kValue] = value;
    writeRow(out, row);
}

std::string strBool(const bool value) { return value ? "1" : "0"; }

template <typename T>
void writeMetaValue(std::ofstream& out, const std::string& key, const T& value) {
    std::ostringstream oss;
    oss << std::setprecision(17) << value;
    writeMeta(out, key, oss.str());
}

VisionMeasurement convertGIFTFeatures(const std::vector<GIFT::Feature>& giftFeatures, const double stamp) {
    VisionMeasurement measurement;
    measurement.stamp = stamp;
    std::transform(
        giftFeatures.begin(), giftFeatures.end(),
        std::inserter(measurement.camCoordinates, measurement.camCoordinates.begin()),
        [](const GIFT::Feature& f) { return std::make_pair(f.idNumber, f.camCoordinatesEigen()); });
    return measurement;
}

} // namespace

int main(int argc, char const* argv[]) {
    argparse::ArgumentParser program("eqvio_extract_processed_csv");
    program.add_argument("dataset").help("Dataset directory/file.");
    program.add_argument("config").help("EqVIO yaml config.");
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
    program.add_argument("--duration")
        .help("Extract first X seconds from first merged event stamp.")
        .required()
        .scan<'g', double>();
    program.add_argument("-o", "--output").help("Output CSV path.").required();
    program.add_argument("-c", "--camera")
        .help("Optional camera file override.")
        .default_value(std::string("-"));
    program.add_argument("--simvis")
        .help("Use simulated vision data from simulator.")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("--simimu")
        .help("Use simulated IMU data from simulator.")
        .default_value(false)
        .implicit_value(true);

    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n' << program;
        return 1;
    }

    const std::string mode = program.get<std::string>("--mode");
    const std::string datasetPath = program.get<std::string>("dataset");
    const std::string configPath = program.get<std::string>("config");
    const std::string outputPath = program.get<std::string>("--output");
    const bool simvis = program.get<bool>("--simvis");
    const bool simimu = program.get<bool>("--simimu");
    const double durationSec = program.get<double>("--duration");

    if (durationSec <= 0.0) {
        throw std::invalid_argument("--duration must be > 0");
    }

    const YAML::Node eqvioConfig = YAML::LoadFile(configPath);
    const VIOFilter::Settings filterSettings(eqvioConfig["eqf"]);
    const double cameraLag = (eqvioConfig["main"] && eqvioConfig["main"]["cameraLag"])
        ? eqvioConfig["main"]["cameraLag"].as<double>()
        : 0.0;

    std::unique_ptr<DataServerBase> dataServer = std::make_unique<ThreadedDataServer>(
        createDatasetReader(mode, datasetPath, cameraLag), eqvioConfig["sim"]);

    if (program.is_used("--camera")) {
        dataServer->readCamera(program.get<std::string>("--camera"));
    }

    GIFT::PointFeatureTracker featureTracker(dataServer->camera());
    featureTracker.settings.configure(eqvioConfig["GIFT"]);

    std::ofstream out(outputPath);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open output CSV: " + outputPath);
    }
    writeHeader(out);

    const double t0Abs = dataServer->nextTime();
    if (t0Abs < 0.0) {
        throw std::runtime_error("Dataset appears empty; no first event stamp");
    }
    const double tEndAbs = t0Abs + durationSec;

    writeMeta(out, "format_version", "1");
    writeMeta(out, "measurement_space", "normalized");
    writeMeta(out, "source_mode", mode);
    writeMeta(out, "dataset_path", datasetPath);
    writeMeta(out, "duration_sec", strDouble(durationSec));
    writeMeta(out, "t0_abs", strDouble(t0Abs));

    writeMeta(out, "eqf.coordinate_choice", "InvDepth");
    writeMeta(out, "eqf.fast_riccati", strBool(filterSettings.fastRiccati));
    writeMeta(out, "eqf.use_discrete_state_matrix", strBool(filterSettings.useDiscreteStateMatrix));
    writeMeta(out, "eqf.use_discrete_velocity_lift", strBool(filterSettings.useDiscreteVelocityLift));
    writeMeta(out, "eqf.use_discrete_innovation_lift", strBool(filterSettings.useDiscreteInnovationLift));
    writeMeta(out, "eqf.use_equivariant_output", strBool(filterSettings.useEquivariantOutput));
    writeMeta(out, "eqf.remove_lost_landmarks", strBool(filterSettings.removeLostLandmarks));
    writeMeta(out, "eqf.use_median_depth", strBool(filterSettings.useMedianDepth));
    writeMetaValue(out, "eqf.initial_point_depth", filterSettings.initialSceneDepth);
    writeMetaValue(out, "eqf.initial_point_variance", filterSettings.initialPointVariance);
    writeMetaValue(out, "eqf.outlier_threshold_abs", filterSettings.outlierThresholdAbs);
    writeMetaValue(out, "eqf.outlier_threshold_prob", filterSettings.outlierThresholdProb);
    writeMetaValue(out, "eqf.feature_retention", filterSettings.featureRetention);
    writeMetaValue(out, "eqf.process_var_bias_omega", filterSettings.biasOmegaProcessVariance);
    writeMetaValue(out, "eqf.process_var_bias_accel", filterSettings.biasAccelProcessVariance);
    writeMetaValue(out, "eqf.process_var_attitude", filterSettings.attitudeProcessVariance);
    writeMetaValue(out, "eqf.process_var_position", filterSettings.positionProcessVariance);
    writeMetaValue(out, "eqf.process_var_velocity", filterSettings.velocityProcessVariance);
    writeMetaValue(out, "eqf.process_var_cam_attitude", filterSettings.cameraAttitudeProcessVariance);
    writeMetaValue(out, "eqf.process_var_cam_position", filterSettings.cameraPositionProcessVariance);
    writeMetaValue(out, "eqf.process_var_point", filterSettings.pointProcessVariance);
    writeMetaValue(out, "eqf.initial_var_bias_omega", filterSettings.initialBiasOmegaVariance);
    writeMetaValue(out, "eqf.initial_var_bias_accel", filterSettings.initialBiasAccelVariance);
    writeMetaValue(out, "eqf.initial_var_attitude", filterSettings.initialAttitudeVariance);
    writeMetaValue(out, "eqf.initial_var_position", filterSettings.initialPositionVariance);
    writeMetaValue(out, "eqf.initial_var_velocity", filterSettings.initialVelocityVariance);
    writeMetaValue(out, "eqf.initial_var_cam_attitude", filterSettings.initialCameraAttitudeVariance);
    writeMetaValue(out, "eqf.initial_var_cam_position", filterSettings.initialCameraPositionVariance);
    writeMetaValue(out, "eqf.input_var_gyr", filterSettings.velGyrNoise * filterSettings.velGyrNoise);
    writeMetaValue(out, "eqf.input_var_acc", filterSettings.velAccNoise * filterSettings.velAccNoise);
    writeMetaValue(out, "eqf.input_var_gyr_bias_walk", filterSettings.velGyrBiasWalk * filterSettings.velGyrBiasWalk);
    writeMetaValue(out, "eqf.input_var_acc_bias_walk", filterSettings.velAccBiasWalk * filterSettings.velAccBiasWalk);
    writeMetaValue(out, "eqf.measurement_noise_variance_px",
                   filterSettings.measurementNoise * filterSettings.measurementNoise);

    double measurementNoiseVarianceNorm =
        filterSettings.measurementNoise * filterSettings.measurementNoise;
    double outlierThresholdAbsNorm = filterSettings.outlierThresholdAbs;
    if (const auto pinhole = std::dynamic_pointer_cast<const GIFT::PinholeCamera>(dataServer->camera())) {
        cv::Mat K = pinhole->K();
        cv::Mat K64;
        K.convertTo(K64, CV_64F);
        const double fx = K64.at<double>(0, 0);
        const double fy = K64.at<double>(1, 1);
        if (std::abs(fx) > 1e-12 && std::abs(fy) > 1e-12) {
            const double sigmaPx2 =
                filterSettings.measurementNoise * filterSettings.measurementNoise;
            const double normScale = std::sqrt(0.5 * (1.0 / (fx * fx) + 1.0 / (fy * fy)));
            measurementNoiseVarianceNorm =
                0.5 * (sigmaPx2 / (fx * fx) + sigmaPx2 / (fy * fy));
            outlierThresholdAbsNorm = filterSettings.outlierThresholdAbs * normScale;
        }
        writeMetaValue(out, "camera_fx", fx);
        writeMetaValue(out, "camera_fy", fy);
        writeMetaValue(out, "camera_cx", K64.at<double>(0, 2));
        writeMetaValue(out, "camera_cy", K64.at<double>(1, 2));
    }
    writeMetaValue(out, "eqf.measurement_noise_variance_norm", measurementNoiseVarianceNorm);
    writeMetaValue(out, "eqf.outlier_threshold_abs_norm", outlierThresholdAbsNorm);

    if (const auto Tci = dataServer->cameraExtrinsics()) {
        const Eigen::Quaterniond q = Tci->R.asQuaternion();
        writeMeta(out, "T_ci_tx", strDouble(Tci->x.x()));
        writeMeta(out, "T_ci_ty", strDouble(Tci->x.y()));
        writeMeta(out, "T_ci_tz", strDouble(Tci->x.z()));
        writeMeta(out, "T_ci_qw", strDouble(q.w()));
        writeMeta(out, "T_ci_qx", strDouble(q.x()));
        writeMeta(out, "T_ci_qy", strDouble(q.y()));
        writeMeta(out, "T_ci_qz", strDouble(q.z()));
    }

    size_t seq = 0;
    size_t frameIdx = 0;
    size_t imuCount = 0;
    size_t visionFrameCount = 0;
    size_t featureCount = 0;

    while (true) {
        const MeasurementType measType = dataServer->nextMeasurementType();
        if (measType == MeasurementType::None) {
            break;
        }

        if (measType == MeasurementType::Image) {
            VisionMeasurement meas;
            if (simvis) {
                meas = dataServer->getSimVision();
            } else {
                const StampedImage imageData = dataServer->getImage();
                featureTracker.processImage(imageData.image, {});
                meas = convertGIFTFeatures(featureTracker.outputFeatures(), imageData.stamp);
                meas.cameraPtr = dataServer->camera();
            }

            if (meas.stamp < t0Abs) {
                continue;
            }
            if (meas.stamp > tEndAbs) {
                break;
            }

            const auto& camera = meas.cameraPtr ? meas.cameraPtr : dataServer->camera();
            if (!camera) {
                throw std::runtime_error("Camera pointer is null during vision extraction");
            }

            for (const auto& [id, px] : meas.camCoordinates) {
                const Eigen::Vector3T und = camera->undistortPoint(px);
                if (std::abs(und.z()) < 1e-12) {
                    continue;
                }

                CsvRow row = emptyRow();
                row[kRowType] = "vision_feature";
                row[kTAbs] = strDouble(meas.stamp);
                row[kTRel] = strDouble(meas.stamp - t0Abs);
                row[kSeq] = strSize(seq);
                row[kFrameIdx] = strSize(frameIdx);
                row[kLandmarkId] = std::to_string(id);
                row[kUNorm] = strDouble(und.x() / und.z());
                row[kVNorm] = strDouble(und.y() / und.z());
                writeRow(out, row);
                ++featureCount;
            }

            ++visionFrameCount;
            ++frameIdx;
            ++seq;
            continue;
        }

        if (measType == MeasurementType::IMU) {
            const IMUVelocity imu = simimu ? dataServer->getSimIMU() : dataServer->getIMU();
            if (imu.stamp < t0Abs) {
                continue;
            }
            if (imu.stamp > tEndAbs) {
                break;
            }

            CsvRow row = emptyRow();
            row[kRowType] = "imu";
            row[kTAbs] = strDouble(imu.stamp);
            row[kTRel] = strDouble(imu.stamp - t0Abs);
            row[kSeq] = strSize(seq);
            row[kGx] = strDouble(imu.gyr.x());
            row[kGy] = strDouble(imu.gyr.y());
            row[kGz] = strDouble(imu.gyr.z());
            row[kAx] = strDouble(imu.acc.x());
            row[kAy] = strDouble(imu.acc.y());
            row[kAz] = strDouble(imu.acc.z());
            row[kBgx] = strDouble(imu.gyrBiasVel.x());
            row[kBgy] = strDouble(imu.gyrBiasVel.y());
            row[kBgz] = strDouble(imu.gyrBiasVel.z());
            row[kBax] = strDouble(imu.accBiasVel.x());
            row[kBay] = strDouble(imu.accBiasVel.y());
            row[kBaz] = strDouble(imu.accBiasVel.z());
            writeRow(out, row);

            ++imuCount;
            ++seq;
        }
    }

    out.flush();

    std::cout << "Wrote processed CSV: " << outputPath << "\n";
    std::cout << "Window: [" << std::setprecision(17) << t0Abs << ", " << tEndAbs << "]\n";
    std::cout << "IMU rows: " << imuCount << "\n";
    std::cout << "Vision frames: " << visionFrameCount << "\n";
    std::cout << "Vision feature rows: " << featureCount << std::endl;
    return 0;
}
