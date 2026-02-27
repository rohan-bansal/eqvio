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

#include <deque>
#include <fstream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "eigen3/Eigen/Core"
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam_unstable/geometry/SOT3.h>
#include <gtsam_unstable/navigation/IMUVelocity.h>
#include <gtsam_unstable/navigation/VIOGroup.h>

/** @file */

/** @brief A line of csv values.
 *
 *  Reads a line as comma separated values and provides access to the data. By specialising operator<< and operator>>,
 * many types of data can be easily read from and written to csv lines. Additionally, it is easy to read data in a csv
 * that is listed in sequence. For example
 *
 * @code myCSVLine >> myString >> myInt; @endcode
 *
 * will read the first entry in the csv line as a string into myString, and then the next entry as an int into myInt.
 */
class CSVLine {
  protected:
    friend class CSVReader; ///< This is to permit access to readLine

    std::deque<std::string> data; ///< The buffer of data from the file as strings.

    /** @brief Read an istream into the data buffer.
     *
     * @param lineStream The input line to parse.
     * @param delim The delimiter separating the values in the line.
     */
    void readLine(std::istream& lineStream, const char& delim = ',') {
        data.clear();
        std::string entry;
        while (std::getline(lineStream, entry, delim)) {
            data.emplace_back(entry);
        }
    }

  public:
    CSVLine() = default;

    /** @brief Construct a CSVLine and read the provided line immediately
     *
     * @param lineStream The input line to parse.
     * @param delim The delimiter separating the values in the line.
     */
    CSVLine(std::istream& lineStream, const char& delim = ',') { readLine(lineStream, delim); }

    /** @brief Access the data buffer at idx.
     *
     * @param idx The index where the data buffer should be accessed.
     * @return The data in the buffer at idx.
     */
    std::string operator[](const size_t& idx) const { return data[idx]; }

    /** @brief Get the size of the csv data buffer
     */
    size_t size() const { return data.size(); }

    /** @brief Return true if the csv data buffer is empty.
     */
    bool empty() const { return data.empty(); }

    /** @brief Write the front of the data buffer to an arithmetic type
     *
     * @param d A reference to the arithmetic variable where the data should be placed.
     * @return A reference to this csv line.
     *
     * @todo Does this need to be part of the class itself?
     */
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value, bool> = true> CSVLine& operator>>(T& d) {
        std::stringstream(data.front()) >> d;
        data.pop_front();
        return *this;
    }

    /** @brief Read an arithmetic type to the back of the data buffer
     *
     * @param d The arithmetic variable to be read.
     * @return A reference to this csv line.
     *
     * @todo Does this need to be part of the class itself?
     */
    template <typename T, std::enable_if_t<std::is_arithmetic<T>::value, bool> = true> CSVLine& operator<<(const T& d) {
        std::stringstream ss;
        ss << d;
        data.emplace_back(ss.str());
        return *this;
    }

    /** @brief Write the front of the data buffer to a string
     *
     * @param s A reference to the string where the data should be placed.
     * @return A reference to this csv line.
     */
    CSVLine& operator>>(std::string& s) {
        s = data.front();
        data.pop_front();
        return *this;
    }

    /** @brief Read a stringstream to the back of the data buffer
     *
     * @param ss The stringstream to be read.
     * @return A reference to this csv line.
     */
    CSVLine& operator<<(const std::stringstream& ss) {
        data.emplace_back(ss.str());
        return *this;
    }

    /** @brief Read a string to the back of the data buffer
     *
     * @param s The string to be read.
     * @return A reference to this csv line.
     */
    CSVLine& operator<<(const std::string& s) {
        data.emplace_back(s);
        return *this;
    }
};

/** @brief Write a csv line to an output stream.
 *
 * @param os The output stream where the line should be written.
 * @param line The line to be written to the stream.
 * @return A reference to the output stream after writing.
 */
inline std::ostream& operator<<(std::ostream& os, const CSVLine& line) {
    if (!line.empty()) {
        for (size_t i = 0; i < line.size() - 1; ++i) {
            os << line[i] << ", ";
        }
        os << line[line.size() - 1];
    }
    return os;
}

/** @brief Read an Eigen Matrix from a csv line.
 *
 * @param line The line to be written to the stream.
 * @param a A reference to the Eigen Matrix where the data should be placed.
 * @return A reference to the csv line with the matrix data removed.
 */
template <typename Derived> CSVLine& operator>>(CSVLine& line, Eigen::MatrixBase<Derived>& a) {
    for (int i = 0; i < a.rows(); ++i) {
        for (int j = 0; j < a.cols(); ++j) {
            line >> a(i, j);
        }
    }
    return line;
}

/** @brief Read an Eigen Matrix to a csv line
 *
 * @param line The CSV line where the data should be placed.
 * @param a The Eigen Matrix to read.
 * @return A reference to the csv line with the data emplaced.
 *
 * Eigen matrices are stored into a csv in row-major order. Note that no information about the matrix size is included.
 */
template <typename Derived> CSVLine& operator<<(CSVLine& line, const Eigen::MatrixBase<Derived>& a) {
    for (int i = 0; i < a.rows(); ++i) {
        for (int j = 0; j < a.cols(); ++j) {
            line << a(i, j);
        }
    }
    return line;
}

/** @brief Write a csv line to a quaternion
 *
 * @param line The line containing the quaternion data.
 * @param q A reference to the quaternion where the data should be placed.
 * @return A reference to the csv line with the quaternion data removed.
 *
 * @note The order of quaternion representation used is (w,x,y,z). This is similar to the typical representation of
 * complex numbers, where the real part precedes the imaginary part.
 */
template <typename Derived> CSVLine& operator>>(CSVLine& line, Eigen::QuaternionBase<Derived>& q) {
    return line >> q.w() >> q.x() >> q.y() >> q.z();
}

/** @brief Write a quaternion to a csv line
 *
 * @param line The CSV line where the data should be placed.
 * @param q The quaternion to read.
 * @return A reference to the csv line with the data emplaced.
 *
 * @note The order of quaternion representation used is (w,x,y,z). This is similar to the typical representation of
 * complex numbers, where the real part precedes the imaginary part.
 */
template <typename Derived> CSVLine& operator<<(CSVLine& line, const Eigen::QuaternionBase<Derived>& q) {
    return line << q.w() << q.x() << q.y() << q.z();
}

/** @brief Write a gtsam::Rot3 element to a csv line (as quaternion w,x,y,z)
 *
 * @param line The CSV line where the data should be placed.
 * @param R The Rot3 element to write.
 * @return A reference to the csv line with the data emplaced.
 */
inline CSVLine& operator<<(CSVLine& line, const gtsam::Rot3& R) {
    const Eigen::Quaterniond q = R.toQuaternion();
    return line << q;
}

/** @brief Write a csv line to a gtsam::Rot3 element
 *
 * @param line The line containing the Rot3 data (quaternion w,x,y,z).
 * @param R A reference to the Rot3 element where the data should be placed.
 * @return A reference to the csv line with the quaternion data removed.
 */
inline CSVLine& operator>>(CSVLine& line, gtsam::Rot3& R) {
    Eigen::Quaterniond q;
    line >> q;
    R = gtsam::Rot3(q);
    return line;
}

/** @brief Write a gtsam::Pose3 element to a csv line (translation then rotation quaternion)
 *
 * @param line The CSV line where the data should be placed.
 * @param P The Pose3 element to write.
 * @return A reference to the csv line with the data emplaced.
 */
inline CSVLine& operator<<(CSVLine& line, const gtsam::Pose3& P) {
    return line << P.translation() << P.rotation();
}

/** @brief Write a csv line to a gtsam::Pose3 element
 *
 * @param line The line containing the Pose3 data (translation then rotation quaternion).
 * @param P A reference to the Pose3 element where the data should be placed.
 * @return A reference to the csv line with the data removed.
 */
inline CSVLine& operator>>(CSVLine& line, gtsam::Pose3& P) {
    Eigen::Vector3d t;
    gtsam::Rot3 R;
    line >> t >> R;
    P = gtsam::Pose3(R, t);
    return line;
}

/** @brief Write a gtsam::SOT3 element to a csv line (scale then rotation quaternion)
 *
 * @param line The CSV line where the data should be placed.
 * @param Q The SOT3 element to write.
 * @return A reference to the csv line with the data emplaced.
 */
inline CSVLine& operator<<(CSVLine& line, const gtsam::SOT3& Q) {
    return line << Q.scale() << Q.rotation();
}

/** @brief Write a csv line to a gtsam::SOT3 element
 *
 * @param line The line containing the SOT3 data (scale then rotation quaternion).
 * @param Q A reference to the SOT3 element where the data should be placed.
 * @return A reference to the csv line with the data removed.
 */
inline CSVLine& operator>>(CSVLine& line, gtsam::SOT3& Q) {
    double s;
    gtsam::Rot3 R;
    line >> s >> R;
    Q = gtsam::SOT3(R, s);
    return line;
}

/** @brief Write a gtsam::IMUVelocity to a csv line
 *
 * @param line The CSV line where the data should be placed.
 * @param imu The IMUVelocity to write.
 * @return A reference to the csv line with the data emplaced.
 */
inline CSVLine& operator<<(CSVLine& line, const gtsam::IMUVelocity& imu) {
    return line << imu.stamp << imu.gyr << imu.acc << imu.gyrBiasVel << imu.accBiasVel;
}

/** @brief Write a csv line to a gtsam::IMUVelocity
 *
 * @param line The line containing the IMUVelocity data.
 * @param imu A reference to the IMUVelocity where the data should be placed.
 * @return A reference to the csv line with the data removed.
 */
inline CSVLine& operator>>(CSVLine& line, gtsam::IMUVelocity& imu) {
    line >> imu.stamp >> imu.gyr >> imu.acc;
    if (line.empty()) {
        return line;
    } else {
        return line >> imu.gyrBiasVel >> imu.accBiasVel;
    }
}

/** @brief Write a gtsam::VIOSensorState to a csv line
 *
 * @param line The CSV line where the data should be placed.
 * @param sensor The VIOSensorState to write.
 * @return A reference to the csv line with the data emplaced.
 */
inline CSVLine& operator<<(CSVLine& line, const gtsam::VIOSensorState& sensor) {
    return line << sensor.pose << sensor.velocity << sensor.cameraOffset << sensor.inputBias;
}

/** @brief Write a gtsam::VIOState to a csv line
 *
 * @param line The CSV line where the data should be placed.
 * @param state The VIOState to write.
 * @return A reference to the csv line with the data emplaced.
 */
inline CSVLine& operator<<(CSVLine& line, const gtsam::VIOState& state) {
    line << state.sensor;
    line << static_cast<int>(state.cameraLandmarks.size());
    for (const gtsam::Landmark& lm : state.cameraLandmarks) {
        line << lm.id << lm.p;
    }
    return line;
}

/** @brief Write a gtsam::VIOGroup to a csv line */
inline CSVLine& operator<<(CSVLine& line, const gtsam::VIOGroup& X) {
    line << X.beta << X.A << X.B << X.w;
    line << static_cast<int>(X.Q.size());
    for (size_t i = 0; i < X.Q.size(); ++i) {
        line << X.id[i] << X.Q[i];
    }
    return line;
}

/** @brief Write an Eigen::MatrixXd to a csv line (row-major) */
inline CSVLine& operator<<(CSVLine& line, const Eigen::MatrixXd& mat) {
    line << static_cast<int>(mat.rows()) << static_cast<int>(mat.cols());
    for (int i = 0; i < mat.rows(); ++i) {
        for (int j = 0; j < mat.cols(); ++j) {
            line << mat(i, j);
        }
    }
    return line;
}
