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

#include <numeric>

#include "eigen3/Eigen/QR"
#include "eigen3/unsupported/Eigen/MatrixFunctions"

#include "eqvio/LoopTimer.h"
#include "eqvio/VIOFilter.h"
#include "eqvio/VIOFilterSettings.h"
#include "eqvio/mathematical/EqFMatrices.h"

using namespace Eigen;
using namespace std;
using namespace liepp;

// ============================================================================
// Static helpers (from VIO_eqf.cpp)
// ============================================================================

void VIOFilter::removeRows(Eigen::MatrixXd& mat, int startRow, int numRows) {
    int rows = mat.rows();
    int cols = mat.cols();
    assert(startRow + numRows <= rows);
    mat.block(startRow, 0, rows - numRows - startRow, cols) =
        mat.block(startRow + numRows, 0, rows - numRows - startRow, cols);
    mat.conservativeResize(rows - numRows, Eigen::NoChange);
}

void VIOFilter::removeCols(Eigen::MatrixXd& mat, int startCol, int numCols) {
    int rows = mat.rows();
    int cols = mat.cols();
    assert(startCol + numCols <= cols);
    mat.block(0, startCol, rows, cols - numCols - startCol) =
        mat.block(0, startCol + numCols, rows, cols - numCols - startCol);
    mat.conservativeResize(Eigen::NoChange, cols - numCols);
}

// ============================================================================
// Helper: create an initial empty VIOState for default construction
// ============================================================================

static VIOState makeDefaultState() {
    VIOState xi;
    xi.sensor.inputBias.setZero();
    xi.sensor.pose.setIdentity();
    xi.sensor.velocity.setZero();
    xi.sensor.cameraOffset.setIdentity();
    return xi;
}

static Eigen::MatrixXd makeDefaultCovariance() {
    return Eigen::MatrixXd::Identity(VIOSensorState::CompDim, VIOSensorState::CompDim);
}

// ============================================================================
// Constructors
// ============================================================================

VIOFilter::VIOFilter()
    : Base(makeDefaultState(), makeDefaultCovariance(), VIOGroup::Identity(), SubclassTag{}) {}

VIOFilter::VIOFilter(const VIOFilter::Settings& settings)
    : Base(makeDefaultState(), settings.constructInitialStateCovariance(), VIOGroup::Identity(), SubclassTag{}) {
    this->settings = make_unique<VIOFilter::Settings>(settings);

    xi_ref_.sensor.inputBias.setZero();
    xi_ref_.sensor.pose.setIdentity();
    xi_ref_.sensor.velocity.setZero();
    xi_ref_.sensor.cameraOffset = settings.cameraOffset;

    coordinateSuite_ = getCoordinates(this->settings->coordinateChoice);
}

VIOFilter::VIOFilter(const VIOState& xi0, const VIOFilter::Settings& settings, const double& time)
    : Base(xi0, settings.constructInitialStateCovariance(xi0.cameraLandmarks.size()),
           VIOGroup::Identity(xi0.getIds()), SubclassTag{}) {
    this->settings = std::make_unique<VIOFilter::Settings>(settings);

    // xi_ref_ is set by Base constructor
    // g_ is set by Base constructor (Identity with ids)

    coordinateSuite_ = getCoordinates(settings.coordinateChoice);
    currentTime_ = time;
    initialisedFlag = true;
}

// ============================================================================
// Initialization
// ============================================================================

void VIOFilter::processIMUData(const IMUVelocity& imuVelocity) {
    if (!initialisedFlag) {
        initialiseFromIMUData(imuVelocity);
    }
    velocityBuffer.emplace_back(imuVelocity);
}

void VIOFilter::initialiseFromIMUData(const IMUVelocity& imuVelocity) {
    xi_ref_.sensor.inputBias.setZero();
    xi_ref_.sensor.pose.setIdentity();
    xi_ref_.sensor.velocity.setZero();
    initialisedFlag = true;

    // Compute the attitude from the gravity vector
    const Vector3d& approxGravity = imuVelocity.acc.normalized();
    xi_ref_.sensor.pose.R = SO3d::SO3FromVectors(approxGravity, Vector3d::Unit(2));
    currentTime_ = imuVelocity.stamp;
}

void VIOFilter::setState(const VIOState& xi) {
    xi_ref_ = xi;
    g_ = VIOGroup::Identity(xi.getIds());

    const int N = xi.cameraLandmarks.size();
    this->P_ = MatrixXd::Identity(VIOSensorState::CompDim + 3 * N, VIOSensorState::CompDim + 3 * N);
    this->P_.block<VIOSensorState::CompDim, VIOSensorState::CompDim>(0, 0) =
        settings->constructInitialStateCovariance();
    this->P_.block(VIOSensorState::CompDim, VIOSensorState::CompDim, 3 * N, 3 * N) *=
        settings->initialPointVariance;

    this->n_ = VIOSensorState::CompDim + 3 * N;
    this->I_ = MatrixXd::Identity(this->n_, this->n_);

    initialisedFlag = true;
}

void VIOFilter::setLandmarks(const std::vector<Landmark>& cameraLandmarks) {
    Eigen::MatrixXd FullSigma0 = this->settings->constructInitialStateCovariance(cameraLandmarks.size());

    this->P_.block(
        VIOSensorState::CompDim, VIOSensorState::CompDim, cameraLandmarks.size() * 3, cameraLandmarks.size() * 3) =
        FullSigma0.block(
            VIOSensorState::CompDim, VIOSensorState::CompDim, cameraLandmarks.size() * 3, cameraLandmarks.size() * 3);

    xi_ref_.cameraLandmarks = cameraLandmarks;
    g_.Q.clear();
    g_.id.clear();
    for (const Landmark& lm : cameraLandmarks) {
        g_.Q.emplace_back(liepp::SOT3d::Identity());
        g_.id.emplace_back(lm.id);
    }
}

void VIOFilter::augmentLandmarkStates(const std::vector<int>& newIds, const VIOState& providedState) {
    removeOldLandmarks(newIds);

    std::vector<Landmark> newLandmarks;
    for (const int& id : newIds) {
        const auto it = std::find(g_.id.begin(), g_.id.end(), id);
        if (it != g_.id.end()) {
            continue;
        }
        const auto it2 = std::find_if(
            providedState.cameraLandmarks.begin(), providedState.cameraLandmarks.end(),
            [&id](const auto& lm) { return lm.id == id; });
        newLandmarks.emplace_back(*it2);
    }

    const Eigen::MatrixXd newLandmarksCov =
        Eigen::MatrixXd::Identity(3 * newLandmarks.size(), 3 * newLandmarks.size()) * settings->initialPointVariance;
    addNewLandmarksInternal(newLandmarks, newLandmarksCov);
}

// ============================================================================
// Integration (absorbed from VIO_eqf)
// ============================================================================

void VIOFilter::integrateObserverState(const IMUVelocity& imuVelocity, const double& dt, const bool& discreteLift) {
    VIOGroup liftedVelocity;
    if (discreteLift) {
        liftedVelocity = liftVelocityDiscrete(stateEstimate(), imuVelocity, dt);
    } else {
        const auto liftedVelocityAlg = liftVelocity(stateEstimate(), imuVelocity);
        liftedVelocity = VIOExp(dt * liftedVelocityAlg);
    }
    assert(!liftedVelocity.hasNaN());
    g_ = g_ * liftedVelocity;
    assert(!g_.hasNaN());
}

void VIOFilter::integrateRiccatiStateFast(
    const IMUVelocity& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>& inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {

    const Eigen::MatrixXd A0t = coordinateSuite_->stateMatrixA(g_, xi_ref_, imuVelocity);
    Eigen::MatrixXd Bt = coordinateSuite_->inputMatrixB(g_, xi_ref_);
    const Eigen::MatrixXd A0tExp = Eigen::MatrixXd::Identity(xi_ref_.Dim(), xi_ref_.Dim()) + dt * A0t;
    this->P_ = A0tExp * this->P_ * A0tExp.transpose() + dt * (Bt * inputGainMatrix * Bt.transpose() + stateGainMatrix);
    assert(!this->P_.hasNaN());
}

void VIOFilter::integrateRiccatiStateAccurate(
    const IMUVelocity& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>& inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {

    const Eigen::MatrixXd A0t = coordinateSuite_->stateMatrixA(g_, xi_ref_, imuVelocity);
    Eigen::MatrixXd Bt = coordinateSuite_->inputMatrixB(g_, xi_ref_);

    Eigen::MatrixXd AB = Eigen::MatrixXd::Zero(A0t.cols() + Bt.cols(), A0t.cols() + Bt.cols());
    AB.block(0, 0, A0t.rows(), A0t.cols()) = A0t;
    AB.block(0, A0t.rows(), Bt.rows(), Bt.cols()) = Bt;
    Eigen::MatrixXd ABExp = (dt * AB).exp();
    const Eigen::MatrixXd A0tExp = ABExp.block(0, 0, A0t.rows(), A0t.cols());
    const Eigen::MatrixXd BtExp = ABExp.block(0, A0t.rows(), Bt.rows(), Bt.cols());
    this->P_ =
        A0tExp * this->P_ * A0tExp.transpose() + BtExp * (inputGainMatrix / dt) * BtExp.transpose() + dt * stateGainMatrix;
    assert(!this->P_.hasNaN());
}

void VIOFilter::integrateRiccatiStateDiscrete(
    const IMUVelocity& imuVelocity, const double& dt,
    const Eigen::Matrix<double, IMUVelocity::CompDim, IMUVelocity::CompDim>& inputGainMatrix,
    const Eigen::MatrixXd& stateGainMatrix) {

    Eigen::MatrixXd Bt = coordinateSuite_->inputMatrixB(g_, xi_ref_);
    const Eigen::MatrixXd A0tDiscrete = coordinateSuite_->stateMatrixADiscrete(g_, xi_ref_, imuVelocity, dt);
    this->P_ =
        A0tDiscrete * this->P_ * A0tDiscrete.transpose() + dt * (Bt * inputGainMatrix * Bt.transpose() + stateGainMatrix);
    assert(!this->P_.hasNaN());
}

void VIOFilter::performVisionUpdate(
    const VisionMeasurement& measurement, const Eigen::MatrixXd& outputGainMatrix, const bool& useEquivariantOutput,
    const bool& discreteCorrection) {
    if (measurement.camCoordinates.empty())
        return;

    const VisionMeasurement estimatedMeasurement = measureSystemState(stateEstimate(), measurement.cameraPtr);
    const Eigen::VectorXd yTilde = measurement - estimatedMeasurement;
    const Eigen::MatrixXd Ct = coordinateSuite_->outputMatrixC(xi_ref_, g_, measurement, useEquivariantOutput);

    const auto& SInv = (Ct * this->P_ * Ct.transpose() + outputGainMatrix).inverse();
    const auto& K = this->P_ * Ct.transpose() * SInv;

    const Eigen::VectorXd Gamma = K * yTilde;
    assert(!Gamma.hasNaN());

    VIOGroup Delta;
    if (discreteCorrection) {
        Delta = coordinateSuite_->liftInnovationDiscrete(Gamma, xi_ref_);
    } else {
        Delta = VIOExp(coordinateSuite_->liftInnovation(Gamma, xi_ref_));
    }
    assert(!Delta.hasNaN());

    g_ = Delta * g_;
    this->P_ = this->P_ - K * Ct * this->P_;

    assert(!this->P_.hasNaN());
    assert(!g_.hasNaN());
}

// ============================================================================
// Landmark management (absorbed from VIO_eqf)
// ============================================================================

void VIOFilter::addNewLandmarksInternal(std::vector<Landmark>& newLandmarks, const Eigen::MatrixXd& newLandmarkCov) {
    xi_ref_.cameraLandmarks.insert(xi_ref_.cameraLandmarks.end(), newLandmarks.begin(), newLandmarks.end());

    std::vector<int> newIds(newLandmarks.size());
    std::transform(
        newLandmarks.begin(), newLandmarks.end(), newIds.begin(), [](const Landmark& blm) { return blm.id; });
    g_.id.insert(g_.id.end(), newIds.begin(), newIds.end());

    std::vector<liepp::SOT3d> newTransforms(newLandmarks.size());
    for (liepp::SOT3d& newTf : newTransforms) {
        newTf.setIdentity();
    }
    g_.Q.insert(g_.Q.end(), newTransforms.begin(), newTransforms.end());

    const int ogSize = this->P_.rows();
    const int newN = newLandmarks.size();
    this->P_.conservativeResize(ogSize + 3 * newN, ogSize + 3 * newN);
    this->P_.block(ogSize, 0, 3 * newN, ogSize).setZero();
    this->P_.block(0, ogSize, ogSize, 3 * newN).setZero();
    this->P_.block(ogSize, ogSize, 3 * newN, 3 * newN) = newLandmarkCov;

    // Update n_ and I_
    this->n_ = this->P_.rows();
    this->I_ = Eigen::MatrixXd::Identity(this->n_, this->n_);
}

void VIOFilter::removeLandmarkByIndex(const int& idx) {
    xi_ref_.cameraLandmarks.erase(xi_ref_.cameraLandmarks.begin() + idx);
    g_.id.erase(g_.id.begin() + idx);
    g_.Q.erase(g_.Q.begin() + idx);
    removeRows(this->P_, VIOSensorState::CompDim + 3 * idx, 3);
    removeCols(this->P_, VIOSensorState::CompDim + 3 * idx, 3);

    // Update n_ and I_
    this->n_ = this->P_.rows();
    this->I_ = Eigen::MatrixXd::Identity(this->n_, this->n_);
}

void VIOFilter::removeLandmarkById(const int& id) {
    const auto it = find_if(
        xi_ref_.cameraLandmarks.begin(), xi_ref_.cameraLandmarks.end(), [&id](const Landmark& lm) { return lm.id == id; });
    assert(it != xi_ref_.cameraLandmarks.end());
    const int idx = distance(xi_ref_.cameraLandmarks.begin(), it);
    removeLandmarkByIndex(idx);
}

Eigen::Matrix3d VIOFilter::getLandmarkCovById(const int& id) const {
    const auto it = std::find_if(
        xi_ref_.cameraLandmarks.begin(), xi_ref_.cameraLandmarks.end(), [&id](const Landmark& lm) { return lm.id == id; });
    assert(it != xi_ref_.cameraLandmarks.end());
    const int i = std::distance(xi_ref_.cameraLandmarks.begin(), it);
    return this->P_.block<3, 3>(VIOSensorState::CompDim + 3 * i, VIOSensorState::CompDim + 3 * i);
}

Eigen::Matrix2d VIOFilter::getOutputCovById(
    const int& id, [[maybe_unused]] const Eigen::Vector2d& y, const GIFT::GICameraPtr& camPtr) const {
    const Eigen::Matrix3d lmCov = getLandmarkCovById(id);
    const auto it = find_if(
        xi_ref_.cameraLandmarks.begin(), xi_ref_.cameraLandmarks.end(), [&id](const Landmark& lm) { return lm.id == id; });
    assert(it != xi_ref_.cameraLandmarks.end());
    const auto it_X = find_if(g_.id.begin(), g_.id.end(), [&it](const int& i) { return i == it->id; });
    assert(it_X != g_.id.end());
    const liepp::SOT3d& Q_i = g_.Q[distance(g_.id.begin(), it_X)];
    const Eigen::Matrix<double, 2, 3> C0i = coordinateSuite_->outputMatrixCi(it->p, Q_i, camPtr);
    const Eigen::Matrix2d landmarkCov = C0i * lmCov * C0i.transpose();
    return landmarkCov;
}

void VIOFilter::removeInvalidLandmarks() {
    std::set<int> invalidLandmarkIds;
    for (size_t i = 0; i < g_.id.size(); ++i) {
        if (g_.Q[i].a <= 1e-8 || g_.Q[i].a > 1e8) {
            invalidLandmarkIds.emplace(g_.id[i]);
        }
    }
    for (const int& lmId : invalidLandmarkIds) {
        removeLandmarkById(lmId);
    }
}

// ============================================================================
// State estimation & prediction (absorbed from VIO_eqf)
// ============================================================================

VIOState VIOFilter::stateEstimate() const { return stateGroupAction(g_, xi_ref_); }

VIOState VIOFilter::predictState(const double& stamp, const std::vector<IMUVelocity> imuVelocities) const {
    VIOState statePrediction = stateEstimate();
    assert(stamp >= currentTime_);
    for (size_t i = 0; i < imuVelocities.size(); ++i) {
        const double t0 = std::max(imuVelocities.at(i).stamp, this->currentTime_);
        const double t1 = i + 1 < imuVelocities.size() ? std::min(imuVelocities.at(i + 1).stamp, stamp) : stamp;
        const double dt = std::max(t1 - t0, 0.0);
        statePrediction = integrateSystemFunction(statePrediction, imuVelocities.at(i), dt);
    }
    return statePrediction;
}

double VIOFilter::computeNEES(const VIOState& trueState) const {
    VIOState truncatedState;
    truncatedState.sensor = trueState.sensor;
    for (const int& id : g_.id) {
        const auto it =
            std::find_if(trueState.cameraLandmarks.begin(), trueState.cameraLandmarks.end(), [&id](const auto& lm) {
                return lm.id == id;
            });
        assert(it != trueState.cameraLandmarks.end());
        truncatedState.cameraLandmarks.emplace_back(*it);
    }

    const VIOState stateError = stateGroupAction(g_.inverse(), truncatedState);
    const Eigen::VectorXd stateErrorLinearised = coordinateSuite_->stateChart(stateError, xi_ref_);
    const Eigen::MatrixXd informationMat = this->P_.inverse();
    const double NEES = stateErrorLinearised.transpose() * informationMat * stateErrorLinearised;
    return NEES / truncatedState.Dim();
}

// ============================================================================
// Integration pipeline (same as original VIOFilter)
// ============================================================================

bool VIOFilter::integrateUpToTime(const double& newTime) {
    if (newTime <= currentTime_ || currentTime_ < 0 || velocityBuffer.empty())
        return false;

    if (settings->fastRiccati) {
        double accumulatedTime = 0;
        IMUVelocity accumulatedVelocity = IMUVelocity::Zero();
        for (size_t i = 0; i < velocityBuffer.size(); ++i) {
            const double t0 = std::max(velocityBuffer.at(i).stamp, currentTime_);
            const double t1 =
                i + 1 < velocityBuffer.size() ? std::min(velocityBuffer.at(i + 1).stamp, newTime) : newTime;
            const double dt = std::max(t1 - t0, 0.0);
            accumulatedTime += dt;
            accumulatedVelocity = accumulatedVelocity + velocityBuffer.at(i) * dt;
        }
        accumulatedVelocity = accumulatedVelocity * (1.0 / accumulatedTime);

        integrateRiccatiStateFast(
            accumulatedVelocity, accumulatedTime, settings->constructInputGainMatrix(),
            settings->constructStateGainMatrix(xi_ref_.cameraLandmarks.size()));
    }

    for (size_t i = 0; i < velocityBuffer.size(); ++i) {
        const double t0 = std::max(velocityBuffer.at(i).stamp, currentTime_);
        const double t1 = i + 1 < velocityBuffer.size() ? std::min(velocityBuffer.at(i + 1).stamp, newTime) : newTime;
        const double dt = std::max(t1 - t0, 0.0);

        if (!settings->fastRiccati && dt > 0) {
            if (settings->useDiscreteStateMatrix) {
                integrateRiccatiStateDiscrete(
                    velocityBuffer.at(i), dt, settings->constructInputGainMatrix(),
                    settings->constructStateGainMatrix(xi_ref_.cameraLandmarks.size()));
            } else {
                integrateRiccatiStateAccurate(
                    velocityBuffer.at(i), dt, settings->constructInputGainMatrix(),
                    settings->constructStateGainMatrix(xi_ref_.cameraLandmarks.size()));
            }
        }

        integrateObserverState(velocityBuffer.at(i), dt, settings->useDiscreteVelocityLift);
    }

    currentTime_ = newTime;

    // Clear velocity buffer from the front
    auto it = std::find_if(velocityBuffer.begin(), velocityBuffer.end(), [this](const IMUVelocity& imuVel) {
        return imuVel.stamp >= this->currentTime_;
    });
    if (it != velocityBuffer.begin()) {
        --it;
        velocityBuffer.erase(velocityBuffer.begin(), it);
    }

    return true;
}

void VIOFilter::processVisionData(const VisionMeasurement& measurement) {
    loopTimer.startTiming("propagation");
    bool integrationFlag = integrateUpToTime(measurement.stamp);
    if (!integrationFlag || !initialisedFlag)
        return;
    loopTimer.endTiming("propagation");

    loopTimer.startTiming("preprocessing");
    if (settings->removeLostLandmarks) {
        removeOldLandmarks(measurement.getIds());
        assert(measurement.camCoordinates.size() >= g_.id.size());
        for (int i = g_.id.size() - 1; i >= 0; --i) {
            assert(measurement.camCoordinates.count(g_.id[i]) > 0);
        }
    }

    VisionMeasurement matchedMeasurement = measurement;
    removeOutliers(matchedMeasurement);
    addNewLandmarks(matchedMeasurement);

    if (settings->removeLostLandmarks) {
        assert(matchedMeasurement.camCoordinates.size() == g_.id.size());
        for (int i = g_.id.size() - 1; i >= 0; --i) {
            assert(matchedMeasurement.camCoordinates.count(g_.id[i]) > 0);
        }
    }
    loopTimer.endTiming("preprocessing");

    if (matchedMeasurement.camCoordinates.empty())
        return;

    loopTimer.startTiming("correction");

    performVisionUpdate(
        matchedMeasurement, settings->constructOutputGainMatrix(matchedMeasurement.camCoordinates.size()),
        settings->useEquivariantOutput, settings->useDiscreteInnovationLift);

    removeInvalidLandmarks();
    loopTimer.endTiming("correction");

    assert(!this->P_.hasNaN());
    assert(!g_.hasNaN());
}

VisionMeasurement VIOFilter::getFeaturePredictions(const GIFT::GICameraPtr& camPtr, const double& stamp) {
    if (settings->useFeaturePredictions) {
        return measureSystemState(predictState(stamp, velocityBuffer), camPtr);
    }
    return VisionMeasurement();
}

CSVLine& operator<<(CSVLine& line, const VIOFilter& filter) {
    return line << filter.xi_ref_ << filter.g_ << filter.P_;
}

double VIOFilter::getTime() const { return currentTime_; }

void VIOFilter::addNewLandmarks(const VisionMeasurement& measurement) {
    std::vector<Landmark> newLandmarks;
    for (const pair<const int, Vector2d>& cc : measurement.camCoordinates) {
        const int& ccId = cc.first;
        if (none_of(g_.id.begin(), g_.id.end(), [&ccId](const int& i) { return i == ccId; })) {
            Vector3d bearing = measurement.cameraPtr->undistortPoint(cc.second);
            newLandmarks.emplace_back(Landmark{bearing, ccId});
        }
    }
    if (newLandmarks.empty())
        return;

    double initialDepth = settings->useMedianDepth ? getMedianSceneDepth() : settings->initialSceneDepth;
    for_each(newLandmarks.begin(), newLandmarks.end(), [&initialDepth](Landmark& blm) { blm.p *= initialDepth; });
    const int newN = newLandmarks.size();
    const Eigen::MatrixXd newLandmarksCov =
        Eigen::MatrixXd::Identity(3 * newN, 3 * newN) * settings->initialPointVariance;
    addNewLandmarksInternal(newLandmarks, newLandmarksCov);
}

void VIOFilter::removeOldLandmarks(const vector<int>& measurementIds) {
    vector<int> lostIndices(g_.id.size());
    iota(lostIndices.begin(), lostIndices.end(), 0);
    if (lostIndices.empty())
        return;

    const auto lostIndicesEnd = remove_if(lostIndices.begin(), lostIndices.end(), [&](const int& lidx) {
        const int& oldId = g_.id[lidx];
        return any_of(
            measurementIds.begin(), measurementIds.end(), [&oldId](const int& measId) { return measId == oldId; });
    });
    lostIndices.erase(lostIndicesEnd, lostIndices.end());

    if (lostIndices.empty())
        return;

    reverse(lostIndices.begin(), lostIndices.end());
    for (const int li : lostIndices) {
        removeLandmarkByIndex(li);
    }
}

void VIOFilter::removeOutliers(VisionMeasurement& measurement) {
    const size_t maxOutliers = (1.0 - settings->featureRetention) * measurement.camCoordinates.size();
    const VIOState xiHat = stateEstimate();
    const VisionMeasurement yHat = measureSystemState(xiHat, measurement.cameraPtr);
    std::vector<int> proposedOutliers;
    std::map<int, double> absoluteOutliers;
    for (const auto& [lmId, yHat_i] : yHat.camCoordinates) {
        if (measurement.camCoordinates.count(lmId) == 0) {
            continue;
        }
        double bearingErrorAbs = (measurement.camCoordinates.at(lmId) - yHat_i).norm();
        if (bearingErrorAbs > settings->outlierThresholdAbs) {
            absoluteOutliers[lmId] = bearingErrorAbs;
            proposedOutliers.emplace_back(lmId);
        }
    }

    std::map<int, double> probabilisticOutliers;
    const VisionMeasurement& measurementResidual = measurement - yHat;
    for (const auto& [lmId, yTilde_i] : measurementResidual.camCoordinates) {
        if (absoluteOutliers.count(lmId) || measurement.camCoordinates.count(lmId) == 0) {
            continue;
        }
        const Matrix2d outputCov =
            getOutputCovById(lmId, measurement.camCoordinates[lmId], measurement.cameraPtr);
        double bearingErrorProb = yTilde_i.transpose() * outputCov.inverse() * yTilde_i;
        if (bearingErrorProb > settings->outlierThresholdProb) {
            probabilisticOutliers[lmId] = bearingErrorProb;
            proposedOutliers.emplace_back(lmId);
        }
    }

    std::sort(
        proposedOutliers.begin(), proposedOutliers.end(),
        [&absoluteOutliers, &probabilisticOutliers](const int& lmId1, const int& lmId2) {
            if (absoluteOutliers.count(lmId1)) {
                if (absoluteOutliers.count(lmId2)) {
                    return absoluteOutliers.at(lmId1) < absoluteOutliers.at(lmId2);
                } else {
                    return false;
                }
            } else {
                if (absoluteOutliers.count(lmId2)) {
                    return true;
                } else {
                    return probabilisticOutliers.at(lmId1) < probabilisticOutliers.at(lmId2);
                }
            }
        });
    std::reverse(proposedOutliers.begin(), proposedOutliers.end());
    if (proposedOutliers.size() > maxOutliers) {
        proposedOutliers.erase(proposedOutliers.begin() + maxOutliers, proposedOutliers.end());
    }

    for_each(proposedOutliers.begin(), proposedOutliers.end(), [this, &measurement](const int& lmId) {
        removeLandmarkById(lmId);
        measurement.camCoordinates.erase(lmId);
    });
}

double VIOFilter::getMedianSceneDepth() const {
    const vector<Landmark> landmarks = this->stateEstimate().cameraLandmarks;
    vector<double> depthsSquared(landmarks.size());
    transform(landmarks.begin(), landmarks.end(), depthsSquared.begin(), [](const Landmark& blm) {
        return blm.p.squaredNorm();
    });
    const auto midway = depthsSquared.begin() + depthsSquared.size() / 2;
    nth_element(depthsSquared.begin(), midway, depthsSquared.end());
    double medianDepth = settings->initialSceneDepth;
    if (!(midway == depthsSquared.end())) {
        medianDepth = pow(*midway, 0.5);
    }

    return medianDepth;
}
