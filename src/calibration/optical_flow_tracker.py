"""Pitch-masked optical-flow camera-motion tracking."""

import cv2
import numpy as np

class OpticalFlowTracker:
    def __init__(
        self,
        min_features=300,
        max_features=1000,
        fb_threshold_px=1.5,
        ransac_threshold_px=2.5,
    ):
        self.min_features = min_features
        self.max_features = max_features
        self.fb_threshold_px = fb_threshold_px
        self.ransac_threshold_px = ransac_threshold_px

        # Lucas-Kanade params
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

        # Shi-Tomasi feature params
        self.feature_params = dict(
            maxCorners=self.max_features,
            qualityLevel=0.01,
            minDistance=10,
            blockSize=7
        )

        self.p0 = None
        self.gray_prev = None

    def _get_pitch_mask(self, frame: np.ndarray) -> np.ndarray:
        """Create a mask for the grass and lines, excluding crowds/sky."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Green grass
        mask_grass = cv2.inRange(hsv, (30, 40, 40), (95, 255, 255))
        # White lines
        mask_lines = cv2.inRange(hsv, (0, 0, 180), (180, 50, 255))
        mask = cv2.bitwise_or(mask_grass, mask_lines)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    def initialize(self, frame: np.ndarray):
        """Initialize the tracker with the first frame."""
        self.gray_prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = self._get_pitch_mask(frame)
        self.p0 = cv2.goodFeaturesToTrack(self.gray_prev, mask=mask, **self.feature_params)

    def track(self, frame_curr: np.ndarray, H_prev: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Track features into the new frame and update homography.
        H_prev: Absolute homography at t-1
        Returns: H_curr, info_dict
        """
        if self.p0 is None or len(self.p0) < 4:
            self.initialize(frame_curr)
            return H_prev, {"error": "Not enough points to track. Re-initialized.", "inliers": 0}

        gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)

        # Calculate optical flow
        p1, st, _err = cv2.calcOpticalFlowPyrLK(
            self.gray_prev, gray_curr, self.p0, None, **self.lk_params
        )

        if p1 is None:
            self.initialize(frame_curr)
            return H_prev, {"error": "Optical flow failed.", "inliers": 0}

        p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
            gray_curr, self.gray_prev, p1, None, **self.lk_params
        )
        if p0_back is None:
            self.initialize(frame_curr)
            return H_prev, {"error": "Backward optical flow failed.", "inliers": 0}

        forward_ok = st.reshape(-1).astype(bool)
        backward_ok = st_back.reshape(-1).astype(bool)
        fb_error = np.linalg.norm(
            self.p0.reshape(-1, 2) - p0_back.reshape(-1, 2),
            axis=1,
        )
        pitch_mask = self._get_pitch_mask(frame_curr)
        new_xy = np.rint(p1.reshape(-1, 2)).astype(np.int32)
        inside = (
            (new_xy[:, 0] >= 0)
            & (new_xy[:, 0] < pitch_mask.shape[1])
            & (new_xy[:, 1] >= 0)
            & (new_xy[:, 1] < pitch_mask.shape[0])
        )
        on_pitch = np.zeros(len(new_xy), dtype=bool)
        on_pitch[inside] = pitch_mask[new_xy[inside, 1], new_xy[inside, 0]] > 0
        valid = forward_ok & backward_ok & (fb_error <= self.fb_threshold_px) & on_pitch
        good_new = p1.reshape(-1, 2)[valid]
        good_old = self.p0.reshape(-1, 2)[valid]

        if len(good_new) < 4:
            self.initialize(frame_curr)
            return H_prev, {"error": "Too few good points.", "inliers": 0}

        # A per-frame similarity transform is intentionally less flexible than a
        # full homography and therefore much less prone to cumulative perspective drift.
        affine, inliers_mask = cv2.estimateAffinePartial2D(
            good_old,
            good_new,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold_px,
            maxIters=2000,
            confidence=0.995,
            refineIters=10,
        )

        if affine is None or inliers_mask is None:
            self.initialize(frame_curr)
            return H_prev, {"error": "RANSAC camera motion failed.", "inliers": 0}

        inliers_count = int(np.sum(inliers_mask))
        inlier_ratio = inliers_count / max(1, len(good_new))
        if inliers_count < 12 or inlier_ratio < 0.35:
            self.initialize(frame_curr)
            return H_prev, {
                "error": "Camera motion rejected: insufficient inliers.",
                "inliers": inliers_count,
                "tracked": len(good_new),
                "inlier_ratio": inlier_ratio,
            }

        H_rel = np.eye(3, dtype=np.float64)
        H_rel[:2] = affine

        # Update absolute homography: x_t = H_rel * x_{t-1} = H_rel * H_prev * X_pitch
        H_curr = H_rel @ H_prev
        H_curr = H_curr / H_curr[2, 2]

        # Update state for next frame
        self.gray_prev = gray_curr

        # Keep only inliers for the next tracking step to avoid tracking drift
        inliers_bool = inliers_mask.ravel().astype(bool)
        self.p0 = good_new[inliers_bool].astype(np.float32).reshape(-1, 1, 2)

        # Re-detect features if we are running low
        if len(self.p0) < self.min_features:
            mask = self._get_pitch_mask(frame_curr)

            # Mask out existing points so we don't find them again
            for pt in self.p0:
                x, y = pt.ravel()
                cv2.circle(mask, (int(x), int(y)), 10, 0, -1)

            new_features = cv2.goodFeaturesToTrack(self.gray_prev, mask=mask, **self.feature_params)
            if new_features is not None:
                self.p0 = np.vstack((self.p0, new_features))

        predicted = cv2.transform(
            good_old[inliers_bool].reshape(-1, 1, 2),
            affine,
        ).reshape(-1, 2)
        residuals = np.linalg.norm(predicted - good_new[inliers_bool], axis=1)
        return H_curr, {
            "inliers": inliers_count,
            "tracked": len(good_new),
            "inlier_ratio": round(float(inlier_ratio), 4),
            "fb_error_median_px": round(float(np.median(fb_error[valid])), 3),
            "residual_p95_px": round(float(np.percentile(residuals, 95)), 3),
        }
