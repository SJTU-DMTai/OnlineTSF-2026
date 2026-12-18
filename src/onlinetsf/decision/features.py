"""Causal multiscale concept shifts and prediction feedback at a forecast origin."""

from collections import deque

import numpy as np
import torch

from ..online import MethodFeedback
from .actions import positive_integer


FEATURE_SCHEMA_VERSION = 7
DAILY_PERIODS = {"etth1": 24, "etth2": 24, "ettm1": 96, "ettm2": 96, "weather": 144, "traffic": 24}
FEEDBACK_FEATURES = ("recent_mae", "relative_mae", "bias_persistence", "error_trend", "residual_autocorrelation")
# Observations are standardized using the offline prefix. Limit each channel's
# contribution before averaging, especially for flat reference windows.
SCALE_FLOOR = 1e-4
ERROR_FLOOR = 1e-8
RATIO_LIMIT = 10.0


def transform_features(values: np.ndarray) -> np.ndarray:
    """Compress large shifts while retaining the sign of the EMA gap."""
    return np.sign(values) * np.log1p(np.abs(values))


def spectral_shift(residuals: np.ndarray) -> float | None:
    """Mean total variation of positive-frequency power, excluding silent channels."""
    width = residuals.shape[1]
    hann = np.hanning(width + 1)[:-1]
    spectrum = np.fft.rfft(residuals * hann[None, :, None], axis=1)[:, 1:]
    power = np.abs(spectrum) ** 2
    energy = power.sum(axis=1)
    valid = (energy > (width * 1e-8) ** 2).all(axis=0)
    if not valid.any():
        return None
    normalized = power[:, :, valid] / energy[:, None, valid]
    return float(0.5 * np.abs(normalized[1] - normalized[0]).sum(axis=0).mean())


def correlation_shift(centered: np.ndarray, std: np.ndarray) -> float | None:
    valid = (std > 1e-10).all(axis=0)
    if valid.sum() < 2:
        return None
    z = centered[:, :, valid] / std[:, None, valid]
    correlations = z.transpose(0, 2, 1) @ z / z.shape[1]
    pairs = np.triu_indices(z.shape[2], k=1)
    return float(np.abs(correlations[1] - correlations[0])[pairs].mean())


def residual_autocorrelation(residuals: np.ndarray) -> float | None:
    left, right = residuals[:-1], residuals[1:]
    left = left - left.mean(axis=0)
    right = right - right.mean(axis=0)
    denominator = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
    valid = denominator > 1e-12
    if not valid.any():
        return None
    return float(np.abs((left * right).sum(axis=0)[valid] / denominator[valid]).mean())


class StateFeatures:
    """Keep bounded observation, complete-MAE and first-step feedback histories."""

    def __init__(self, horizon: int, period: int) -> None:
        positive_integer(horizon, "horizon")
        positive_integer(period, "period")
        self.horizon = horizon
        self.period = period
        self.long_window = 4 * period
        self.residual_window = max(2 * horizon, period)
        self.fast_span = max(1, horizon / 4)
        scales = {
            "level_shift": (horizon, period, self.long_window),
            "slope_shift": (period, self.long_window),
            "amplitude_shift": (horizon, period),
            "spectral_shift": (self.long_window,),
            "correlation_shift": (max(48, period), self.long_window),
        }
        self.windows = {}
        self.names = []
        for feature, widths in scales.items():
            for width in dict.fromkeys(widths):
                self.windows.setdefault(width, set()).add(feature)
                self.names.append(f"{feature}_{width}")
        self.names.extend(FEEDBACK_FEATURES)
        self.values = deque(maxlen=2 * max(self.windows))
        self.errors = deque(maxlen=max(horizon, self.long_window))
        self.first_step_residuals = deque(maxlen=self.residual_window)
        self.first_step_errors = deque(maxlen=self.long_window)
        self.fast_ema = self.slow_ema = None
        self.partial: dict[int, tuple[float, int]] = {}

    @classmethod
    def for_dataset(cls, dataset, name: str, start: int):
        """Seed through the penultimate input row. The first step adds the last row."""
        period = DAILY_PERIODS.get(name.lower(), dataset.context_length)
        features = cls(dataset.horizon, period)
        end = start + dataset.context_length - 1
        history = dataset.decision_values[max(0, end - features.values.maxlen):end]
        features.values.extend(history.copy())
        return features

    def on_observation(self, context) -> None:
        rows = context[-1:] if self.values else context[-self.values.maxlen:]
        if isinstance(rows, torch.Tensor):
            rows = rows.detach().cpu().numpy()
        self.values.extend(np.array(rows, dtype=np.float64, copy=True))

    def observe(self, feedback: MethodFeedback) -> None:
        """Count each issued window once and its first step as soon as it arrives."""
        mask = feedback.observed_mask.cpu()
        error = feedback.prediction.cpu().double() - feedback.target.cpu().double()
        if mask[0].all():
            residual = error[0].numpy().copy()
            self.first_step_residuals.append(residual)
            mae = float(np.abs(residual).mean())
            self.first_step_errors.append(mae)
            if self.fast_ema is None:
                self.fast_ema = self.slow_ema = mae
            else:
                self.fast_ema += 2 / (self.fast_span + 1) * (mae - self.fast_ema)
                self.slow_ema += 2 / (self.horizon + 1) * (mae - self.slow_ema)

        absolute, count = self.partial.pop(feedback.index, (0.0, 0))
        observed = error[mask]
        absolute += observed.abs().sum().item()
        count += observed.numel()
        if count == error.numel():
            self.errors.append(absolute / count)
        else:
            self.partial[feedback.index] = absolute, count

    def concept_shifts(self, result: dict) -> None:
        values = np.asarray(self.values)
        for width, features in self.windows.items():
            if len(values) < 2 * width:
                continue
            windows = values[-2 * width:].reshape(2, width, -1)
            means = windows.mean(axis=1)
            centered = windows - means[:, None, :]
            std = np.sqrt(np.mean(centered ** 2, axis=1))
            scale = np.maximum(std[0], SCALE_FLOOR)
            if "level_shift" in features:
                shift = np.abs(means[1] - means[0]) / scale
                result[f"level_shift_{width}"] = float(np.minimum(shift, RATIO_LIMIT).mean())
            if "correlation_shift" in features:
                result[f"correlation_shift_{width}"] = correlation_shift(centered, std)
            if width < 2 or features == {"correlation_shift"}:
                continue

            time = np.arange(width) - (width - 1) / 2
            slopes = np.einsum("i,qij->qj", time, centered) / (time @ time)
            if "slope_shift" in features:
                shift = (width - 1) * np.abs(slopes[1] - slopes[0]) / scale
                result[f"slope_shift_{width}"] = float(np.minimum(shift, RATIO_LIMIT).mean())
            residuals = centered - time[None, :, None] * slopes[:, None, :]
            if "amplitude_shift" in features and width >= 3:
                amplitude = np.maximum(residuals.std(axis=1), SCALE_FLOOR)
                shift = np.abs(np.log(amplitude[1]) - np.log(amplitude[0]))
                result[f"amplitude_shift_{width}"] = float(np.minimum(shift, np.log(100.)).mean())
            if "spectral_shift" in features:
                result[f"spectral_shift_{width}"] = spectral_shift(residuals)

    def snapshot(self) -> dict[str, float | None]:
        result = dict.fromkeys(self.names)
        self.concept_shifts(result)
        if len(self.errors) >= self.horizon:
            errors = np.asarray(self.errors)
            recent_mae = float(errors[-self.horizon:].mean())
            result["recent_mae"] = recent_mae
            if len(errors) >= self.long_window:
                baseline = errors[-self.long_window:].mean()
                # All-zero windows have no increase relative to their baseline.
                ratio = recent_mae / max(baseline, ERROR_FLOOR) if max(recent_mae, baseline) > ERROR_FLOOR else 1.0
                result["relative_mae"] = float(min(ratio, RATIO_LIMIT))
        if len(self.first_step_residuals) >= self.horizon:
            residuals = np.asarray(self.first_step_residuals)
            recent = residuals[-self.horizon:]
            magnitude = np.abs(recent).sum(axis=0)
            bias = np.abs(recent.sum(axis=0)) / np.maximum(magnitude, self.horizon * ERROR_FLOOR)
            result["bias_persistence"] = float(bias.mean())
            if len(residuals) == self.residual_window:
                result["residual_autocorrelation"] = residual_autocorrelation(residuals)
        if len(self.first_step_errors) == self.long_window:
            baseline = np.mean(self.first_step_errors)
            # A stale slow EMA can outlive an entirely error-free reference window.
            trend = (self.fast_ema - self.slow_ema) / baseline if baseline > ERROR_FLOOR else 0.0
            result["error_trend"] = float(np.clip(trend, -RATIO_LIMIT, RATIO_LIMIT))
        return result
