# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""KernelSynth primitives adapted from amazon-science/chronos-forecasting.

Use the stationary subset of the upstream bank: 30 entries, with all three
DotProduct entries removed. Repeated periods, sampling with replacement,
left-to-right composition and equiprobable +/* follow scripts/kernel-synth.py.
The caller owns the RNG, so results do not depend on global random state.
"""

from __future__ import annotations

import numpy as np
from sklearn.gaussian_process.kernels import (
    RBF, ConstantKernel, ExpSineSquared, Kernel,
    RationalQuadratic, WhiteKernel,
)


UPSTREAM = "https://github.com/amazon-science/chronos-forecasting/blob/069df04e012f6014729246a718067dd3e541480e/scripts/kernel-synth.py"
PERIODS = (24, 48, 96, 168, 336, 672, 7, 14, 30, 60, 365, 730,
           4, 26, 52, 4, 6, 12, 4, 40, 10)


def sample_kernel(length: int, max_kernels: int, rng: np.random.Generator) -> tuple[Kernel, str]:
    """Draw a stationary composite; the formula preserves parentheses."""
    if length < 2 or max_kernels < 1:
        raise ValueError("length must be >= 2 and max_kernels must be positive")
    bank = [ExpSineSquared(periodicity=period / length) for period in PERIODS]
    bank += [RBF(length_scale=value) for value in (0.1, 1.0, 10.0)]
    bank += [RationalQuadratic(alpha=value) for value in (0.1, 1.0, 10.0)]
    bank += [WhiteKernel(noise_level=value) for value in (0.1, 1.0)]
    bank += [ConstantKernel()]
    indices = rng.integers(len(bank), size=int(rng.integers(1, max_kernels + 1)))
    kernel = bank[indices[0]]
    formula = repr(kernel)
    for index in indices[1:]:
        other = bank[index]
        if rng.integers(2) == 0:
            kernel = kernel + other
            formula = f"({formula} + {other!r})"
        else:
            kernel = kernel * other
            formula = f"({formula} * {other!r})"
    return kernel, formula


def sample_gp(covariance: np.ndarray, num_features: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a zero-mean GP, retaining singular (e.g. constant) valid kernels.

    Clip only roundoff-sized negative eigenvalues, rather than adding noise.
    A materially indefinite covariance is an error, never silently repaired.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = 1e-10 * max(1.0, float(eigenvalues[-1]))
    if eigenvalues[0] < -tolerance:
        raise ValueError("GP covariance is not positive semidefinite")
    return eigenvectors @ (np.sqrt(np.maximum(eigenvalues, 0.0))[:, None]
                           * rng.standard_normal((len(eigenvalues), num_features)))


def sample_background(
    length: int, num_features: int, max_kernels: int, rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict]]:
    """Sample independent KernelSynth channels, scaled by *prior* RMS.

    No observed values, future windows or post-drift statistics are fitted.
    Normalizing the kernel's mean diagonal is a benchmark-specific extension.
    """
    time = np.linspace(0.0, 1.0, length)[:, None]
    values = np.empty((length, num_features))
    descriptions = []
    for feature in range(num_features):
        kernel, formula = sample_kernel(length, max_kernels, rng)
        covariance = kernel(time)
        prior_variance = float(np.diag(covariance).mean())
        values[:, feature] = sample_gp(covariance / prior_variance, 1, rng)[:, 0]
        descriptions.append({"formula": formula, "prior_variance": prior_variance})
    return values, descriptions


def sample_periodic(phases: np.ndarray, num_features: int, rng: np.random.Generator) -> np.ndarray:
    """Evaluate ONE periodic GP at all requested phases, including warped times.

    ExpSineSquared(length_scale=1, periodicity=1) minus its DC covariance
    exp(-1)*I0(1) has exactly zero cycle mean. This isolates amplitude from
    level changes. Joint evaluation needs no interpolation or stitched samples.
    """
    # Merge floating-point representations of the same phase, not time samples.
    # Maximum phase rounding error is 5e-13 cycles.
    unique, inverse = np.unique(np.mod(np.round(np.mod(phases, 1.0), 12), 1.0), return_inverse=True)
    covariance = ExpSineSquared()(unique[:, None])
    dc_variance = float(np.exp(-1.0) * np.i0(1.0))
    covariance = (covariance - dc_variance) / (1.0 - dc_variance)
    draws = sample_gp(covariance, num_features, rng)
    return draws[inverse].reshape(*phases.shape, num_features)
