"""Update configurations in capability order, shared by discrete and continuous policies."""

from itertools import product
import math

import numpy as np

from ..decision.actions import UpdateAction
from ..decision.capabilities import UpdateCapabilities
from ..decision.catalog import ActionCatalog


DEFAULT_LR_SCALES = (0.1, 0.3, 1.0, 3.0)
FSNET_MEMORIES = frozenset({"gradient_memory", "adaptation_memory"})


def with_fsnet_memories(catalog: ActionCatalog) -> ActionCatalog:
    entries = [(name, action) for name, action in zip(catalog.ids, catalog.actions, strict=True)
               if FSNET_MEMORIES <= action.units]
    ids, actions = zip(*entries)
    return ActionCatalog(catalog.method, list(ids), list(actions), catalog.capabilities)


def validate_lr_scales(lr_scales):
    if not lr_scales or any(isinstance(x, bool) or not isinstance(x, (int, float))
                            or not math.isfinite(x) or x <= 0 for x in lr_scales):
        raise ValueError("lr_scales must contain finite positive multipliers")


def decode_action(capabilities: UpdateCapabilities, encoding, lr_scales=DEFAULT_LR_SCALES) -> UpdateAction:
    """Decode the capability-ordered mask and normalized log multipliers."""
    low, high = min(lr_scales), max(lr_scales)
    scale = max(abs(math.log(low)), abs(math.log(high)))
    units = capabilities.units
    rate_units = [unit for unit in units if unit.has_learning_rate]
    values = np.asarray(encoding, dtype=float)
    if values.shape != (len(units) + len(rate_units),) or not np.isfinite(values).all():
        raise ValueError("invalid action encoding")
    mask = values[:len(units)]
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("update gates must be binary")
    enabled = {unit.name for unit, active in zip(units, mask) if active}
    scales = {}
    for unit, value in zip(rate_units, values[len(units):], strict=True):
        if unit.name in enabled:
            log_rate = min(math.log(high), max(math.log(low), value * scale))
            scales[unit.name] = min(high, max(low, math.exp(log_rate)))
    action = UpdateAction(enabled, scales)
    capabilities.validate(action)
    return action


def build_grid(method: str, capabilities: UpdateCapabilities, lr_scales=DEFAULT_LR_SCALES) -> ActionCatalog:
    validate_lr_scales(lr_scales)
    if len(set(lr_scales)) != len(lr_scales) or 1.0 not in lr_scales:
        raise ValueError("grid lr_scales must be unique and include 1.0 for Native")
    choices = [(0, *lr_scales) if unit.has_learning_rate else (0, 1) for unit in capabilities.units]
    ids, actions = [], []
    for vector in product(*choices):
        enabled = {unit.name for unit, value in zip(capabilities.units, vector) if value}
        scales = {unit.name: value for unit, value in zip(capabilities.units, vector)
                  if unit.has_learning_rate and value not in (0, 1)}
        action = UpdateAction(enabled, scales)
        if not enabled:
            name = "frozen"
        elif enabled == capabilities.unit_names and not scales:
            name = "native"
        else:
            name = ",".join(str(x) for x in vector)
        ids.append(name)
        actions.append(action)
    return ActionCatalog(method, ids, actions, capabilities)


def encode_actions(catalog: ActionCatalog, lr_scales=DEFAULT_LR_SCALES) -> np.ndarray:
    """Use the configured range, extended to include any custom catalog multipliers."""
    matrix = catalog.encode()
    rates = matrix[:, len(catalog.capabilities.units):]
    scale = max(max(abs(math.log(x)) for x in lr_scales), np.abs(rates).max(initial=0.0))
    if scale:
        rates /= scale
    return matrix.astype(np.float32)
