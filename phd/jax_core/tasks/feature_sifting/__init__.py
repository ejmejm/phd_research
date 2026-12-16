"""Feature-sifting problems: a linear learner must keep the useful candidate features.

- `FeatureSiftingTask`: corrupted signal, each candidate is (1 - c) x_i + c noise
- `CleanOrNoiseSiftingTask`: each candidate is an exact signal or pure noise
- `FlippingCleanOrNoiseTask`: clean-or-noise with target weights that flip sign
- `MaturingCleanOrNoiseTask`: clean-or-noise with signals that mature from noise
- `MaturingFlippingCorruptedTask`: corrupted signal with flipping weights and maturing signals
"""

from .corrupted_signal import FeatureSiftingTask, FeatureSiftingTaskNP
from .clean_or_noise import CleanOrNoiseSiftingTask
from .flipping_clean_or_noise import FlippingCleanOrNoiseTask
from .maturing_clean_or_noise import MaturingCleanOrNoiseTask
from .maturing_flipping_corrupted import MaturingFlippingCorruptedTask
