"""Constants and enums for the attention layers. Each enum accepts its string value: BandSpacing("log")."""
from enum import Enum

# cycles per base sample
LOWEST_FREQUENCY = 1.0 / 1024


class BandSpacing(Enum):
    """How a frequency gate's band centres are spread from 0 to the Nyquist frequency."""
    LINEAR = "linear"
    LOG = "log"
