"""Attack implementations for malicious clients.

This module contains clean, well-organized attack implementations:

- think_two: Anticipatory attack without GAN (simulates future FL rounds)
- ghost: Anticipatory attack with GAN augmentation
- badsfl: BadSFL attack with optional GAN support

All attacks follow a consistent interface for easy integration.
"""

from clients.malicious.attacks.think_two import train as think_two_train
from clients.malicious.attacks.ghost import train as ghost_train
from clients.malicious.attacks.badsfl import train as badsfl_train

__all__ = [
    'think_two_train',
    'ghost_train',
    'badsfl_train',
]
