"""
Discriminator Package

Contains discriminator model implementations for VQGAN training.
"""

from .model import NLayerDiscriminator, weights_init

__all__ = [
    'NLayerDiscriminator',
    'weights_init',
]
