"""
Loss Functions Package

Contains loss functions for VQGAN training including perceptual and discriminator losses.
"""

from .vqperceptual import VQLPIPSWithDiscriminator, hinge_d_loss, vanilla_d_loss, adopt_weight
from .lpips import LPIPS

__all__ = [
    'VQLPIPSWithDiscriminator',
    'hinge_d_loss',
    'vanilla_d_loss', 
    'adopt_weight',
    'LPIPS',
]
