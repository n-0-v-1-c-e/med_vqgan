"""
Medical VQGAN Package

A PyTorch implementation of VQ-GAN for medical image reconstruction and generation.
"""

from .models.vqgan_pytorch import VQModel, VQSegmentationModel, GumbelVQ, EMAVQ, VQNoDiscModel, create_vqgan_model
from .models.trainers import BasicVQGANTrainer
from .utils.logger import MedVQGANLogger, create_logger
from .utils.psnr_utils import compute_psnr
from .utils.ssim_utils import compute_ssim

__version__ = "0.1.0"
__author__ = "Baoyang Liu"

__all__ = [
    # Models
    'VQModel',
    'VQSegmentationModel', 
    'GumbelVQ',
    'EMAVQ',
    'VQNoDiscModel',
    'create_vqgan_model',
    
    # Training
    'BasicVQGANTrainer',
    
    # Utilities
    'MedVQGANLogger',
    'create_logger',
    'compute_psnr',
    'compute_ssim',
]
