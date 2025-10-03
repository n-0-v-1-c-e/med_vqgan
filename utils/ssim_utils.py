from typing import Dict, Optional
import torch
import torch.nn.functional as F


def compute_ssim(x: torch.Tensor, y: torch.Tensor, roi: Optional[torch.Tensor] = None,
                 eps: float = 1e-8, compute_roi_ssim: bool = True, window_size: int = 11,
                 sigma: float = 1.5, data_range: float = 1.0) -> Dict[str, float]:
    """Compute SSIM for images in [0,1]. x,y in NCHW. Optional ROI as NCHW mask.
    
    Args:
        x: Predicted images [0,1]
        y: Target images [0,1]
        roi: Optional ROI mask (1=foreground, 0=background)
        eps: Small epsilon to avoid division by zero
        compute_roi_ssim: Whether to compute ROI-specific SSIM when roi is provided
        window_size: Size of Gaussian window (should be odd)
        sigma: Standard deviation of Gaussian window
        data_range: Dynamic range of the images (1.0 for [0,1] images)
        
    Returns:
        Dict with 'global' SSIM and optionally 'roi' SSIM
    """
    x = x.clamp(0.0, 1.0)
    y = y.clamp(0.0, 1.0)
    
    result = {}
    
    # Global SSIM (entire image)
    ssim_global = _ssim_batch(x, y, window_size, sigma, data_range, eps)
    result['global'] = float(ssim_global.mean().item())
    
    # ROI SSIM (if ROI mask is provided and enabled)
    if roi is not None and compute_roi_ssim:
        ssim_roi = _ssim_batch_roi(x, y, roi, window_size, sigma, data_range, eps)
        result['roi'] = float(ssim_roi.mean().item())
    
    return result


def _create_gaussian_window(window_size: int, sigma: float, channel: int, device: torch.device) -> torch.Tensor:
    """Create a Gaussian window for SSIM computation."""
    coords = torch.arange(window_size, dtype=torch.float32, device=device)
    coords -= window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    
    # Create 2D window
    window = g.unsqueeze(1) * g.unsqueeze(0)
    window = window.unsqueeze(0).unsqueeze(0)
    window = window.expand(channel, 1, window_size, window_size)
    return window


def _ssim_batch(x: torch.Tensor, y: torch.Tensor, window_size: int, sigma: float, 
                data_range: float, eps: float) -> torch.Tensor:
    """Compute SSIM for a batch of images."""
    N, C, H, W = x.shape
    
    # Create Gaussian window
    window = _create_gaussian_window(window_size, sigma, C, x.device)
    
    # Constants for SSIM computation
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    
    # Compute local means
    mu1 = F.conv2d(x, window, padding=window_size//2, groups=C)
    mu2 = F.conv2d(y, window, padding=window_size//2, groups=C)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    # Compute local variances and covariance
    sigma1_sq = F.conv2d(x * x, window, padding=window_size//2, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(y * y, window, padding=window_size//2, groups=C) - mu2_sq
    sigma12 = F.conv2d(x * y, window, padding=window_size//2, groups=C) - mu1_mu2
    
    # Compute SSIM map
    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / (denominator + eps)
    
    # Average over spatial dimensions for each image in batch
    ssim_per_image = ssim_map.mean(dim=[1, 2, 3])  # Average over C, H, W
    return ssim_per_image


def _ssim_batch_roi(x: torch.Tensor, y: torch.Tensor, roi: torch.Tensor, window_size: int, 
                    sigma: float, data_range: float, eps: float) -> torch.Tensor:
    """Compute ROI-weighted SSIM for a batch of images."""
    N, C, H, W = x.shape
    
    # Create Gaussian window
    window = _create_gaussian_window(window_size, sigma, C, x.device)
    
    # Constants for SSIM computation
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    
    # Expand ROI to match channel dimension if needed
    if roi.shape[1] != C:
        roi = roi.expand(-1, C, -1, -1)
    
    # Compute local means with ROI weighting
    roi_sum = F.conv2d(roi, window, padding=window_size//2, groups=C) + eps
    mu1 = F.conv2d(x * roi, window, padding=window_size//2, groups=C) / roi_sum
    mu2 = F.conv2d(y * roi, window, padding=window_size//2, groups=C) / roi_sum
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    # Compute local variances and covariance with ROI weighting
    sigma1_sq = F.conv2d((x * roi) * x, window, padding=window_size//2, groups=C) / roi_sum - mu1_sq
    sigma2_sq = F.conv2d((y * roi) * y, window, padding=window_size//2, groups=C) / roi_sum - mu2_sq
    sigma12 = F.conv2d((x * roi) * y, window, padding=window_size//2, groups=C) / roi_sum - mu1_mu2
    
    # Compute SSIM map
    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / (denominator + eps)
    
    # Apply ROI mask and compute weighted average
    ssim_weighted = ssim_map * roi
    roi_area = roi.sum(dim=[1, 2, 3]) + eps  # Sum over C, H, W
    ssim_per_image = ssim_weighted.sum(dim=[1, 2, 3]) / roi_area
    
    return ssim_per_image 