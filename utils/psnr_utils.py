from typing import Dict, Optional
import torch


def compute_psnr(x: torch.Tensor, y: torch.Tensor, roi: Optional[torch.Tensor] = None, 
                 eps: float = 1e-8, compute_roi_psnr: bool = True) -> Dict[str, float]:
    """Compute PSNR for images in [0,1]. x,y in NCHW. Optional ROI as NCHW mask.
    
    Args:
        x: Predicted images [0,1]
        y: Target images [0,1] 
        roi: Optional ROI mask (1=foreground, 0=background)
        eps: Small epsilon to avoid division by zero
        compute_roi_psnr: Whether to compute ROI-specific PSNR when roi is provided
        
    Returns:
        Dict with 'global' PSNR and optionally 'roi' PSNR
    """
    x = x.clamp(0.0, 1.0)
    y = y.clamp(0.0, 1.0)
    
    result = {}
    
    # Global PSNR (entire image)
    mse_global = torch.mean((x - y) ** 2, dim=(1, 2, 3))
    psnr_global = 10.0 * torch.log10(1.0 / (mse_global + eps))
    result['global'] = float(psnr_global.mean().item())
    
    # ROI PSNR (if ROI mask is provided and enabled)
    if roi is not None and compute_roi_psnr:
        mse_roi = ((x - y) ** 2 * roi).sum(dim=(1, 2, 3)) / (roi.sum(dim=(1, 2, 3)) + eps)
        psnr_roi = 10.0 * torch.log10(1.0 / (mse_roi + eps))
        result['roi'] = float(psnr_roi.mean().item())
    
    return result 