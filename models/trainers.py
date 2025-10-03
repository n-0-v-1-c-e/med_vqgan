import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Tuple, List
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
import math
import numpy as np

from models.vqgan_pytorch import VQModel
from models.losses.vqperceptual import VQLPIPSWithDiscriminator
from utils.lr_scheduler import LambdaWarmUpCosineScheduler
from utils.psnr_utils import compute_psnr
from utils.ssim_utils import compute_ssim
from utils.logger import MedVQGANLogger


def _to_device(x, device: torch.device):
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    return x


def _get_inputs(model: VQModel, batch: Any, image_key: str) -> torch.Tensor:
    if isinstance(batch, dict):
        return model.get_input(batch, image_key)
    x = batch
    if x.dim() == 3:
        x = x.unsqueeze(0)
    return x.float().contiguous()

class GpuWeightedAccumulator:
    def __init__(self, device, keys, dtype=torch.float32):
        self.device, self.dtype, self.keys = device, dtype, list(keys)
        self.zero = torch.zeros((), device=device, dtype=dtype)  # ← 缓存
        self.reset()

    def reset(self):
        self.sum = {k: torch.zeros((), device=self.device, dtype=self.dtype) for k in self.keys}
        self.wsum = torch.zeros((), device=self.device, dtype=self.dtype)

    def _to_scalar_tensor(self, x):
        if x is None:
            return self.zero                       # ← 直接返回缓存
        if torch.is_tensor(x):
            x = x.detach()
            if x.numel() > 1:
                x = x.mean()
            return x.to(self.device, self.dtype)
        # Python 数：尽量走 fast path
        try:
            val = float(x)
        except Exception:
            return self.zero
        if val == 0.0:
            return self.zero                       # ← 0.0 不再新建
        return torch.tensor(val, device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def add(self, values: dict, weight: int | float = 1):
        w = self._to_scalar_tensor(weight)
        for k in self.keys:
            v = self._to_scalar_tensor(values.get(k))
            self.sum[k] += v * w
        self.wsum += w

    def mean_cpu(self) -> dict:
        denom = torch.clamp(self.wsum, min=torch.tensor(1.0, device=self.device, dtype=self.dtype))
        return {k: (self.sum[k] / denom).item() for k in self.keys}


METRIC_KEYS = [
    "total_loss","quant_loss","g_loss","d_loss",
    "nll_loss","rec_loss","p_loss","d_weight",
    "disc_factor","logits_real","logits_fake",
]

# def _get_nn_metrics(qloss, aeloss, discloss, log_dict_ae, log_dict_disc, split: str) -> List[float]:
#     """
#     输出顺序（list）:
#     [ total_loss, quant_loss, g_loss, d_loss,
#       nll_loss, rec_loss, p_loss, d_weight,
#       disc_factor, logits_real, logits_fake ]
#     下一步应该是按需将同名字典写入 history（split=split）。
#     """
#     nn_metrics = []
#     nn_metrics.append(float(aeloss.detach().cpu()))
#     nn_metrics.append(float(qloss.detach().cpu()))
#     nn_metrics.append(float(log_dict_ae.get(split +'/g_loss', torch.tensor(0.0)).detach().cpu()))
#     nn_metrics.append(float(discloss.detach().cpu()))
#     nn_metrics.append(float(log_dict_ae.get(split + '/nll_loss', torch.tensor(0.0)).detach().cpu()))
#     nn_metrics.append(float(log_dict_ae.get(split + '/rec_loss', torch.tensor(0.0)).detach().cpu()))
#     nn_metrics.append(float(log_dict_ae.get(split + '/p_loss', torch.tensor(0.0)).detach().cpu()))
#     nn_metrics.append(float(log_dict_ae.get(split + '/d_weight', torch.tensor(0.0)).detach().cpu()))
#     nn_metrics.append(float(log_dict_ae.get(split + '/disc_factor', torch.tensor(0.0)).detach().cpu()))
#     nn_metrics.append(float(log_dict_disc.get('val/logits_real', torch.tensor(0.0)).detach().cpu()))
#     nn_metrics.append(float(log_dict_disc.get('val/logits_fake', torch.tensor(0.0)).detach().cpu()))
#     return nn_metrics

class BasicVQGANTrainer:
    def __init__(self,
                 model: VQModel,
                 image_key: str = "image",
                 learning_rate: float = 4.5e-06,
                 disc_learning_rate: Optional[float] = None,
                 loss_kwargs: Optional[Dict[str, Any]] = None,
                 device: Optional[torch.device] = None,
                 scheduler_kwargs: Optional[Dict[str, Any]] = None,
                 logger: Optional[MedVQGANLogger] = None):
        super().__init__()
        self.model = model
        self.image_key = image_key
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.logger = logger
        dev = next(self.model.parameters()).device
        self.acc_train = GpuWeightedAccumulator(device=dev, keys=METRIC_KEYS, dtype=torch.float32)
        self.n_embed = self._resolve_n_embed()

        # Initialize history storage for efficient logging
        self.history = {
            'train': defaultdict(list),
            'val': defaultdict(list),
            'psnr_ssim': defaultdict(list),
            'codebook_stats': defaultdict(list)
        }
        self.history_buffer_size = 1000  # Store up to 1000 steps in memory

        # Codebook usage (EMA over a sliding window)
        self._val_code_counts = None  # 验证期的临时计数缓冲（GPU 张量）

    def _resolve_n_embed(self) -> int:
        n = getattr(self.model.quantize, 'n_embed', None)
        if n is None:
            n = getattr(self.model.quantize, 'n_embed', None)
        if n is None and hasattr(self.model.quantize, 'embedding'):
            n = int(self.model.quantize.embedding.num_embeddings)
        if n is None:
            n = getattr(self.model, 'vocab_size', None)
        n = int(n) if n is not None else 0
        if n <= 0:
            raise ValueError("Unable to determine codebook size (n_embed). Check your VectorQuantizer.")
        return n
    
    def _reset_val_code_counts(self):
        dev = next(self.model.parameters()).device
        self._val_code_counts = torch.zeros(self.n_embed, device=dev, dtype=torch.float32)
    
    # Compute perplexity and usage norm from counts
    def _stats_from_counts(self, counts_t: torch.Tensor):
        eps = torch.finfo(counts_t.dtype).eps
        s = counts_t.sum()
        if s <= 0:
            return 0.0, 0.0
        p = (counts_t / s).clamp_min(eps)
        H = -(p * p.log()).sum()
        n = counts_t.numel()
        perplexity = float(H.exp().item())
        usage_norm = float((H / math.log(n)).item())
        return perplexity, usage_norm

    # Finalize validation code counts
    def _finalize_val_code_counts(self, normalize: bool = False, as_numpy: bool = True):
        if self._val_code_counts is None:
            return [] if not as_numpy else np.zeros((self.n_embed,), dtype=np.float32)
        counts = self._val_code_counts
        self._val_code_counts = None  # 为下一次 valid 清空
        if normalize:
            s = counts.sum()
            if s > 0:
                counts = counts / s
        return counts.detach().cpu().numpy() if as_numpy else counts.detach().cpu().tolist()
    
    def _initialize_loss_and_optimizers(self, loss_kwargs, learning_rate, disc_learning_rate, scheduler_kwargs):
        """Initialize loss function and optimizers"""
        loss_kwargs = loss_kwargs or {}
        disc_in_ch = getattr(self.model, "_out_channels", None)
        if disc_in_ch is None or disc_in_ch <= 0:
            disc_in_ch = 3
        self.loss_fn = VQLPIPSWithDiscriminator(
            disc_start=int(loss_kwargs.get("disc_start", 50000)),
            codebook_weight=float(loss_kwargs.get("codebook_weight", 1.0)),
            pixelloss_weight=float(loss_kwargs.get("pixelloss_weight", 1.0)),
            disc_num_layers=int(loss_kwargs.get("disc_num_layers", 3)),
            disc_in_channels=int(loss_kwargs.get("disc_in_channels", disc_in_ch)),
            disc_factor=float(loss_kwargs.get("disc_factor", 1.0)),
            disc_weight=float(loss_kwargs.get("disc_weight", 1.0)),
            perceptual_weight=float(loss_kwargs.get("perceptual_weight", 1.0)),
            use_actnorm=bool(loss_kwargs.get("use_actnorm", False)),
            disc_conditional=bool(loss_kwargs.get("disc_conditional", False)),
            disc_ndf=int(loss_kwargs.get("disc_ndf", 64)),
            disc_loss=str(loss_kwargs.get("disc_loss", "hinge")),
        ).to(self.device)

        lr_g = float(learning_rate)
        lr_d = float(disc_learning_rate if disc_learning_rate is not None else learning_rate)
        self.opt_ae = torch.optim.Adam(
            list(self.model.encoder.parameters()) +
            list(self.model.decoder.parameters()) +
            list(self.model.quantize.parameters()) +
            list(self.model.quant_conv.parameters()) +
            list(self.model.post_quant_conv.parameters()),
            lr=lr_g, betas=(0.5, 0.9)
        )
        self.opt_disc = torch.optim.Adam(self.loss_fn.discriminator.parameters(), lr=lr_d, betas=(0.5, 0.9))

        self.global_step = 0
        self.scheduler = None
        if scheduler_kwargs is not None:
            self.scheduler = LambdaWarmUpCosineScheduler(**scheduler_kwargs)

    def _flush_train_before_valid(self):
        row = self.acc_train.mean_cpu()   # -> Dict[str, float]
        self.acc_train.reset()
        self._store_in_history(row, split="train")
    
    def _store_in_history(self, losses: Dict[str, torch.Tensor], split: str = "train"):
        """Store losses in history buffer"""
        for key, value in losses.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().item()
            self.history[split][key].append(value)
    
    def reset_val_history(self):
        """在写完CSV/画完图之后调用， 清空所有 history。"""
        self.history['train'] = defaultdict(list)
        self.history['val'] = defaultdict(list)
        self.history['psnr_ssim'] = defaultdict(list)
        self.history['codebook_stats'] = defaultdict(list)    

    def train_one_epoch(self, train_loader: DataLoader, epoch: int, max_steps: int, val_every: int = 1000, val_loader: Optional[DataLoader] = None):
        """Train one epoch with efficient history-based logging and tqdm progress bar"""
        self.model.train()
        self.loss_fn.train()
        
        # Calculate total steps for this epoch
        total_steps = len(train_loader)
        
        # Create tqdm progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        
        for i, batch in enumerate(pbar):
            # Check if we've reached max steps
            if self.global_step >= max_steps:
                pbar.set_description(f"Epoch {epoch} - Reached max_steps {max_steps}")
                break
                
            # Apply scheduled LR
            current_lr = self.opt_ae.param_groups[0]['lr']
            if self.scheduler is not None:
                current_lr = float(self.scheduler(self.global_step))
                for g in self.opt_ae.param_groups:
                    g['lr'] = current_lr
                for g in self.opt_disc.param_groups:
                    g['lr'] = current_lr

            batch = _to_device(batch, self.device)
            x = _get_inputs(self.model, batch, self.image_key)
            self.batch_size = x.shape[0]
            # # Prepare ROI mask in NCHW if available (keep training unweighted by ROI)
            # roi = batch.get('roi', None)
            # roi_nchw = None
            # if roi is not None:
            #     # Expect (B, H, W, 1); convert to (B, 1, H, W)
            #     if roi.dim() == 3:
            #         roi = roi.unsqueeze(0)
            #     if roi.shape[-1] == 1:
            #         roi_nchw = roi.permute(0, 3, 1, 2).contiguous()
            #     else:
            #         # Assume already NCHW
            #         roi_nchw = roi

            xrec, qloss = self.model(x)
        
            # Generator update
            self.opt_ae.zero_grad(set_to_none=True)
            aeloss, log_dict_ae = self.loss_fn(qloss, x, xrec, optimizer_idx=0, global_step=self.global_step,
                                             last_layer=self.model.get_last_layer(), split="train")
            aeloss.backward()
            self.opt_ae.step()

            # Discriminator update
            self.opt_disc.zero_grad(set_to_none=True)
            discloss, log_dict_disc = self.loss_fn(qloss, x, xrec, optimizer_idx=1, global_step=self.global_step,
                                                   last_layer=self.model.get_last_layer(), split="train")
            discloss.backward()
            self.opt_disc.step()

            # —— 训练侧：GPU 上按“样本数”累计
            self.acc_train.add({
                "total_loss": aeloss,
                "quant_loss": qloss,
                "g_loss":     log_dict_ae.get("train/g_loss"),
                "d_loss":     discloss,
                "nll_loss":   log_dict_ae.get("train/nll_loss"),
                "rec_loss":   log_dict_ae.get("train/rec_loss"),
                "p_loss":     log_dict_ae.get("train/p_loss"),
                "d_weight":   log_dict_ae.get("train/d_weight"),
                "disc_factor":log_dict_ae.get("train/disc_factor"),
                "logits_real":log_dict_disc.get("train/logits_real"),
                "logits_fake":log_dict_disc.get("train/logits_fake"),
            }, weight=self.batch_size)
            
            # Consolidated training metrics (avoiding duplicate keys)
            # train_metrics = {
            #     'total_loss': float(aeloss.detach().cpu()),
            #     'quant_loss': float(qloss.detach().cpu()),
            #     'g_loss': float(log_dict_ae.get('train/g_loss', torch.tensor(0.0)).detach().cpu()),
            #     'd_loss': float(discloss.detach().cpu()),
            #     # detailed component logs for CSV
            #     'nll_loss': float(log_dict_ae.get('train/nll_loss', torch.tensor(0.0)).detach().cpu()),
            #     'rec_loss': float(log_dict_ae.get('train/rec_loss', torch.tensor(0.0)).detach().cpu()),
            #     'p_loss': float(log_dict_ae.get('train/p_loss', torch.tensor(0.0)).detach().cpu()),
            #     'd_weight': float(log_dict_ae.get('train/d_weight', torch.tensor(0.0)).detach().cpu()),
            #     'disc_factor': float(log_dict_ae.get('train/disc_factor', torch.tensor(0.0)).detach().cpu()),
            #     'logits_real': float(log_dict_disc.get('train/logits_real', torch.tensor(0.0)).detach().cpu()),
            #     'logits_fake': float(log_dict_disc.get('train/logits_fake', torch.tensor(0.0)).detach().cpu()),
            # }
            # self._store_in_history(train_metrics, split="train")
            
            # Update progress bar with current metrics
            d_loss = float(discloss.detach().cpu())
            total_loss = float(aeloss.detach().cpu())
            
            pbar.set_postfix({
                'train_loss': f"{total_loss:.4f}",
                'train_d_loss': f"{d_loss:.4f}",
                'lr': f"{current_lr:.2e}",
            })
            
            # Run validation every val_every steps (but not at step 0)
            if val_loader is not None and self.global_step > 0 and self.global_step % val_every == 0:
                # Reset validation code counts
                self._reset_val_code_counts()
                # 把累计的 train 写进 history
                self._flush_train_before_valid()
                self.validate_at_step(val_loader, self.global_step, epoch)
            
            self.global_step += 1
            
        if self.acc_train.wsum.item() > 0:
            self._flush_train_before_valid()

    @torch.no_grad()
    def validate_at_step(self, val_loader: DataLoader, step: int, epoch: int = 0) -> Dict[str, float]:
        """Validate at a specific step with history storage and tqdm progress bar"""
        self.model.eval()
        self.loss_fn.eval()
        
        # 验证侧：GPU 上按“样本数”累计
        acc_val = GpuWeightedAccumulator(device=self.device, keys=METRIC_KEYS, dtype=torch.float32)
        
        psnr_values = []
        ssim_values = []
        psnr_roi_values = []
        ssim_roi_values = []
        
        # Create tqdm progress bar for validation
        pbar = tqdm(val_loader, desc="Validation", leave=True)
        
        for i, batch in enumerate(pbar):
            batch = _to_device(batch, self.device)
            x = _get_inputs(self.model, batch, self.image_key)
            self.batch_size = x.shape[0]
            # Prepare ROI mask in NCHW if available
            roi = batch.get('roi', None)
            roi_nchw = None
            if roi is not None:
                # Expect (B, H, W, 1); convert to (B, 1, H, W)
                if roi.dim() == 3:
                    roi = roi.unsqueeze(0)
                if roi.shape[-1] == 1:
                    roi_nchw = roi.permute(0, 3, 1, 2).contiguous()
                else:
                    # Assume already NCHW
                    roi_nchw = roi
            
            xrec, qloss = self.model(x)

            if not hasattr(self, "_last_val_batch_saved") or not self._last_val_batch_saved:
                with torch.no_grad():
                    x_vis   = x.detach().float().cpu()        # [B,C,H,W]
                    xrec_vis= xrec.detach().float().cpu()

                    # # 若你的数据/输出在 [-1,1]，请解归一化到 [0,1]
                    # def to_01(t):
                    #     t = t.clone()
                    #     if t.min() < 0.0:     # 简单判断，按需改成更严格的 flag
                    #         t = (t + 1.0) / 2.0
                    #     return t.clamp_(0, 1)
                    # x_vis    = to_01(x_vis)
                    # xrec_vis = to_01(xrec_vis)

                    # ROI（可为空）
                    roi = None
                    if isinstance(batch, dict) and 'roi' in batch:
                        roi = batch['roi']
                        if torch.is_tensor(roi  ):
                            # 统一为 [B,1,H,W] 且在 CPU
                            roi = roi.detach().float().cpu()
                            if roi.ndim == 3:        # [B,H,W]
                                roi = roi.unsqueeze(1)
                            elif roi.ndim == 2:      # [H,W] -> [1,1,H,W]
                                roi = roi.unsqueeze(0).unsqueeze(0)

                    self._last_val_batch = {
                        "original": x_vis,
                        "reconstructed": xrec_vis,
                        "roi": roi
                    }
                    self._last_val_batch_saved = True

        
            
            aeloss, log_dict_ae = self.loss_fn(qloss, x, xrec, optimizer_idx=0, global_step=self.global_step,
                                               last_layer=self.model.get_last_layer(), split="val")
            discloss, log_dict_disc = self.loss_fn(qloss, x, xrec, optimizer_idx=1, global_step=self.global_step,
                                                   last_layer=self.model.get_last_layer(), split="val")
            
            # Compute PSNR and SSIM for this batch (global + ROI if provided)
            psnr_val = compute_psnr(x, xrec, roi=roi_nchw)
            ssim_val = compute_ssim(x, xrec, roi=roi_nchw)
            
            # Store global values
            psnr_values.append(float(psnr_val['global']))
            ssim_values.append(float(ssim_val['global']))
            
            # Store ROI values separately if available
            if 'roi' in psnr_val:
                psnr_roi_values.append(float(psnr_val['roi']))
            if 'roi' in ssim_val:
                ssim_roi_values.append(float(ssim_val['roi']))
            
            # Update codebook usage
            if self._val_code_counts is None:
                device = self.device
                self._val_code_counts = torch.zeros(self.n_embed, device=device)
                
            
            idx = self.model.encode_to_indices(x)     # [B,H,W] 或 [B,L]
            idx = idx.reshape(-1).to(torch.long)
            counts = torch.bincount(idx, minlength=self.n_embed).to(self._val_code_counts.dtype)
            self._val_code_counts += counts
            
            # —— 验证侧累计（注意取 val/* 键）
            acc_val.add({
                "total_loss": aeloss,
                "quant_loss": qloss,
                "g_loss":     log_dict_ae.get("val/g_loss"),
                "d_loss":     discloss,
                "nll_loss":   log_dict_ae.get("val/nll_loss"),
                "rec_loss":   log_dict_ae.get("val/rec_loss"),
                "p_loss":     log_dict_ae.get("val/p_loss"),
                "d_weight":   log_dict_ae.get("val/d_weight"),
                "disc_factor":log_dict_ae.get("val/disc_factor"),
                "logits_real":log_dict_disc.get("val/logits_real"),
                "logits_fake":log_dict_disc.get("val/logits_fake"),
            }, weight=self.batch_size)
            
    
            # # Store validation losses in history
            # val_metrics = {
            #     'total_loss': float(aeloss.detach().cpu()),
            #     'quant_loss': float(qloss.detach().cpu()),
            #     'g_loss': float(log_dict_ae.get('val/g_loss', torch.tensor(0.0)).detach().cpu()),
            #     'd_loss': float(discloss.detach().cpu()),
            #     # detailed component logs for CSV
            #     'nll_loss': float(log_dict_ae.get('val/nll_loss', torch.tensor(0.0)).detach().cpu()),
            #     'rec_loss': float(log_dict_ae.get('val/rec_loss', torch.tensor(0.0)).detach().cpu()),
            #     'p_loss': float(log_dict_ae.get('val/p_loss', torch.tensor(0.0)).detach().cpu()),
            #     'd_weight': float(log_dict_ae.get('val/d_weight', torch.tensor(0.0)).detach().cpu()),
            #     'disc_factor': float(log_dict_ae.get('val/disc_factor', torch.tensor(0.0)).detach().cpu()),
            #     'logits_real': float(log_dict_disc.get('val/logits_real', torch.tensor(0.0)).detach().cpu()),
            #     'logits_fake': float(log_dict_disc.get('val/logits_fake', torch.tensor(0.0)).detach().cpu()),
            # }
            # self._store_in_history(val_metrics, split="val")
            
            
            # Update progress bar with current metrics
            avg_psnr = sum(psnr_values) / max(1, len(psnr_values))
            avg_ssim = sum(ssim_values) / max(1, len(ssim_values))
            
            pbar.set_postfix({
                'valid_psnr': f"{avg_psnr:.4f}",
                'valid_ssim': f"{avg_ssim:.4f}",
            })
        
        # —— 整轮均值（一次性同步为 float）
        final_val = acc_val.mean_cpu()
        self._store_in_history(final_val, split="val")
        
        # Start to log metrics
        
        # Compute PSNR/SSIM metrics separately
        psnr_ssim_metrics = {
            'psnr_global': sum(psnr_values) / max(1, len(psnr_values)),
            'psnr_roi': sum(psnr_roi_values) / max(1, len(psnr_roi_values)) if psnr_roi_values else sum(psnr_values) / max(1, len(psnr_values)),
            'ssim_global': sum(ssim_values) / max(1, len(ssim_values)),
            'ssim_roi': sum(ssim_roi_values) / max(1, len(ssim_roi_values)) if ssim_roi_values else sum(ssim_values) / max(1, len(ssim_values)),
        }
        
        # Store PSNR/SSIM metrics to separate psnr_ssim history
        self._store_in_history(psnr_ssim_metrics, split="psnr_ssim")
        
        # 取出 usage，并把 perplexity/usagenorm 写进 history，然后交给 logger
        counts_np = self._finalize_val_code_counts(normalize=False, as_numpy=True)  # 长度=n_embed
        
        # 写统计量到 history（保留你已有的键）
        pp, un = self._stats_from_counts(torch.tensor(counts_np))
        self._store_in_history(
            {"codebook_perplexity": pp, "codebook_usage_norm": un},
            split="codebook_stats"
        )
        
        # 把 usage 传给 logger（见下方 logger.push_codebook_usage）
        self.logger.push_codebook_usage(step=int(self.global_step), usage_counts=counts_np)
        
        # Save checkpoint with validation metrics
        avg_psnr = sum(psnr_values) / max(1, len(psnr_values))
        avg_ssim = sum(ssim_values) / max(1, len(ssim_values))
        self.logger.save_checkpoint(
            model=self.model,
            current_step=step,
            current_psnr=float(avg_psnr),
            current_valid_g_loss=float(final_val["g_loss"]),
            optimizer=self.opt_ae,
            scheduler=self.scheduler
        )
        
        # Log metrics to CSV (combined train and val data)
        self.logger.log_metrics_from_history(
            history=self.history,
            val_every=1,  # Validation is already averaged
            current_step=self.global_step,
            current_epoch=epoch,  # Use actual epoch
            lr=self.opt_ae.param_groups[0]['lr']
        )
        
        # Create metrics plot after validation
        self.logger.plot_metrics()
            
        # Create reconstruction comparison plot
        # if hasattr(self, '_last_val_batch'):
        #     self.logger.plot_reconstruction_comparison(
        #         original=self._last_val_batch['original'],
        #         reconstructed=self._last_val_batch['reconstructed'],
        #         current_step=step,
        #         roi=self._last_val_batch.get('roi'),
        #         num_samples=4
        #     )
        
        if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            if hasattr(self, "_last_val_batch") and isinstance(self._last_val_batch, dict):
                self.logger.plot_reconstruction_comparison(
                    original=self._last_val_batch["original"],
                    reconstructed=self._last_val_batch["reconstructed"],
                    roi=self._last_val_batch.get("roi", None),
                    current_step=int(self.global_step),
                    num_samples=4,             
                )
        # 用完可清标记，避免下次没存到就误触
        self._last_val_batch_saved = False
            
        # Clear validation history after logging to prevent accumulation
        self.reset_val_history()

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
            max_steps: int = 100000, val_every: int = 1000) -> None:
        """
        Fit the model using epochs but controlled by global steps
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            max_steps: Maximum number of training steps
            val_every: Run validation every N steps (also saves metrics and checkpoints)
        """
        print(f"Starting training for max {max_steps} steps")
        print(f"Discriminator starts at step {self.loss_fn.discriminator_iter_start}")
        print(f"Validation every {val_every} steps (metrics and checkpoints saved during validation)")
        
        epoch = 0
        while self.global_step < max_steps:
            epoch += 1
            print(f"\n=== Epoch {epoch} (Global Step {self.global_step}) ===")
            
            # Train one epoch (will stop early if max_steps reached)
            # Validation is now handled within train_one_epoch based on val_every
            self.train_one_epoch(train_loader, epoch, max_steps, val_every, val_loader)
            
            # Check if we've reached max steps
            if self.global_step >= max_steps:
                break
        
        # Final logging and cleanup
        if self.logger is not None:
            # No CSV logging here - only log during validation
            
            # Create final plots
            self.logger.plot_metrics()
            
            # Save final checkpoint
            self.logger.save_checkpoint(
                model=self.model,
                current_step=self.global_step,
                optimizer=self.opt_ae,
                scheduler=self.scheduler
            )
            
            # Save training configuration
            config = {
                'model_type': 'VQGAN',
                'max_steps': max_steps,
                'learning_rate': self.opt_ae.param_groups[0]['lr'],
                'batch_size': train_loader.batch_size,
                'val_every': val_every,
                'final_step': self.global_step,
                'final_epoch': epoch
            }
            self.logger.save_training_config(config)
        
        print(f"Training completed at step {self.global_step} (Epoch {epoch})")
        if self.logger is not None:
            print(f"Results saved to: {self.logger.get_log_directory()}") 