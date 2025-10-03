import os
import csv
import json
import shutil
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple, Union
from pathlib import Path
from collections import OrderedDict

try:
    import torch
    import matplotlib
    matplotlib.use('Agg')  # 设置非交互式后端，避免Qt错误
    import matplotlib.pyplot as plt
    import numpy as np
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: torch, matplotlib, or numpy not available. Some functionality may be limited.")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Warning: pandas not available. CSV reading will use fallback method.")

from .psnr_utils import compute_psnr
from .ssim_utils import compute_ssim


class MedVQGANLogger:
    """
    Comprehensive logger for med_vqgan training with metrics tracking, visualization, and checkpoint management.
    """
    
    def __init__(self, main_path: str = "../../med_vqgan_output"):
        self.MAIN_PATH = Path(main_path).resolve()
        self.SUB_PATH = self.MAIN_PATH / "logs" / datetime.now().strftime("%Y-%m-%d-%H-%M")
        
        # Create directories
        self.SUB_PATH.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir = self.SUB_PATH / "checkpoints"
        self.checkpoints_dir.mkdir(exist_ok=True)
        self.reconstructions_dir = self.SUB_PATH / "reconstructions"
        self.reconstructions_dir.mkdir(exist_ok=True)
        
        # Set Metrics variables
        self.current_step = 0
        self.current_epoch = 0
        self.current_lr = 0.0
        self.current_train_loss = 0.0
        self.current_valid_loss = 0.0
        self.current_train_g_loss = 0.0
        self.current_valid_g_loss = 0.0
        self.current_train_d_loss = 0.0
        self.current_valid_d_loss = 0.0
        self.current_train_quant_loss = 0.0
        self.current_valid_quant_loss = 0.0
        self.current_train_nll_loss = 0.0
        self.current_valid_nll_loss = 0.0
        self.current_train_rec_loss = 0.0
        self.current_valid_rec_loss = 0.0
        self.current_train_p_loss = 0.0
        self.current_valid_p_loss = 0.0
        self.current_train_d_weight = 0.0
        self.current_valid_d_weight = 0.0
        self.current_train_disc_factor = 0.0
        self.current_valid_disc_factor = 0.0
        self.current_train_logits_real = 0.0
        self.current_valid_logits_real = 0.0
        self.current_train_logits_fake = 0.0
        self.current_valid_logits_fake = 0.0
        
        # init Calculated metrics
        self.current_train_g_disc = 0.0
        self.current_valid_g_disc = 0.0
        
        # init PSNR/SSIM metrics
        self.current_psnr_global = 0.0
        self.current_psnr_roi = 0.0
        self.current_ssim_global = 0.0
        self.current_ssim_roi = 0.0
        
        # init Codebook stats
        self.current_codebook_perplexity = 0.0
        self.current_codebook_usage_norm = 0.0
        
        # Initialize tracking variables
        self.best_psnr = -float('inf')
        self.best_valid_g_loss = float('inf')
        self.best_psnr_step = 0
        self.best_valid_g_loss_step = 0
        
        # Initialize codebook usage tracking (sliding window in memory)
        self.codebook_usage_history: "OrderedDict[int, dict]" = OrderedDict()
        self.max_usage_snapshots = 10  # 只保留最近N次valid的usage
        
        # Metrics CSV file path
        self.metrics_csv_path = self.SUB_PATH / "metrics.csv"
        self._init_metrics_csv()
        
        # Create root-level copies for easy access
        self.root_metrics_csv = self.MAIN_PATH / "metrics.csv"
        self.root_metrics_plot = self.MAIN_PATH / "metrics_figure.png"
        
        print(f"Logger initialized. Output directory: {self.SUB_PATH}")
    
    def _init_metrics_csv(self):
        """Initialize the metrics CSV file with headers."""
        
        headers = [
            'step', 'epoch',
            'train_loss', 'valid_loss',
            'train_g_loss', 'valid_g_loss',
            'train_d_loss', 'valid_d_loss',
            'train_quant_loss', 'valid_quant_loss',
            'train_nll_loss', 'valid_nll_loss',
            'train_rec_loss', 'valid_rec_loss',
            'train_p_loss', 'valid_p_loss',
            'train_d_weight', 'valid_d_weight',
            'train_disc_factor', 'valid_disc_factor',
            'train_logits_real', 'valid_logits_real',
            'train_logits_fake', 'valid_logits_fake',
            'codebook_perplexity', 'codebook_usage_norm',
            'train_g_disc', 'valid_g_disc',
            'psnr_global', 'psnr_roi', 'ssim_global', 'ssim_roi',
            'lr'
        ]
        
        with open(self.metrics_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
    
    def push_codebook_usage(self, step: int, usage_counts):
        """接收 valid 结束的 usage（每个 code 的使用次数）。"""
        # 统一成一维 np.ndarray(float64)，便于后续 plt.hist
        if hasattr(usage_counts, "detach"):
            usage_counts = usage_counts.detach().cpu().numpy()
        usage = np.asarray(usage_counts).reshape(-1)

        # 守护：过滤负值/非数
        usage = np.nan_to_num(usage, nan=0.0, posinf=0.0, neginf=0.0)
        usage[usage < 0] = 0.0

        self.codebook_usage_history[int(step)] = {"usage": usage}
        # 滚动窗口
        while len(self.codebook_usage_history) > self.max_usage_snapshots:
            self.codebook_usage_history.popitem(last=False)  # 删除最旧
    
    def log_metrics_from_history(self, history: Dict[str, List[float]], val_every: int = 1, 
                                current_step: int = 0, current_epoch: int = 0, 
                                lr: float = 0.0) -> None:
        """
        Log metrics from history data to CSV file.
        history 结构:
        {
            "train": {"total_loss": [..], "g_loss":[..], ...},
            "val":   {"total_loss": [..], "g_loss":[..], ...},
            "psnr_ssim": {"psnr_global":[..], "psnr_roi":[..], "ssim_global":[..], "ssim_roi":[..]},
            "codebook_stats": {"codebook_perplexity":[..], "codebook_usage_norm":[..]}
        }
        Args:
            history: Dict :["train": Dict[str: List[float]], "val": Dict[str: List[float]], "psnr_ssim": Dict[str: List[float]], "codebook_stats":  Dict[str: List[float]]]
            val_every: Validation frequency (for windowing)
            current_step: Current training step
            current_epoch: Current epoch
            lr: Current learning rate
        """
        if not history:
            return
            
        # Calculate average metrics for the validation period
        # history is a dict of lists, each key uses its own length for windowing
        def safe_mean_split(split: str, key: str | None, default: float = 0.0) -> float:
            """在指定 split 下取某key的列表求均值"""
            d = history.get(split, {})
            values = d.get(key, [])
            if not values:
                return default
            # 过滤非数值（极端容错）
            values = [float(v) for v in values if v is not None]
            return float(np.mean(values)) if values else default
        
        # Calculate averages from history
        # Training metrics (from history)
        self.current_train_loss = safe_mean_split("train","total_loss")
        self.current_train_g_loss = safe_mean_split("train","g_loss")
        self.current_train_d_loss = safe_mean_split("train","d_loss")
        self.current_train_quant_loss = safe_mean_split("train","quant_loss")
        self.current_train_nll_loss = safe_mean_split("train","nll_loss")
        self.current_train_rec_loss = safe_mean_split("train","rec_loss")
        self.current_train_p_loss = safe_mean_split("train","p_loss")
        self.current_train_d_weight = safe_mean_split("train","d_weight")
        self.current_train_disc_factor = safe_mean_split("train","disc_factor")
        self.current_train_logits_real = safe_mean_split("train","logits_real")
        self.current_train_logits_fake = safe_mean_split("train","logits_fake")
        
        # Validation metrics (from history)
        self.current_valid_loss = safe_mean_split("val","total_loss")
        self.current_valid_g_loss = safe_mean_split("val","g_loss")
        self.current_valid_d_loss = safe_mean_split("val","d_loss")
        self.current_valid_quant_loss = safe_mean_split("val","quant_loss")
        self.current_valid_nll_loss = safe_mean_split("val","nll_loss")
        self.current_valid_rec_loss = safe_mean_split("val","rec_loss")
        self.current_valid_p_loss = safe_mean_split("val","p_loss")
        self.current_valid_d_weight = safe_mean_split("val","d_weight")
        self.current_valid_disc_factor = safe_mean_split("val","disc_factor")
        self.current_valid_logits_real = safe_mean_split("val","logits_real")
        self.current_valid_logits_fake = safe_mean_split("val","logits_fake")
        
        # Compute g_disc = total_loss - nll_loss - quant_loss
        self.current_train_g_disc = self.current_train_loss - self.current_train_nll_loss - self.current_train_quant_loss
        self.current_valid_g_disc = self.current_valid_loss - self.current_valid_nll_loss - self.current_valid_quant_loss
        
        # PSNR/SSIM metrics
        self.current_psnr_global = safe_mean_split("psnr_ssim","psnr_global")
        self.current_psnr_roi = safe_mean_split("psnr_ssim","psnr_roi")
        self.current_ssim_global = safe_mean_split("psnr_ssim","ssim_global")
        self.current_ssim_roi = safe_mean_split("psnr_ssim","ssim_roi")
        
        # Codebook stats
        self.current_codebook_perplexity = safe_mean_split("codebook_stats","codebook_perplexity")
        self.current_codebook_usage_norm = safe_mean_split("codebook_stats","codebook_usage_norm")
        
        # Store values in logger class for internal tracking
        self.current_step = current_step
        self.current_epoch = current_epoch
        self.current_lr = lr
        
        # Write to CSV using stored internal variables
        row = [
            self.current_step, self.current_epoch, 
            self.current_train_loss, self.current_valid_loss,
            self.current_train_g_loss, self.current_valid_g_loss,
            self.current_train_d_loss, self.current_valid_d_loss,
            self.current_train_quant_loss, self.current_valid_quant_loss,
            self.current_train_nll_loss, self.current_valid_nll_loss,
            self.current_train_rec_loss, self.current_valid_rec_loss,
            self.current_train_p_loss, self.current_valid_p_loss,
            self.current_train_d_weight, self.current_valid_d_weight,
            self.current_train_disc_factor, self.current_valid_disc_factor,
            self.current_train_logits_real, self.current_valid_logits_real,
            self.current_train_logits_fake, self.current_valid_logits_fake,
            self.current_codebook_perplexity, self.current_codebook_usage_norm,
            self.current_train_g_disc, self.current_valid_g_disc,
            self.current_psnr_global, self.current_psnr_roi, 
            self.current_ssim_global, self.current_ssim_roi, 
            self.current_lr
        ]
        
        with open(self.metrics_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
        
        # Create root-level copy for easy access
        import shutil
        shutil.copy2(self.metrics_csv_path, self.root_metrics_csv)
    
    # def get_current_metrics_dict(self) -> Dict[str, float]:
    #     """
    #     Get current step's metrics as a dictionary.
        
    #     Returns:
    #         Dictionary containing all current metric values
    #     """
    #     return {
    #         'step': getattr(self, 'current_step', 0),
    #         'epoch': getattr(self, 'current_epoch', 0),
    #         'train_loss': getattr(self, 'current_train_loss', 0.0),
    #         'valid_loss': getattr(self, 'current_valid_loss', 0.0),
    #         'train_g_loss': getattr(self, 'current_train_g_loss', 0.0),
    #         'valid_g_loss': getattr(self, 'current_valid_g_loss', 0.0),
    #         'train_d_loss': getattr(self, 'current_train_d_loss', 0.0),
    #         'valid_d_loss': getattr(self, 'current_valid_d_loss', 0.0),
    #         'train_quant_loss': getattr(self, 'current_train_quant_loss', 0.0),
    #         'valid_quant_loss': getattr(self, 'current_valid_quant_loss', 0.0),
    #         'train_nll_loss': getattr(self, 'current_train_nll_loss', 0.0),
    #         'valid_nll_loss': getattr(self, 'current_valid_nll_loss', 0.0),
    #         'train_rec_loss': getattr(self, 'current_train_rec_loss', 0.0),
    #         'valid_rec_loss': getattr(self, 'current_valid_rec_loss', 0.0),
    #         'train_p_loss': getattr(self, 'current_train_p_loss', 0.0),
    #         'valid_p_loss': getattr(self, 'current_valid_p_loss', 0.0),
    #         'train_d_weight': getattr(self, 'current_train_d_weight', 0.0),
    #         'valid_d_weight': getattr(self, 'current_valid_d_weight', 0.0),
    #         'train_disc_factor': getattr(self, 'current_train_disc_factor', 0.0),
    #         'valid_disc_factor': getattr(self, 'current_valid_disc_factor', 0.0),
    #         'train_logits_real': getattr(self, 'current_train_logits_real', 0.0),
    #         'valid_logits_real': getattr(self, 'current_valid_logits_real', 0.0),
    #         'train_logits_fake': getattr(self, 'current_train_logits_fake', 0.0),
    #         'valid_logits_fake': getattr(self, 'current_valid_logits_fake', 0.0),
    #         'codebook_perplexity': getattr(self, 'current_codebook_perplexity', 0.0),
    #         'codebook_usage_norm': getattr(self, 'current_codebook_usage_norm', 0.0),
    #         'train_g_disc': getattr(self, 'current_train_g_disc', 0.0),
    #         'valid_g_disc': getattr(self, 'current_valid_g_disc', 0.0),
    #         'psnr_global': getattr(self, 'current_psnr_global', 0.0),
    #         'psnr_roi': getattr(self, 'current_psnr_roi', 0.0),
    #         'ssim_global': getattr(self, 'current_ssim_global', 0.0),
    #         'ssim_roi': getattr(self, 'current_ssim_roi', 0.0),
    #     }
    
    def plot_metrics(self, metrics_to_plot: List[str] = None) -> None:
        """
        两行布局（示意与你图一致）：
          - 第一行：左侧一张大图（跨两列）、右侧两张标准图
          - 第二行：四张标准图
        标准图统一高宽比 = 0.618 : 1（height : width）。
        要点：
          1) 第1图（大图）与第2图各自独立图例，且图例置于图内。
          2) 通过“绘制后调节位置”的方式，强制所有标准图严格 0.618 比例，避免出现一列高一列矮。
        """
        if not TORCH_AVAILABLE:
            print("Matplotlib not available. Skipping plotting.")
            return

        # 读取数据
        data = self._read_metrics_csv()
        if PANDAS_AVAILABLE and isinstance(data, pd.DataFrame):
            if data.empty:
                print("No metrics data available for plotting.")
                return
            steps = data['step'].values
            df = data
        else:
            if not data:
                print("No metrics data available for plotting.")
                return
            steps = [row['step'] for row in data]
            df = data

        # 规范化 step
        steps = [int(max(0, s)) for s in steps]

        # =============== 画布与网格（先用 GridSpec 摆位） ===============
        fig = plt.figure(figsize=(30, 12), constrained_layout=False)
        gs = fig.add_gridspec(
            nrows=2, ncols=4,
            width_ratios=[1.0, 1.0, 1.0, 1.0],
            height_ratios=[1.0, 1.0]
        )
        # 第一行
        ax1 = fig.add_subplot(gs[0, 0:2])  # 大图（跨两列）
        ax2 = fig.add_subplot(gs[0, 2])    # 标准图
        ax3 = fig.add_subplot(gs[0, 3])    # 标准图
        # 第二行
        ax4 = fig.add_subplot(gs[1, 0])    # 标准图
        ax5 = fig.add_subplot(gs[1, 1])    # 标准图
        ax6 = fig.add_subplot(gs[1, 2])    # 标准图
        ax7 = fig.add_subplot(gs[1, 3])    # 标准图

        # 便捷取列
        def get_data(metric):
            if PANDAS_AVAILABLE:
                return df[metric].values if metric in df.columns else []
            else:
                return [row.get(metric, 0) for row in data if metric in row]

        # ---------------- 1) 大图：损失总览（ax1） ----------------
        loss_metrics = [
            'train_loss', 'valid_loss',
            'train_d_loss', 'valid_d_loss',
            'train_rec_loss', 'valid_rec_loss',
            'train_p_loss', 'valid_p_loss',
            'train_quant_loss', 'valid_quant_loss',
            'train_g_disc', 'valid_g_disc'
        ]
        
        # 为每个指标类型分配颜色，train和valid使用相同颜色
        metric_colors = {
            'loss': 'blue',
            'd_loss': 'red', 
            'rec_loss': 'green',
            'p_loss': 'orange',
            'quant_loss': 'purple',
            'g_disc': 'brown'
        }
        
        for m in loss_metrics:
            vals = get_data(m)
            if len(vals) > 0:
                # 确定颜色：根据指标类型（使用精确匹配避免子字符串问题）
                if m in ['train_loss', 'valid_loss']:
                    color = metric_colors['loss']
                elif m in ['train_d_loss', 'valid_d_loss']:
                    color = metric_colors['d_loss']
                elif m in ['train_rec_loss', 'valid_rec_loss']:
                    color = metric_colors['rec_loss']
                elif m in ['train_p_loss', 'valid_p_loss']:
                    color = metric_colors['p_loss']
                elif m in ['train_quant_loss', 'valid_quant_loss']:
                    color = metric_colors['quant_loss']
                elif m in ['train_g_disc', 'valid_g_disc']:
                    color = metric_colors['g_disc']
                else:
                    color = 'gray'
                
                # train用实线，valid用虚线
                linestyle = '--' if m.startswith('valid_') else '-'
                ax1.plot(steps, vals, linewidth=1.5, label=m, alpha=0.9, color=color, linestyle=linestyle)
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Losses')
        ax1.grid(True, alpha=0.3)
        # 图例置于图内（独立，不与 ax2 共享）
        ax1.legend(loc='upper right', fontsize=8, frameon=True, framealpha=0.85)

        # -------------- 2) 近期损失（ax2，独立图例且置内） --------------
        # 显示最晚几条，至多8条
        max_display = min(8, len(steps))
        if max_display > 0:
            start = max(0, len(steps) - max_display)
            recent_steps = steps[start:]
            recent_vals_dict = {}  # 存储每个指标的最近值
            
            for m in loss_metrics:
                vals = get_data(m)
                if len(vals) > start:
                    recent_vals_dict[m] = vals[start:]
            
            # 绘制所有有数据的指标
            for m, vals in recent_vals_dict.items():
                # 确定颜色：根据指标类型（与第一个图保持一致，使用精确匹配）
                if m in ['train_loss', 'valid_loss']:
                    color = metric_colors['loss']
                elif m in ['train_d_loss', 'valid_d_loss']:
                    color = metric_colors['d_loss']
                elif m in ['train_rec_loss', 'valid_rec_loss']:
                    color = metric_colors['rec_loss']
                elif m in ['train_p_loss', 'valid_p_loss']:
                    color = metric_colors['p_loss']
                elif m in ['train_quant_loss', 'valid_quant_loss']:
                    color = metric_colors['quant_loss']
                elif m in ['train_g_disc', 'valid_g_disc']:
                    color = metric_colors['g_disc']
                else:
                    color = 'gray'
                
                # train用实线，valid用虚线
                linestyle = '--' if m.startswith('valid_') else '-'
                ax2.plot(recent_steps, vals, linewidth=1.5, label=m, alpha=0.9, color=color, linestyle=linestyle)
        
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Loss')
        ax2.set_title(f'Recent Losses (Last {max_display} Records)')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='best', fontsize=6, frameon=True, framealpha=0.85)

        # -------------- 3) PSNR/SSIM（双轴，ax3） --------------
        psnr_g = get_data('psnr_global')
        psnr_r = get_data('psnr_roi')
        ssim_g = get_data('ssim_global')
        ssim_r = get_data('ssim_roi')
        if len(psnr_g) > 0:
            ax3_t = ax3.twinx()
            # PSNR用蓝色，SSIM用红色
            ax3.plot(steps, psnr_g, '-', linewidth=1.5, label='PSNR Global', alpha=0.9, color='blue')
            ax3.plot(steps, psnr_r, '--', linewidth=1.5, label='PSNR ROI', alpha=0.9, color='blue')
            ax3_t.plot(steps, ssim_g, '-', linewidth=1.5, label='SSIM Global', alpha=0.9, color='red')
            ax3_t.plot(steps, ssim_r, '--', linewidth=1.5, label='SSIM ROI', alpha=0.9, color='red')
            ax3.set_xlabel('Step')
            ax3.set_ylabel('PSNR (dB)')
            ax3_t.set_ylabel('SSIM')
            ax3.set_title('Validation PSNR & SSIM')
            ax3.grid(True, alpha=0.3)
            l1, lb1 = ax3.get_legend_handles_labels()
            l2, lb2 = ax3_t.get_legend_handles_labels()
            ax3.legend(l1 + l2, lb1 + lb2, loc='upper left', fontsize=8, frameon=True, framealpha=0.85)

        # -------------- 4) 学习率（ax4） --------------
        lr = get_data('lr')
        lr_d = get_data('lr_d')  # 若没有可忽略
        if len(lr) > 0:
            ax4.plot(steps, lr, '-', linewidth=1.5, label='LR AE', alpha=0.9, color='blue')
        if len(lr_d) > 0:
            ax4.plot(steps, lr_d, '-', linewidth=1.5, label='LR Disc', alpha=0.9, color='red')
        ax4.set_xlabel('Step')
        ax4.set_ylabel('LR')
        ax4.set_title('Learning Rates')
        ax4.grid(True, alpha=0.3)
        ax4.set_yscale('log')
        if len(lr) + len(lr_d) > 0:
            ax4.legend(loc='upper right', fontsize=8, frameon=True, framealpha=0.85)

        # -------------- 5) 对抗权重和判别器输出（双轴，ax5） --------------
        train_d_weight = get_data('train_d_weight')
        valid_d_weight = get_data('valid_d_weight')
        train_logits_real = get_data('train_logits_real')
        train_logits_fake = get_data('train_logits_fake')
        valid_logits_real = get_data('valid_logits_real')
        valid_logits_fake = get_data('valid_logits_fake')
        
        ax5_t = ax5.twinx()
        
        # 定义颜色方案：train和valid使用相同颜色
        d_weight_color = 'blue'      # d_weight 用蓝色
        logits_real_color = 'green'  # logits_real 用绿色
        logits_fake_color = 'orange' # logits_fake 用橙色
        
        # 左轴：d_weight
        if len(train_d_weight) > 0:
            ax5.plot(steps, train_d_weight, linewidth=1.5, label='Train d_weight', alpha=0.9, color=d_weight_color, linestyle='-')
        if len(valid_d_weight) > 0:
            ax5.plot(steps, valid_d_weight, linewidth=1.5, label='Valid d_weight', alpha=0.9, color=d_weight_color, linestyle='--')
        
        # 右轴：logits
        if len(train_logits_real) > 0:
            ax5_t.plot(steps, train_logits_real, linewidth=1.5, label='Train logits_real', alpha=0.9, color=logits_real_color, linestyle='-')
        if len(train_logits_fake) > 0:
            ax5_t.plot(steps, train_logits_fake, linewidth=1.5, label='Train logits_fake', alpha=0.9, color=logits_fake_color, linestyle='-')
        if len(valid_logits_real) > 0:
            ax5_t.plot(steps, valid_logits_real, linewidth=1.5, label='Valid logits_real', alpha=0.9, color=logits_real_color, linestyle='--')
        if len(valid_logits_fake) > 0:
            ax5_t.plot(steps, valid_logits_fake, linewidth=1.5, label='Valid logits_fake', alpha=0.9, color=logits_fake_color, linestyle='--')
        
        ax5.set_xlabel('Step')
        ax5.set_ylabel('d_weight')
        ax5_t.set_ylabel('Discriminator Logits')
        ax5.set_title('Discriminator Weight & Logits')
        ax5.grid(True, alpha=0.3)
        l1, lb1 = ax5.get_legend_handles_labels()
        l2, lb2 = ax5_t.get_legend_handles_labels()
        if l1 or l2:
            ax5.legend(l1 + l2, lb1 + lb2, loc='upper left', fontsize=7, frameon=True, framealpha=0.85)

        # -------------- 6) 码本使用直方图（ax6） --------------
        try:
            if self.codebook_usage_history:
                # 收集所有快照的 usage，并做规整
                usage_list = []
                for step, pack in self.codebook_usage_history.items():
                    u = pack.get("usage", None)
                    if u is None:
                        continue
                    u = np.asarray(u).reshape(-1).astype(np.float64, copy=False)
                    u = np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
                    u[u < 0] = 0.0
                    usage_list.append(u)
                    
                if len(usage_list) == 0:
                    ax6.text(0.5, 0.5, 'No usage data', ha='center', va='center', transform=ax6.transAxes)
                    ax6.set_title('Code Usage Histogram (All Valid Snapshots)')
                else:
                    # 断言所有快照的 codebook 大小一致
                    n_codes = {arr.size for arr in usage_list}
                    if len(n_codes) != 1:
                        ax6.text(0.5, 0.5, 'Inconsistent codebook size', ha='center', va='center', transform=ax6.transAxes)
                        ax6.set_title('Code Usage Histogram (All Valid Snapshots)')
                    else:
                        # 合计各 code 的使用次数（逐元素求和）
                        combined = np.add.reduce(usage_list)  # shape = [n_embed]

                        # 直方图（全 0 或常数特殊处理）
                        umin, umax = float(combined.min()), float(combined.max())
                        bins = 1 if umin == umax else 50
                        ax6.hist(combined, bins=bins, alpha=0.75, edgecolor='black', linewidth=0.5, density=False)
                        mean_u = float(np.mean(combined))
                        med_u  = float(np.median(combined))
                        ax6.axvline(mean_u, linestyle='--', linewidth=2, label=f'Mean: {mean_u:.2f}')
                        ax6.axvline(med_u,  linestyle='--', linewidth=2, label=f'Median: {med_u:.2f}')
                        ax6.set_xlabel('Aggregated Code Usage Count')
                        ax6.set_ylabel('Frequency (#Codes)')
                        ax6.set_title('Code Usage Histogram (All Valid Snapshots)')
                        ax6.grid(True, alpha=0.3)
                        ax6.legend(loc='upper right', fontsize=8, frameon=True, framealpha=0.85)
            else:
                ax6.text(0.5, 0.5, 'No usage history', ha='center', va='center', transform=ax6.transAxes)
                ax6.set_title('Code Usage Histogram')
        except Exception as e:
            ax6.text(0.5, 0.5, f'Error: {str(e)[:50]}...', ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Code Usage Histogram')

        # -------------- 7) 码本健康（双轴，ax7） --------------
        perplex = get_data('codebook_perplexity')
        use_norm = get_data('codebook_usage_norm')
        if len(perplex) > 0:
            ax7_t = ax7.twinx()
            ax7.plot(steps, perplex, linewidth=1.5, label='Perplexity', alpha=0.9, color='blue')
            if len(use_norm) > 0:
                ax7_t.plot(steps, use_norm, linewidth=1.5, label='UsageNorm', alpha=0.9, color='red')
            ax7.set_xlabel('Step')
            ax7.set_ylabel('Perplexity')
            ax7_t.set_ylabel('UsageNorm')
            ax7.set_title('Codebook Trends')
            ax7.grid(True, alpha=0.3)
            l1, lb1 = ax7.get_legend_handles_labels()
            l2, lb2 = ax7_t.get_legend_handles_labels()
            ax7.legend(l1 + l2, lb1 + lb2, loc='upper left', fontsize=8, frameon=True, framealpha=0.85)

        # =============== 关键：强制标准图为 0.618:1，并保持两行一致 ===============
        # 先绘制，让 Matplotlib 计算出当前每个轴的 bbox，再按宽度回推目标高度
        fig.canvas.draw()
        target_ratio = 0.618  # height / width
        std_axes = [ax2, ax3, ax4, ax5, ax6, ax7]

        # 以每个轴当前宽度计算目标高度；保持 x0 不变，以“顶部对齐”为原则回算 y0，保证两行对齐观感一致
        for ax in std_axes:
            bbox = ax.get_position()  # Figure 坐标 [0,1]
            x0, y0, w, h = bbox.x0, bbox.y0, bbox.width, bbox.height
            new_h = w * target_ratio
            # 顶部对齐：保持 y1 不动
            y1 = y0 + h
            new_y0 = y1 - new_h
            ax.set_position([x0, new_y0, w, new_h])

        # 轻微边距与间距（避免 tight_layout 破坏我们手动设定）
        fig.subplots_adjust(left=0.05, right=0.98, top=0.96, bottom=0.08, wspace=0.25, hspace=0.25)

        # 统一 x 轴刻度（以 step 为横轴的图；ax6 除外）
        for ax in [ax1, ax2, ax3, ax4, ax5, ax7]:
            if len(steps) > 0:
                mn, mx = min(steps), max(steps)
                rng = mx - mn
                pad = max(rng * 0.05, 2)
                left = max(0, mn - pad)
                if left == 0 and mn == 0:
                    left = -pad * 0.5
                ax.set_xlim(left=left, right=mx + pad)

                start = mn
                if mx <= 10:
                    ticks = list(range(start, mx + 1, 1))
                elif mx <= 100:
                    ticks = list(range(start, mx + 1, 10))
                elif mx <= 1000:
                    ticks = list(range(start, mx + 1, 100))
                else:
                    ticks = list(range(start, mx + 1, max(1, mx // 10)))
                if start not in ticks:
                    ticks = [start] + ticks
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(int(x)) for x in ticks])
            else:
                ax.set_xlim(left=-0.5, right=0.5)

        # 保存
        out_path1 = self.SUB_PATH / "metrics_figure.png"
        plt.savefig(out_path1, dpi=300, bbox_inches='tight', pad_inches=0.2)
        plt.savefig(self.root_metrics_plot, dpi=300, bbox_inches='tight', pad_inches=0.2)
        plt.close()

        # print(f"Metrics figure saved to: {out_path1}")
        # print(f"Metrics figure saved to: {self.root_metrics_plot}")



    
    def _read_metrics_csv(self) -> Union['pd.DataFrame', List[Dict]]:
        """Read metrics CSV file into a pandas DataFrame or list of dicts."""
        if PANDAS_AVAILABLE:
            return pd.read_csv(self.metrics_csv_path)
        else:
            # Fallback to manual CSV reading
            data = []
            with open(self.metrics_csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Convert string values to appropriate types
                    for key, value in row.items():
                        if key in ['step', 'epoch']:
                            row[key] = int(value) if value else 0
                        elif key in ['train_loss', 'valid_loss', 'train_g_loss', 'valid_g_loss', 
                                   'train_d_loss', 'valid_d_loss', 'train_logits_real', 'valid_logits_real',
                                   'train_logits_fake', 'valid_logits_fake',
                                   'train_quant_loss', 'valid_quant_loss',
                                   'train_nll_loss', 'valid_nll_loss',
                                   'train_rec_loss', 'valid_rec_loss',
                                   'train_p_loss', 'valid_p_loss',
                                   'train_d_weight', 'valid_d_weight',
                                   'train_disc_factor', 'valid_disc_factor',
                                   'codebook_perplexity', 'codebook_usage_norm',
                                   'train_g_disc', 'valid_g_disc',
                                   'psnr_global', 'psnr_roi', 
                                   'ssim_global', 'ssim_roi', 'lr']:
                            row[key] = float(value) if value else 0.0
                    data.append(row)
            return data
    
    def save_checkpoint(self, model: torch.nn.Module, current_step: int, 
                       current_psnr: float = None, current_valid_g_loss: float = None,
                       optimizer: torch.optim.Optimizer = None, 
                       scheduler: Any = None) -> None:
        """
        Save model checkpoints based on performance metrics.
        
        Args:
            model: The model to save
            current_step: Current training step
            current_psnr: Current PSNR value
            current_valid_g_loss: Current validation generator loss
            optimizer: Optimizer state (optional)
            scheduler: Scheduler state (optional)
        """
        if not TORCH_AVAILABLE:
            print("Torch not available. Cannot save checkpoints.")
            return
        checkpoint_data = {
            'model_state_dict': model.state_dict(),
            'step': current_step,
            'timestamp': datetime.now().isoformat()
        }
        
        if optimizer is not None:
            checkpoint_data['optimizer_state_dict'] = optimizer.state_dict()
        if scheduler is not None:
            # Only save state_dict if the scheduler has one (PyTorch schedulers)
            if hasattr(scheduler, 'state_dict'):
                checkpoint_data['scheduler_state_dict'] = scheduler.state_dict()
            else:
                # For custom schedulers, save the scheduler object itself
                checkpoint_data['scheduler'] = scheduler
        
        # Always save last checkpoint
        last_ckpt_path = self.checkpoints_dir / "last.ckpt"
        torch.save(checkpoint_data, last_ckpt_path)
        # print(f"Last checkpoint saved: {last_ckpt_path}")
        
        # Save best PSNR checkpoint
        if current_psnr is not None and current_psnr > self.best_psnr:
            self.best_psnr = current_psnr
            self.best_psnr_step = current_step
            
            # Remove previous best PSNR checkpoint
            for old_ckpt in self.checkpoints_dir.glob("best_psnr=*_step_*.ckpt"):
                old_ckpt.unlink()
            
            # Save new best PSNR checkpoint with actual PSNR value in name
            best_psnr_ckpt_path = self.checkpoints_dir / f"best_psnr={current_psnr:.4f}_step_{current_step}.ckpt"
            torch.save(checkpoint_data, best_psnr_ckpt_path)
            # print(f"Best PSNR checkpoint saved: {best_psnr_ckpt_path} (PSNR: {current_psnr:.4f})")
        
        # Save best validation generator loss checkpoint
        if current_valid_g_loss is not None and current_valid_g_loss < self.best_valid_g_loss:
            self.best_valid_g_loss = current_valid_g_loss
            self.best_valid_g_loss_step = current_step
            
            # Remove previous best validation generator loss checkpoint
            for old_ckpt in self.checkpoints_dir.glob("best_valid_g_loss=*_step_*.ckpt"):
                old_ckpt.unlink()
            
            # Save new best validation generator loss checkpoint with actual loss value in name
            best_g_loss_ckpt_path = self.checkpoints_dir / f"best_valid_g_loss={current_valid_g_loss:.4f}_step_{current_step}.ckpt"
            torch.save(checkpoint_data, best_g_loss_ckpt_path)
            # print(f"Best validation G loss checkpoint saved: {best_g_loss_ckpt_path} (Loss: {current_valid_g_loss:.4f})")
    
    def plot_reconstruction_comparison(self, original: torch.Tensor, reconstructed: torch.Tensor,
                                     current_step: int, roi: torch.Tensor = None,
                                     num_samples: int = 4) -> None:
        """
        Plot reconstruction comparison between original and reconstructed images.
        Fast version without PSNR/SSIM calculation for better performance.
        
        Args:
            original: Original images tensor [B, C, H, W]
            reconstructed: Reconstructed images tensor [B, C, H, W]
            current_step: Current training step
            roi: Optional ROI mask [B, C, H, W]
            num_samples: Number of samples to display
        """
        if not TORCH_AVAILABLE:
            print("Torch and matplotlib not available. Cannot create reconstruction plots.")
            return
            
        # Ensure tensors are on CPU and in [0, 1] range
        original = original.detach().cpu().clamp(0, 1)
        reconstructed = reconstructed.detach().cpu().clamp(0, 1)
        
        if roi is not None:
            roi = roi.detach().cpu()
        
        # Select samples to display (use first samples for consistent ordering)
        batch_size = min(original.shape[0], num_samples)
        indices = torch.arange(batch_size)  # Use first samples instead of random
        
        original_samples = original[indices]
        reconstructed_samples = reconstructed[indices]
        
        # Create visualization - 3 rows: original, reconstructed, difference
        fig, axes = plt.subplots(3, batch_size, figsize=(4*batch_size, 12))
        if batch_size == 1:
            axes = axes.reshape(-1, 1)
        
        for i in range(batch_size):
            # Original image
            orig_img = original_samples[i].permute(1, 2, 0).numpy()
            if orig_img.shape[2] == 1:
                orig_img = orig_img.squeeze(2)
            axes[0, i].imshow(orig_img, cmap='gray' if orig_img.ndim == 2 else None, vmin=0, vmax=1)
            axes[0, i].set_title(f"Original {i+1}")
            axes[0, i].axis('off')
            
            # Reconstructed image
            recon_img = reconstructed_samples[i].permute(1, 2, 0).numpy()
            if recon_img.shape[2] == 1:
                recon_img = recon_img.squeeze(2)
            axes[1, i].imshow(recon_img, cmap='gray' if recon_img.ndim == 2 else None, vmin=0, vmax=1)
            axes[1, i].set_title(f"Reconstructed {i+1}")
            axes[1, i].axis('off')
            
            # Difference image
            diff_img = torch.abs(original_samples[i] - reconstructed_samples[i])
            diff_img = diff_img.permute(1, 2, 0).numpy()
            if diff_img.shape[2] == 1:
                diff_img = diff_img.squeeze(2)
            im = axes[2, i].imshow(diff_img, cmap='hot')
            axes[2, i].set_title(f"Difference {i+1}")
            axes[2, i].axis('off')
            plt.colorbar(im, ax=axes[2, i], fraction=0.046, pad=0.04)
        
        plt.suptitle(f"Reconstruction Comparison - Step {current_step}", fontsize=16)
        plt.tight_layout()
        
        # Save plot with simplified name in reconstructions directory
        plot_path = self.reconstructions_dir / f"{current_step}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # print(f"Reconstruction comparison plot saved: {plot_path}")
    
    def get_log_directory(self) -> str:
        """Get the current log directory path."""
        return str(self.SUB_PATH)
    
    def get_checkpoint_directory(self) -> str:
        """Get the checkpoint directory path."""
        return str(self.checkpoints_dir)
    
    def get_reconstructions_directory(self) -> str:
        """Get the reconstructions directory path."""
        return str(self.reconstructions_dir)
    
    def cleanup_old_checkpoints(self, keep_last_n: int = 3) -> None:
        """
        Clean up old checkpoints, keeping only the most recent ones.
        
        Args:
            keep_last_n: Number of recent checkpoints to keep
        """
        checkpoint_files = list(self.checkpoints_dir.glob("*.ckpt"))
        if len(checkpoint_files) <= keep_last_n:
            return
        
        # Sort by modification time
        checkpoint_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # Keep the most recent ones
        files_to_keep = checkpoint_files[:keep_last_n]
        files_to_remove = checkpoint_files[keep_last_n:]
        
        for file_path in files_to_remove:
            file_path.unlink()
            # print(f"Removed old checkpoint: {file_path.name}")
    
    def save_training_config(self, config: Dict[str, Any]) -> None:
        """Save training configuration to JSON file."""
        config_path = self.SUB_PATH / "training_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        # print(f"Training config saved: {config_path}")
        
    
    def get_latest_codebook_usage(self) -> Optional[List[float]]:
        """
        Get the latest codebook usage histogram from memory.
        
        Returns:
            List of usage counts for each codebook entry, or None if no data available
        """
        if not self.codebook_usage_history:
            return None
        
        latest_step = max(self.codebook_usage_history.keys())
        latest_data = self.codebook_usage_history[latest_step]
        return latest_data.get('usage', None)
    
    def get_codebook_usage_stats(self) -> Dict[str, Any]:
        """
        Get codebook usage statistics from the latest data.
        
        Returns:
            Dictionary with usage statistics
        """
        if not self.codebook_usage_history:
            return {}
        
        latest_step = max(self.codebook_usage_history.keys())
        latest_data = self.codebook_usage_history[latest_step]
        
        return {
            'step': latest_step,
            'timestamp': latest_data.get('timestamp', ''),
            'total_codes': latest_data.get('total_codes', 0),
            'used_codes': latest_data.get('used_codes', 0),
            'usage_rate': latest_data.get('usage_rate', 0.0),
            'window_size': len(self.codebook_usage_history)
        }


# Convenience function for easy usage
def create_logger(main_path: str = "../../med_vqgan_output") -> MedVQGANLogger:
    """Create a new MedVQGANLogger instance."""
    return MedVQGANLogger(main_path)
