import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import argparse
import yaml
from typing import Optional, Dict, Any, Tuple
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.vqgan_pytorch import VQModel
from data.dataloader_brain import BrainNpzImageDataset
from models.vqgan_pytorch import create_vqgan_model
from models.trainers import BasicVQGANTrainer
from utils import create_logger

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def _to_device(x, device: torch.device):
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    return x


def _get_inputs(model: VQModel, batch: Any, image_key: str) -> torch.Tensor:
    if isinstance(batch, dict):
        return model.get_input(batch, image_key)
    # assume CHW or BCHW float tensor in [-1,1]
    x = batch
    if x.dim() == 3:
        x = x.unsqueeze(0)
    return x.float().contiguous()


def build_brain_loaders(root_dir: str,
                        batch_size: int = 8,
                        num_workers: int = 4,
                        modalities: Optional[list] = None,
                        drop_last: bool = True) -> Tuple[DataLoader, DataLoader]:
    """
    Build training and validation data loaders for brain MRI data.
    
    Args:
        root_dir: Path to the Brain/npy directory
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        modalities: List of modalities to use (e.g., ['T1c', 'T2w'])
        drop_last: Whether to drop the last incomplete batch
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    print(f"Building data loaders from: {root_dir}")
    print(f"Modalities: {modalities or 'All available'}")
    
    train_ds = BrainNpzImageDataset(root_dir=root_dir, modalities=modalities, phase='train')
    val_ds = BrainNpzImageDataset(root_dir=root_dir, modalities=modalities, phase='valid')
    
    print(f"Training samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=True if num_workers > 0 else False
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=max(1, num_workers // 2), 
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False
    )
    return train_loader, val_loader


def train_basic_vqgan(root_dir: str,
                      config_path: Optional[str] = None,
                      batch_size: Optional[int] = None,
                      num_workers: Optional[int] = None,
                      max_steps: Optional[int] = None,
                      learning_rate: Optional[float] = None,
                      modalities: Optional[list] = None,
                      loss_kwargs: Optional[Dict[str, Any]] = None,
                      experiment_name: Optional[str] = None,
                      val_every: Optional[int] = None,
                      device: Optional[str] = None,
                      resume_from: Optional[str] = None) -> None:
    """
    Train VQGAN for medical image reconstruction.
    
    Args:
        root_dir: Path to the Brain/npy directory
        config_path: Path to YAML configuration file (optional)
        batch_size: Batch size for training (overrides config)
        num_workers: Number of data loading workers (overrides config)
        max_steps: Maximum number of training steps (overrides config)
        learning_rate: Learning rate for training (overrides config)
        modalities: List of modalities to use (e.g., ['T1c', 'T2w'])
        loss_kwargs: Additional loss function parameters (overrides config)
        experiment_name: Name for the experiment (used for logging)
        val_every: Run validation every N steps (overrides config, also saves metrics and checkpoints)
        device: Device to use ('cuda', 'cpu', or None for auto)
        resume_from: Path to checkpoint to resume from
    """
    print("=" * 60)
    print("Medical VQGAN Training")
    print("=" * 60)
    
    # Load configuration
    if config_path is None:
        # Use default config path
        config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "basic_1ch_240x240.yaml")
    
    if not os.path.exists(config_path):
        raise ValueError(f"Configuration file not found: {config_path}")
    
    print(f"Loading configuration from: {config_path}")
    config = load_config(config_path)
    
    # Extract configuration values with overrides
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    data_config = config.get('data', {})
    
    # Training parameters (command line overrides config)
    final_batch_size = batch_size if batch_size is not None else data_config.get('params', {}).get('batch_size', 8)
    final_num_workers = num_workers if num_workers is not None else data_config.get('params', {}).get('num_workers', 4)
    final_max_steps = max_steps if max_steps is not None else training_config.get('max_steps', 100000)
    final_learning_rate = learning_rate if learning_rate is not None else training_config.get('base_learning_rate', 4.5e-06)
    final_val_every = val_every if val_every is not None else training_config.get('val_every', 1000)
    
    # Set device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Validate data directory
    if not os.path.exists(root_dir):
        raise ValueError(f"Data directory not found: {root_dir}")
    
    # Build data loaders
    print("\nBuilding data loaders...")
    train_loader, val_loader = build_brain_loaders(
        root_dir=root_dir, 
        batch_size=final_batch_size, 
        num_workers=final_num_workers, 
        modalities=modalities
    )

    # Build model from config
    print("\nBuilding VQGAN model from configuration...")
    model_params = model_config.get('params', {})
    ddconfig = model_params.get('ddconfig', {})
    
    model = create_vqgan_model(
        resolution=ddconfig.get('resolution', 240),
        in_channels=ddconfig.get('in_channels', 1),
        out_channels=ddconfig.get('out_ch', 1),
        ch=ddconfig.get('ch', 128),
        ch_mult=tuple(ddconfig.get('ch_mult', [1, 1, 2, 2, 4])),
        num_res_blocks=ddconfig.get('num_res_blocks', 2),
        attn_resolutions=tuple(ddconfig.get('attn_resolutions', [15])),
        z_channels=ddconfig.get('z_channels', 256),
        quantizer_type="vector",
        n_embed=model_params.get('n_embed', 1024),
        embed_dim=model_params.get('embed_dim', 256),
        beta=0.25,
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create logger
    print("\nSetting up logging...")
    logger = create_logger(
        main_path=f"../../med_vqgan_output"
    )
    print(f"Log directory: {logger.get_log_directory()}")

    # Loss configuration from config
    loss_config = training_config.get('loss_config', {}).get('params', {})
    default_loss_kwargs = {
        "disc_start": loss_config.get('disc_start', 10000),
        "codebook_weight": loss_config.get('codebook_weight', 1.0),
        "pixelloss_weight": loss_config.get('pixelloss_weight', 1.0),
        "disc_num_layers": loss_config.get('disc_num_layers', 3),
        "disc_in_channels": loss_config.get('disc_in_channels', 1),
        "disc_factor": loss_config.get('disc_factor', 1.0),
        "disc_weight": loss_config.get('disc_weight', 0.8),
        "perceptual_weight": loss_config.get('perceptual_weight', 1.0),
        "disc_loss": loss_config.get('disc_loss', 'hinge'),
    }
    
    # Merge with user-provided loss kwargs
    if loss_kwargs:
        default_loss_kwargs.update(loss_kwargs)
    
    print(f"Loss configuration: {default_loss_kwargs}")

    # Build trainer
    print("\nInitializing trainer...")
    trainer = BasicVQGANTrainer(
        model=model,
        image_key="image",
        learning_rate=final_learning_rate,
        loss_kwargs=default_loss_kwargs,
        device=torch.device(device),
        logger=logger
    )
    
    # Configure learning rate scheduler
    warm_up_steps = max(500, int(final_max_steps * 0.01))  # 1% of max steps, minimum 500
    scheduler_kwargs = {
        'warm_up_steps': warm_up_steps,  # Warm up for 3% of total steps
        'lr_min': final_learning_rate * 0.1,  # Minimum LR is 10% of base LR
        'lr_max': final_learning_rate,  # Maximum LR is the base LR
        'lr_start': final_learning_rate * 0.01,  # Start at 1% of base LR
        'max_decay_steps': final_max_steps,  # Decay over entire training
        'verbosity_interval': 0  # Print LR every 1000 steps
    }
    
    # Initialize loss function and optimizers
    trainer._initialize_loss_and_optimizers(
        loss_kwargs=default_loss_kwargs,
        learning_rate=final_learning_rate,
        disc_learning_rate=None,  # Use same as learning_rate
        scheduler_kwargs=scheduler_kwargs
    )
    
    # Resume from checkpoint if specified
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        # Note: Resume functionality would need to be implemented in BasicVQGANTrainer
        # For now, we'll just print a message
        print("Resume functionality not yet implemented in BasicVQGANTrainer")
    
    # Print training configuration
    print("\nTraining Configuration:")
    print(f"  Max steps: {final_max_steps:,}")
    print(f"  Learning rate: {final_learning_rate:.2e}")
    print(f"  Batch size: {final_batch_size}")
    print(f"  Validation every: {final_val_every:,} steps (metrics and checkpoints saved during validation)")
    print(f"  Discriminator starts at: {default_loss_kwargs['disc_start']:,} steps")
    print(f"  Scheduler: LambdaWarmUpCosineScheduler")
    print(f"    - Warm up steps: {warm_up_steps:,} (3% of {final_max_steps:,} total steps)")
    print(f"    - LR range: {scheduler_kwargs['lr_start']:.2e} → {scheduler_kwargs['lr_max']:.2e} → {scheduler_kwargs['lr_min']:.2e}")
    
    # Start training
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    try:
        trainer.fit(
            train_loader=train_loader, 
            val_loader=val_loader, 
            max_steps=final_max_steps,
            val_every=final_val_every
        )
        print("\nTraining completed successfully!")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print("Saving final checkpoint...")
        # Save final checkpoint on interruption
        trainer.logger.save_checkpoint(
            model=trainer.model,
            current_step=trainer.global_step,
            optimizer=trainer.opt_ae,
            scheduler=trainer.scheduler
        )
        print("Final checkpoint saved")
        
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print(f"\nResults saved to: {logger.get_log_directory()}")
    print("=" * 60)


def main():
    """Command line interface for training VQGAN."""
    parser = argparse.ArgumentParser(description="Train Medical VQGAN for Brain MRI Reconstruction")
    
    # Configuration
    parser.add_argument("--config", type=str, default=None,
                       help="Path to YAML configuration file (default: med_vqgan/configs/basic_1ch_240x240.yaml)")
    
    # Data arguments
    parser.add_argument("--data-dir", type=str, required=True,
                       help="Path to Brain/npy directory")
    parser.add_argument("--modalities", nargs="+", default=None,
                       help="MRI modalities to use (e.g., T1c T2w). Default: all available")
    
    # Training arguments (override config)
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Batch size for training (overrides config)")
    parser.add_argument("--num-workers", type=int, default=None,
                       help="Number of data loading workers (overrides config)")
    parser.add_argument("--max-steps", type=int, default=None,
                       help="Maximum number of training steps (overrides config)")
    parser.add_argument("--learning-rate", type=float, default=None,
                       help="Learning rate (overrides config)")
    
    # Validation and saving (override config)
    parser.add_argument("--val-every", type=int, default=None,
                       help="Run validation every N steps (overrides config, also saves metrics and checkpoints)")
    
    # Experiment
    parser.add_argument("--experiment-name", type=str, default=None,
                       help="Name for the experiment (default: auto-generated)")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use ('cuda', 'cpu', or None for auto)")
    parser.add_argument("--resume-from", type=str, default=None,
                       help="Path to checkpoint to resume from")
    
    # Loss function arguments (override config)
    parser.add_argument("--disc-start", type=int, default=None,
                       help="Step to start discriminator training (overrides config)")
    parser.add_argument("--disc-weight", type=float, default=None,
                       help="Discriminator loss weight (overrides config)")
    parser.add_argument("--perceptual-weight", type=float, default=None,
                       help="Perceptual loss weight (overrides config)")
    parser.add_argument("--codebook-weight", type=float, default=None,
                       help="Codebook loss weight (overrides config)")
    
    args = parser.parse_args()
    
    # Prepare loss kwargs (only if specified)
    loss_kwargs = {}
    if args.disc_start is not None:
        loss_kwargs["disc_start"] = args.disc_start
    if args.disc_weight is not None:
        loss_kwargs["disc_weight"] = args.disc_weight
    if args.perceptual_weight is not None:
        loss_kwargs["perceptual_weight"] = args.perceptual_weight
    if args.codebook_weight is not None:
        loss_kwargs["codebook_weight"] = args.codebook_weight
    
    # Run training
    train_basic_vqgan(
        root_dir=args.data_dir,
        config_path=args.config,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        modalities=args.modalities,
        loss_kwargs=loss_kwargs if loss_kwargs else None,
        experiment_name=args.experiment_name,
        val_every=args.val_every,
        device=args.device,
        resume_from=args.resume_from
    )


if __name__ == "__main__":
    main() 