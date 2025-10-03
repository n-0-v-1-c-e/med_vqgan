# Medical VQGAN - Vector Quantized Generative Adversarial Network for Medical Images

This project is based on the VQGAN architecture, specifically designed for medical image (particularly brain MRI) reconstruction and generation tasks.

## Environment Setup

### 1. Create Conda Environment

First, ensure you have Anaconda or Miniconda installed, then run the following commands to create the environment:

```bash
# Navigate to med_vqgan directory
cd med_vqgan

# Run environment setup script
bash setup_env.sh
```

Or install dependencies manually:

```bash
# Create conda environment
conda create -n vqgan python=3.11 -y
conda activate vqgan

# Install PyTorch
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0

# Install other dependencies
pip install -r requirements.txt
```

## Data Processing - Mask Generation

### Using mask_generate_vqgan.py for Data Processing

Before training, you need to process the raw data using the mask generation script:

```bash
# Make sure you are in the med_vqgan directory
cd med_vqgan

# Run mask generation script
python data/mask_generate_vqgan.py \
    --src ../../Brain/npy \
    --dst ../../Brain/mask \
    --example True
```

**Parameter Description:**
- `--src`: Source data directory containing .npy or .npz slice files
- `--dst`: Target directory for saving generated mask files
- `--example`: Whether to save example visualization images (True/False)

**Script Features:**
1. Automatically converts all .npz files to .npy format
2. Generates ROI masks for each image slice
3. Mirrors source directory structure in target directory
4. Optionally generates example visualization images for quality check

## Preprocessed Data Option

If you don't want to preprocess the data yourself, you can download preprocessed data from Hugging Face:

1. **Download preprocessed data:**
   - Visit: https://huggingface.co/n0v1cee/BraTS_brain
   - Download `Brain.zip` from the repository

2. **Extract and place the data:**
   ```bash
   # Extract the zip file
   unzip Brain.zip
   
   # Move the Brain folder to be parallel to med_vqgan directory
   # The directory structure should look like:
   # /path/to/project/
   # ├── med_vqgan/
   # └── Brain/
   #     ├── npy/
   #     └── mask/
   ```

3. **Verify the path:**
   - From the `med_vqgan` directory, you should be able to access the data using `../../Brain/npy`
   - This ensures all relative paths in the scripts work correctly

## Model Training

### Training VQGAN Model

**Important: Make sure to cd to med_vqgan directory before training**

```bash
# Switch to med_vqgan directory
cd med_vqgan

# Activate conda environment
conda activate vqgan

# Simple train script make sure data in correct path
python training/train_vqgan.py --data-dir ../../Brain/npy

# Start training
python training/train_vqgan.py \
    --data-dir path/to/Brain/npy \
    --batch-size 8 \
    --max-steps 120000 \
    --val-every 2000 \
```

**Main Training Parameters:**
- `--data-dir`: Data directory containing .npy image files (required)
- `--batch-size`: Training batch size (default: 8)
- `--max-steps`: Maximum training steps (default: 120000)
- `--val-every`: Run validation every N steps (default: 2000)
- `--learning-rate`: Learning rate (default: 4.5e-6)
- `--modalities`: MRI modalities to use (e.g., T1c T2w, default: all available)
- `--experiment-name`: Experiment name for logging

### Configuration Files and Parameter Overrides

The project uses YAML configuration files (`configs/basic_1ch_240x240.yaml`) to define model architecture and training parameters. You can override configuration settings using command line arguments.

## Project Structure

```
med_vqgan/
├── configs/                 # Configuration files directory
│   └── basic_1ch_240x240.yaml
├── data/                    # Data processing related
│   ├── dataloader_brain.py  # Brain MRI data loader
│   └── mask_generate_vqgan.py # Mask generation script
├── models/                  # Model definitions
│   ├── losses/             # Loss functions
│   ├── trainers.py         # Trainers
│   └── vqgan_pytorch.py    # VQGAN model
├── training/               # Training related
│   └── train_vqgan.py      # Main training script
├── utils/                  # Utility functions
├── requirements.txt        # Python dependencies
├── setup_env.sh           # Environment setup script
└── README.md              # Project documentation
```

## Important Notes

1. **Must cd to med_vqgan directory**: All scripts are designed to run from the med_vqgan directory to ensure correct relative path references.

2. **Data preparation**: Ensure your data is converted to .npy format and corresponding masks are generated using mask_generate_vqgan.py, or use the preprocessed data from Hugging Face.

5. **Training monitoring**: Logs and checkpoints are generated during training and saved in the `../../med_vqgan_output` directory.
