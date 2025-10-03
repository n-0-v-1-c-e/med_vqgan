import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional, Tuple
import random
import json
from pathlib import Path
import time


class Config:
    pass


# -----------------------------
# Index utilities
# -----------------------------
INDEX_FILENAME = "index.json"

def _parse_slice_id(filename_wo_ext: str, modality: str) -> Optional[str]:
    """
    From 'BraTS-GLI-{case_id}-{timepoint}_{modality}_s{slice_num}' produce 'BraTS-GLI-{case_id}-{timepoint}_s{slice_num}'.
    """
    try:
        if '_s' not in filename_wo_ext:
            return None
        prefix_modality, slice_id_tail = filename_wo_ext.rsplit('_s', 1)
        parts = prefix_modality.split('_')
        if len(parts) < 2:
            return None
        # Last token should be modality
        if parts[-1] != modality:
            # Some datasets might use uppercase/lowercase differences
            if parts[-1].lower() != modality.lower():
                return None
        base_id = "_".join(parts[:-1])
        return f"{base_id}_s{slice_id_tail}"
    except Exception:
        return None

def _brain_root_from_npy_root(npy_root: str) -> str:
    p = Path(npy_root).resolve()
    if p.name == 'npy':
        return str(p.parent)
    # Fallback: strip trailing 'npy' if present in path string
    if str(p).endswith(os.sep + 'npy'):
        return str(p)[: -len(os.sep + 'npy')]
    return str(p)

def _build_index(brain_root: str, modalities: Optional[List[str]] = None) -> Dict:
    base_npy = os.path.join(brain_root, 'npy')
    base_mask = os.path.join(brain_root, 'mask')
    print(f"[INDEX] Building new index from {base_npy} (modalities={modalities if modalities else 'ALL'})")
    entries: List[Dict[str, str]] = []
    for phase in ['train', 'valid']:
        phase_dir = os.path.join(base_npy, phase)
        if not os.path.exists(phase_dir):
            continue
        for root, _, files in os.walk(phase_dir):
            # Expect structure: base_npy/phase/modality/...
            rel_from_phase = os.path.relpath(root, phase_dir)
            # modality is first component
            modality = rel_from_phase.split(os.sep)[0] if rel_from_phase != '.' else None
            if not modality:
                continue
            if modalities is not None and modality not in modalities:
                continue
            for filename in files:
                if not filename.endswith('.npy'):
                    continue
                img_path = os.path.join(root, filename)
                filename_wo_ext = filename[:-4]
                slice_id = _parse_slice_id(filename_wo_ext, modality)
                if slice_id is None:
                    continue
                mask_path = os.path.join(base_mask, phase, modality, filename)
                entries.append({
                    'image_path': str(Path(img_path).resolve()),
                    'mask_path': str(Path(mask_path).resolve()),
                    'phase': phase,
                    'modality': modality,
                    'filename': filename,
                    'slice_id': slice_id
                })
    index = {
        'root': str(Path(brain_root).resolve()),
        'created_at': time.time(),
        'num_entries': len(entries),
        'entries': entries
    }
    index_path = os.path.join(brain_root, INDEX_FILENAME)
    try:
        with open(index_path, 'w') as f:
            json.dump(index, f)
        print(f"[INDEX] Wrote index with {len(entries)} entries to {index_path}")
    except Exception as e:
        print(f"[WARN] Could not write index to {index_path}: {e}")
    return index

def _validate_index(index: Dict, sample_k: int = 100) -> bool:
    try:
        entries = index.get('entries', [])
        if not entries:
            return False
        k = min(sample_k, len(entries))
        sample = random.sample(entries, k)
        for e in sample:
            ip = e.get('image_path')
            mp = e.get('mask_path')
            if not (isinstance(ip, str) and isinstance(mp, str)):
                return False
            if not (ip.endswith('.npy') and mp.endswith('.npy')):
                return False
            if not os.path.exists(ip):
                return False
            # Mask may be missing for some entries; only enforce extension and directory
            # but if file exists, ensure it is .npy
            if os.path.exists(mp) and (not mp.endswith('.npy')):
                return False
        return True
    except Exception:
        return False

def _load_or_build_index(npy_root: str, modalities: Optional[List[str]] = None) -> Dict:
    brain_root = _brain_root_from_npy_root(npy_root)
    index_path = os.path.join(brain_root, INDEX_FILENAME)
    index = None
    if os.path.exists(index_path):
        print(f"[INDEX] Found {index_path}. Validating 100 samples...")
        try:
            with open(index_path, 'r') as f:
                index = json.load(f)
            if not _validate_index(index, sample_k=100):
                print(f"[INDEX] Existing index.json failed validation. Rebuilding at {index_path}...")
                index = _build_index(brain_root, modalities)
            else:
                print(f"[INDEX] Existing index.json is valid. Using {index_path}")
        except Exception:
            print(f"[INDEX] Failed to read/parse {index_path}. Rebuilding...")
            index = _build_index(brain_root, modalities)
    else:
        print(f"[INDEX] {index_path} not found. Generating new index...")
        index = _build_index(brain_root, modalities)
    # Optional: filter modalities if provided
    if modalities is not None and index and 'entries' in index:
        index['entries'] = [e for e in index['entries'] if e.get('modality') in modalities]
        index['num_entries'] = len(index['entries'])
    return index


class BrainNpyDataset(Dataset):
    """
    Dataset for Brain MRI data with .npy files (index.json-driven).
    Combines train and validation sets from ../Brain/npy structure.
    Supports all modalities: T1c, T1n, T2f, T2w
    Images must be 240x240; no resizing is performed.
    """
    
    def __init__(self, 
                 root_dir: str = "../../Brain/npy",  # Updated default path
                 modalities: Optional[List[str]] = None,
                 combine_train_val: bool = True,
                 target_size: Tuple[int, int] = (240, 240),
                 normalize: bool = True,
                 transform=None):
        """
        Args:
            root_dir: Path to the Brain/npy directory
            modalities: List of modalities to include (e.g., ['T1c', 'T2w'])
            combine_train_val: Whether to combine train and validation sets
            target_size: Expected image size (width, height). No resizing will be applied
            normalize: Whether to normalize images to [0, 1]
            transform: Additional transforms to apply
        """
        self.root_dir = root_dir
        self.target_size = target_size
        self.normalize = normalize
        self.transform = transform
        
        # Default modalities if none specified
        if modalities is None:
            self.modalities = ['T1c', 'T1n', 'T2f', 'T2w']
        else:
            self.modalities = modalities
            
        # Load or build index and cache entries
        self.index = _load_or_build_index(self.root_dir, self.modalities)
        # Get all valid slice IDs across modalities
        self.slice_ids = self._get_common_slice_ids()
        
        if not self.slice_ids:
            raise RuntimeError(f"No common .npy files found across modalities {self.modalities} in {root_dir}")
        
        print(f"Found {len(self.slice_ids)} common slices across modalities: {self.modalities}")
        
    def _get_common_slice_ids(self) -> List[str]:
        """
        Extract common slice IDs across all modalities and selected phases using index.json.
        Returns list like 'BraTS-GLI-00001-000_s0000'.
        """
        entries = self.index.get('entries', []) if isinstance(self.index, dict) else []
        phases = ['train', 'valid'] if self.combine_train_val else ['train']
        # Map modality -> set(slice_id)
        modality_to_ids: Dict[str, set] = {m: set() for m in self.modalities}
        for e in entries:
            if e.get('phase') not in phases:
                continue
            m = e.get('modality')
            if m in modality_to_ids:
                sid = e.get('slice_id')
                if isinstance(sid, str):
                    modality_to_ids[m].add(sid)
        slice_sets = [s for s in modality_to_ids.values() if len(s) > 0]
        if not slice_sets:
            return []
        common_ids = set.intersection(*slice_sets) if len(slice_sets) > 1 else slice_sets[0]
        if not common_ids and len(slice_sets) > 0:
            common_ids = slice_sets[0]
            print(f"⚠️  No common slices found across modalities, using {len(common_ids)} slices from first available modality")
        return sorted(list(common_ids))
    
    def _load_npy_image(self, file_path: str) -> np.ndarray:
        """Load image from .npy file with memory mapping and preprocess"""
        try:
            arr = np.load(file_path, mmap_mode='r')
            arr = np.asarray(arr)
            # Ensure 2D array
            if arr.ndim > 2:
                # Common cases: (H, W, 1) or (1, H, W) -> squeeze
                arr = arr.squeeze()
            if arr.ndim != 2:
                # Fallback: if 3D remains, take middle slice along last dim
                if arr.ndim == 3:
                    arr = arr[..., arr.shape[-1] // 2]
                else:
                    raise ValueError(f"Unsupported array shape {arr.shape}")
            arr = arr.astype(np.float32, copy=False)
            # Normalize if requested
            if self.normalize:
                arr_min, arr_max = float(arr.min()), float(arr.max())
                if arr_max > arr_min:
                    arr = (arr - arr_min) / (arr_max - arr_min)
                    arr = np.clip(arr, 0.0, 1.0)
                else:
                    arr = np.zeros_like(arr, dtype=np.float32)
            # Enforce expected size; do not resize
            if tuple(arr.shape) != tuple(self.target_size):
                raise ValueError(f"Unexpected image shape {arr.shape}, expected {self.target_size} | {file_path}")
            return arr
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return zero array as fallback
            return np.zeros(self.target_size, dtype=np.float32)
    
    def _find_image_file(self, slice_id: str, modality: str) -> Optional[str]:
        """Find the .npy file for a given slice_id and modality via index.json (prefers train)."""
        if not isinstance(self.index, dict):
            return None
        entries = self.index.get('entries', [])
        # Prefer train over valid
        for phase in ['train', 'valid']:
            for e in entries:
                if e.get('slice_id') == slice_id and e.get('modality') == modality and e.get('phase') == phase:
                    return e.get('image_path')
        return None
    
    def __len__(self):
        return len(self.slice_ids)
    
    def __getitem__(self, idx):
        slice_id = self.slice_ids[idx]
        
        # Load images for all modalities
        images = {}
        for modality in self.modalities:
            file_path = self._find_image_file(slice_id, modality)
            if file_path:
                img = self._load_npy_image(file_path)
                images[modality.lower()] = img
            else:
                # Create zero image if file not found
                images[modality.lower()] = np.zeros(self.target_size, dtype=np.float32)
        
        # Add channel dimension to all images
        for key in images:
            images[key] = np.expand_dims(images[key], axis=0)  # (1, H, W)
        
        # Convert to torch tensors
        for key in images:
            images[key] = torch.from_numpy(images[key])
        
        # Add metadata
        sample = {
            'slice_id': slice_id,
            **images
        }
        
        # Apply transforms if any
        if self.transform:
            sample = self.transform(sample)
            
        return sample


class BrainNpzImageDataset(Dataset):
    """
    Dataset for Brain MRI data with .npy files (index.json-driven).
    Requires explicit phase to strictly use 'train' or 'valid' splits.
    Images must be 240x240; no resizing is performed.
    """
    
    def __init__(self, 
                 root_dir: str = "../../Brain/npy",  # Updated default path
                 modalities: Optional[List[str]] = None,
                 target_size: Tuple[int, int] = (240, 240),
                 normalize: bool = True,
                 transform=None,
                 phase: str = None):
        """
        Args:
            root_dir: Path to the Brain/npy directory
            modalities: List of modalities to include
            target_size: Expected image size (width, height). No resizing will be applied
            normalize: Whether to normalize images to [0, 1]
            transform: Additional transforms to apply
            phase: Must be 'train' or 'valid'; dataset will include only that split
        """
        self.root_dir = root_dir
        self.target_size = target_size
        self.normalize = normalize
        self.transform = transform
        if phase not in ('train', 'valid'):
            raise ValueError(f"phase must be 'train' or 'valid', got: {phase}")
        self.phase = phase
        
        # Default modalities if none specified
        if modalities is None:
            self.modalities = ['T1c', 'T1n', 'T2f', 'T2w']
        else:
            self.modalities = modalities
        
        # Load or build index and cache entries
        self.index = _load_or_build_index(self.root_dir, self.modalities)
        # Get all available files from all modalities using the index
        self.file_list = self._get_all_files()
        
        if not self.file_list:
            raise RuntimeError(f"No .npy files found in {root_dir} for modalities {self.modalities}")
            
        print(f"Found {len(self.file_list)} total files across modalities: {self.modalities}")
        
    def _get_all_files(self) -> List[Dict[str, str]]:
        """
        Get all available .npy files from index.json.
        Returns list of dictionaries with file info.
        """
        entries = self.index.get('entries', []) if isinstance(self.index, dict) else []
        # Only keep entries under the provided root_dir (npy) and modalities list
        npy_root_abs = str(Path(self.root_dir).resolve())
        file_list: List[Dict[str, str]] = []
        for e in entries:
            if e.get('modality') not in self.modalities:
                continue
            if e.get('phase') != self.phase:
                continue
            img_path = e.get('image_path')
            if not isinstance(img_path, str):
                continue
            # Strict routing: phase is determined by path in index
            if not img_path.startswith(npy_root_abs):
                # Filter out entries from other datasets
                continue
            file_info = {
                'file_path': img_path,
                'modality': e.get('modality'),
                'phase': e.get('phase'),
                'filename': e.get('filename')
            }
            file_list.append(file_info)
        print(f"📊 File distribution:")
        for modality in self.modalities:
            count = len([f for f in file_list if f['phase'] == self.phase and f['modality'] == modality])
            if count > 0:
                print(f"   {self.phase}/{modality}: {count} files")
        return file_list
    
    def _load_npy_image(self, file_path: str) -> np.ndarray:
        """Load image from .npy file with memory mapping and preprocess"""
        try:
            arr = np.load(file_path, mmap_mode='r')
            arr = np.asarray(arr)
            # Ensure 2D array
            if arr.ndim > 2:
                arr = arr.squeeze()
            if arr.ndim != 2:
                if arr.ndim == 3:
                    arr = arr[..., arr.shape[-1] // 2]
                else:
                    raise ValueError(f"Unsupported array shape {arr.shape}")
            arr = arr.astype(np.float32, copy=False)
            # Normalize if requested
            if self.normalize:
                arr_min, arr_max = float(arr.min()), float(arr.max())
                if arr_max > arr_min:
                    arr = (arr - arr_min) / (arr_max - arr_min)
                    arr = np.clip(arr, 0.0, 1.0)
                else:
                    arr = np.zeros_like(arr, dtype=np.float32)
            # Enforce expected size; do not resize
            if tuple(arr.shape) != tuple(self.target_size):
                raise ValueError(f"Unexpected image shape {arr.shape}, expected {self.target_size} | {file_path}")
            return arr
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return zero array as fallback
            return np.zeros(self.target_size, dtype=np.float32)
    
    def _load_npy_mask(self, mask_path: str) -> Optional[np.ndarray]:
        """Load precomputed ROI mask from .npy. Accepts (H,W) or (H,W,1). Returns (H,W) float32 in [0,1]."""
        try:
            m = np.load(mask_path, mmap_mode='r')
            m = np.asarray(m)
            if m.ndim == 3 and m.shape[-1] == 1:
                m = m[..., 0]
            if m.ndim > 2:
                m = m.squeeze()
            if m.ndim != 2:
                return None
            # Enforce expected size; do not resize
            if tuple(m.shape) != tuple(self.target_size):
                raise ValueError(f"Unexpected mask shape {m.shape}, expected {self.target_size} | {mask_path}")
            # Normalize to [0,1]
            m = np.clip(m.astype(np.float32, copy=False), 0.0, 1.0)
            return m
        except Exception as e:
            return None
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        file_info = self.file_list[idx]
        
        # Load the image
        image = self._load_npy_image(file_info['file_path'])
        
        # Add channel dimension
        image = np.expand_dims(image, axis=0)  # (1, H, W)
        
        # Convert to torch tensor
        image = torch.from_numpy(image)
        
        # Convert from (C, H, W) to (H, W, C) format expected by VQModel.get_input
        image = image.permute(1, 2, 0)  # (H, W, C)
        
        # Load corresponding ROI mask using index mirror (replace npy->mask at root)
        npy_path = file_info['file_path']
        brain_root = _brain_root_from_npy_root(self.root_dir)
        mask_path = npy_path.replace(os.path.join(brain_root, 'npy'), os.path.join(brain_root, 'mask'))
        mask_arr = self._load_npy_mask(mask_path)
        if mask_arr is None:
            # Provide full-image mask to keep batching safe
            mask_arr = np.ones(self.target_size, dtype=np.float32)
        # Add channel dim and to tensor (H, W, 1)
        roi = torch.from_numpy(mask_arr)[..., None]
        
        # Create sample with metadata
        sample = {
            'image': image,
            'roi': roi,
            'modality': file_info['modality'],
            'phase': file_info['phase'],
            'filename': file_info['filename']
        }
        
        # Apply transforms if any
        if self.transform:
            sample = self.transform(sample)
            
        return sample


# Example usage and testing
if __name__ == "__main__":
    # Test the combined dataset
    print("Testing BrainNpyDataset...")
    try:
        brain_dataset = BrainNpyDataset(
            root_dir="../Brain/npy",
            modalities=['T1c', 'T2w'],  # Test with subset
            target_size=(224, 224)
        )
        
        print(f"Dataset size: {len(brain_dataset)}")
        
        # Test loading a sample
        sample = brain_dataset[0]
        print(f"Sample keys: {list(sample.keys())}")
        print(f"Sample shapes: {[(k, v.shape) for k, v in sample.items() if isinstance(v, torch.Tensor)]}")
        
        # Test the simplified image dataset
        print("\nTesting BrainNpzImageDataset...")
        image_dataset = BrainNpzImageDataset(
            root_dir="../Brain/npy",
            modalities=['T1c', 'T2w'],
            phase='train'
        )
        
        print(f"Image dataset size: {len(image_dataset)}")
        
        # Test loading a sample
        image_sample = image_dataset[0]
        print(f"Image sample shape: {image_sample['image'].shape}")
        
        # Create DataLoader
        train_loader = DataLoader(
            image_dataset,
            batch_size=4,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        # Test batch loading
        batch = next(iter(train_loader))
        print(f"Batch shape: {batch['image'].shape}")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        print("Make sure the path '../Brain/npy' exists and contains the expected structure.")

