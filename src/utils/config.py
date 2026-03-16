"""Configuration loading utilities."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file. If None, uses default location.

    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        # Default to config/config.yaml relative to project root
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "config.yaml"

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Resolve relative paths to absolute
    project_root = config_path.parent.parent

    if 'data' in config:
        for key in ['raw_pdfs_dir', 'labeled_dir', 'processed_dir', 'pricebook_path']:
            if key in config['data']:
                path = config['data'][key]
                if not os.path.isabs(path):
                    config['data'][key] = str(project_root / path)

    return config


def get_device(device_config: str = "auto") -> str:
    """
    Determine the best available device for inference.

    Args:
        device_config: "auto", "cpu", "cuda", or "mps"

    Returns:
        Device string for PyTorch.
    """
    import torch

    if device_config == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    return device_config
