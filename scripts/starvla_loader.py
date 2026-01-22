import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn
# from omegaconf import OmegaConf


# def read_starvla_config(checkpoint_dir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
#     checkpoint_dir = Path(checkpoint_dir)
    
#     assert checkpoint_dir.exists(), f"Missing `checkpoint_dir`"
    
#     # Get paths for config and statistics
#     config_yaml = checkpoint_dir / "config.yaml"
#     dataset_statistics_json = checkpoint_dir / "dataset_statistics.json"
    
#     assert config_yaml.exists(), f"Missing `config.yaml` in {checkpoint_dir}"
#     assert dataset_statistics_json.exists(), f"Missing `dataset_statistics.json` in {checkpoint_dir}"
    
#     # Load config
#     try:
#         ocfg = OmegaConf.load(str(config_yaml))
#         config_dict = OmegaConf.to_container(ocfg, resolve=True)
#     except Exception as e:
#         raise ValueError(f"Failed to load config.yaml: {e}")
    
#     # Load dataset statistics
#     import json
#     try:
#         with open(dataset_statistics_json, 'r') as f:
#             norm_stats = json.load(f)
#     except Exception as e:
#         raise ValueError(f"Failed to load dataset_statistics.json: {e}")
    
#     return config_dict, norm_stats


def load_starvla_checkpoint_weights(
    checkpoint_dir: str,
    checkpoint_name: Optional[str] = None
) -> Dict[str, torch.Tensor]:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints_dir = checkpoint_dir / "checkpoints"
    
    assert checkpoint_name is not None, "checkpoint_name must be provided"
    checkpoint_path = checkpoints_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading starVLA checkpoint from: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    
    return state_dict


def extract_vlm_state_dict(
    full_state_dict: Dict[str, torch.Tensor],
    vlm_prefix: str = "qwen_vl_interface.model."
) -> Dict[str, torch.Tensor]:
    """
    Extract VLM-specific parameters from a full starVLA checkpoint.
    
    In starVLA's QwenFast model, the VLM is stored under the key prefix
    "qwen_vl_interface.model." We need to extract these and remove the prefix
    to match the expected format for loading into a standalone VLM.
    
    Args:
        full_state_dict: Complete state dict from starVLA checkpoint
        vlm_prefix: Prefix for VLM parameters in the checkpoint
        
    Returns:
        Dict with VLM parameters (prefix removed)
    """
    vlm_state_dict = {}
    
    for key, value in full_state_dict.items():
        if key.startswith(vlm_prefix):
            # Remove the prefix to get the original VLM parameter name
            new_key = key[len(vlm_prefix):]
            vlm_state_dict[new_key] = value
    
    if not vlm_state_dict:
        print(f"Warning: No VLM parameters found with prefix '{vlm_prefix}' in checkpoint")
        print(f"Available keys sample: {list(full_state_dict.keys())[:5]}")
    
    return vlm_state_dict


def load_base_vlm_from_starvla_checkpoint(
    base_vlm_path: str,
    checkpoint_dir: str,
    checkpoint_name: Optional[str] = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    **model_kwargs
) -> Tuple[nn.Module, str]:
    """
    Load the base VLM from a starVLA checkpoint.
    
    This is the main function to use when you want to load a target model
    for SpecForge training from a starVLA checkpoint like Qwen2.5-VL-FAST-LIBERO-4in1.
    
    Workflow:
        1. Read config.yaml to find base_vlm path
        2. Load the base VLM architecture from that path
        3. Load checkpoint weights and extract VLM parameters
        4. Load VLM parameters into the model
        5. Return the model ready for use as target

    """
    from transformers import Qwen2_5_VLForConditionalGeneration
    
    # Step 1: Read config to get base VLM path
    # config_dict, _ = read_starvla_config(checkpoint_dir)
    print(f"Loading base VLM from: {base_vlm_path}")
    
    # Step 2: Load base VLM architecture
    vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_vlm_path,
        torch_dtype=torch_dtype,
        **model_kwargs
    )
    
    # Step 3: Load checkpoint weights
    full_state_dict = load_starvla_checkpoint_weights(checkpoint_dir, checkpoint_name)
    
    # Step 4: Extract VLM parameters
    vlm_state_dict = extract_vlm_state_dict(full_state_dict)
    
    # Step 5: Load VLM parameters into model
    if vlm_state_dict:
        print(f"Loading {len(vlm_state_dict)} VLM parameters from checkpoint")
        
        # Load with strict=False to allow for potential mismatches
        # (e.g., if checkpoint was trained with different config)
        missing_keys, unexpected_keys = vlm_model.load_state_dict(
            vlm_state_dict, strict=False
        )
        
        if missing_keys:
            print(f"Warning: {len(missing_keys)} keys missing in checkpoint")
            if len(missing_keys) <= 10:
                print(f"Missing keys: {missing_keys}")
        
        if unexpected_keys:
            print(f"Warning: {len(unexpected_keys)} unexpected keys in checkpoint")
            if len(unexpected_keys) <= 10:
                print(f"Unexpected keys: {unexpected_keys}")
    else:
        print("Warning: No VLM weights loaded from checkpoint, using base model weights")
    
    return vlm_model
