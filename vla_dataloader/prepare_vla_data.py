"""
VLA Data Preparation Script for Eagle3 Training

This script converts LeRobot format VLA datasets to Eagle3 training format.
It follows starVLA's data loading approach and adapts it to SpecForge's format.

The output format is JSONL with the following schema:
{
    "id": str,
    "images": List[str],  # Paths to images
    "instruction": str,   # Task instruction
    "action_tokens": str, # Action tokens encoded by Fast tokenizer (space-separated)
}
"""
# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9501))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm
from PIL import Image


from lerobot_datasets import get_vla_dataset, collate_fn
from gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES

# Import Fast tokenizer for action encoding
try:
    from transformers import AutoProcessor
    HAS_FAST_TOKENIZER = True
except ImportError:
    HAS_FAST_TOKENIZER = False
    print("Warning: transformers not available, will use dummy action encoding")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare VLA data for Eagle3 training using starVLA's data loading"
    )
    parser.add_argument(
        "--vla-data-root",
        type=str,
        default="/ch/code/spec-vla/dataset/LEROBOT_LIBERO_DATA",
        help="Path to LeRobot VLA dataset root directory",
    )
    parser.add_argument(
        "--data-mix",
        type=str,
        default="libero_all",
        help="Dataset mixture name from DATASET_NAMED_MIXTURES (e.g., libero_all, bridge_rt_1)",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Output path for processed JSONL file",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Number of samples to process (for testing, None means all)",
    )
    parser.add_argument(
        "--fast-tokenizer-path",
        type=str,
        default="/ch/code/spec-vla/pretrained_model/fast",
        help="Path to Fast tokenizer for action encoding",
    )
    parser.add_argument(
        "--image-save-dir",
        type=str,
        default=None,
        help="Directory to save extracted images (if None, save alongside JSONL)",
    )
    parser.add_argument(
        "--split-eval",
        action="store_true",
        help="Split dataset into train and eval sets",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.1,
        help="Ratio of eval set when split-eval is True",
    )
    parser.add_argument(
        "--video-backend",
        type=str,
        default="decord",
        help="Video backend for LeRobot dataset (decord or torchvision_av)",
    )
    parser.add_argument(
        "--delete-pause-frame",
        action="store_true",
        help="Delete pause frames in the dataset",
    )
    return parser.parse_args()


def load_fast_tokenizer(fast_tokenizer_path: str):
    if not HAS_FAST_TOKENIZER:
        print("transformers not available, cannot load Fast tokenizer")
        return None
    
    try:
        # Load the Fast tokenizer from https://huggingface.co/physical-intelligence/fast
        processor = AutoProcessor.from_pretrained(
            fast_tokenizer_path,
            trust_remote_code=True
        )
        processor.time_horizon = 8
        processor.action_dim = 7
        print(f"Successfully loaded processor from {fast_tokenizer_path}")
        return processor
    except Exception as e:
        print(f"Failed to load Fast tokenizer: {e}")
        return None


def encode_actions_to_tokens(actions: np.ndarray, fast_processor) -> str:
    """
    Encode continuous actions to VLM action token string.
    
    This follows starVLA's QwenFast approach:
    1. Use Fast tokenizer to encode actions -> get fast token IDs
    2. Map fast token IDs to VLM action format: <robot_action_0>, <robot_action_1>, ...
    
    Args:
        actions: numpy array of shape [T, action_dim] (continuous actions)
        fast_processor: Fast processor/tokenizer instance (UniversalActionProcessor)
    
    Returns:
        String of VLM action tokens like "<robot_action_0><robot_action_1>..."
    """
    assert fast_processor is not None, "Fast processor is required for action encoding"

    # Step 1: Use Fast processor to encode actions to fast token IDs
    # Returns: list of token_id lists, one per batch item
    token_ids_list = fast_processor(actions)
    
    # Extract the token IDs (first item since we have single sample)
    fast_token_ids = token_ids_list[0] if isinstance(token_ids_list, list) else token_ids_list

    # Step 2: Map fast token IDs to VLM action format
    # Following QwenFast.map_fast_token_to_vlm_action:
    # Action token 0 is mapped to the string <robot_action_0>  ... and so on
    vlm_action_string = "".join([f"<robot_action_{token}>" for token in fast_token_ids])

    
    return vlm_action_string
        


class AttrDict(dict):
    """Dictionary that supports both dict-style and attribute-style access."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def create_vla_data_config(args):
    """
    Create data config for starVLA's get_vla_dataset function.
    
    This creates an AttrDict that supports both attribute access (data_cfg.data_root_dir)
    and dictionary methods (data_cfg.get()).
    
    The config needs:
    - data_root_dir: Path to dataset root
    - data_mix: Name of dataset mixture (e.g., "libero_all")
    - video_backend: "decord" or "torchvision_av"
    - delete_pause_frame: Whether to delete pause frames
    - lerobot_version: "v2.0" or "v3.0"
    """
    data_cfg = AttrDict(
        data_root_dir=Path(args.vla_data_root),
        data_mix=args.data_mix,
        video_backend=args.video_backend,
        delete_pause_frame=args.delete_pause_frame,
        lerobot_version="v2.0",  # Use v2.0 format
    )
    return data_cfg


def process_vla_sample(
    sample: Dict,
    sample_idx: int,
    fast_processor,
    image_save_dir: Path,
) -> Tuple[Dict, int]:
    """
    Process a single VLA sample from starVLA dataset into Eagle3 format.
    
    Args:
        sample: Raw VLA sample from starVLA dataset with keys:
            - 'action': np.ndarray of shape [T, action_dim]
            - 'image': List[PIL.Image] already resized to 224x224
            - 'language': str (task description)
        sample_idx: Sample index for ID generation
        fast_processor: Fast processor for action encoding
        image_save_dir: Directory to save images
    
    Returns:
        Processed sample dict and skip count
    """
    try:
        # Extract data from starVLA sample format
        actions = sample.get('action', None)
        images = sample.get('image', [])
        language = sample.get('lang', "")
        
        assert actions is not None, "Sample missing 'action' key"
        assert len(images) > 0, "Sample has no images"
        assert language is not None, "Sample missing 'language' key"
        
        # Encode actions to tokens using Fast tokenizer
        # actions shape: [T, action_dim]
        action_tokens = encode_actions_to_tokens(actions, fast_processor)
        
        # Save images and get paths
        image_paths = []
        sample_image_dir = image_save_dir / f"sample_{sample_idx:08d}"
        sample_image_dir.mkdir(parents=True, exist_ok=True)
        
        for img_idx, img in enumerate(images):
            img_path = sample_image_dir / f"image_{img_idx}.jpg"
            # Images from starVLA are already PIL.Image objects, resized to 224x224
            img.save(img_path, quality=95)
            # Use relative path from image_save_dir parent
            image_paths.append(str(img_path.resolve()))
        
        # Create processed sample in SpecForge format
        processed_sample = {
            "id": f"vla_sample_{sample_idx:08d}",
            "images": image_paths,
            "instruction": language,
            "action_tokens": action_tokens,
        }
        
        return processed_sample, 0
    
    except Exception as e:
        print(f"Error processing sample {sample_idx}: {e}")
        import traceback
        traceback.print_exc()
        return None, 1


def main():
    args = parse_args()
    
    # Verify data_mix exists in DATASET_NAMED_MIXTURES
    if args.data_mix not in DATASET_NAMED_MIXTURES:
        print(f"Error: data_mix '{args.data_mix}' not found in DATASET_NAMED_MIXTURES")
        print(f"Available mixtures: {list(DATASET_NAMED_MIXTURES.keys())}")
        return
    
    print(f"Using dataset mixture: {args.data_mix}")
    mixture_spec = DATASET_NAMED_MIXTURES[args.data_mix]
    print(f"Datasets in mixture: {[d[0] for d in mixture_spec]}")
    
    # Setup output paths
    if args.output_path is None:
        script_dir = Path(__file__).parent.parent
        output_path = script_dir / "cache" / "dataset" / "vla" / args.data_mix
    else:
        output_path = Path(args.output_path)
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Setup image save directory
    if args.image_save_dir is None:
        image_save_dir = output_path / "images"
    else:
        image_save_dir = Path(args.image_save_dir)
    image_save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Fast tokenizer/processor
    print(f"Loading Fast processor from {args.fast_tokenizer_path}...")
    fast_processor = load_fast_tokenizer(args.fast_tokenizer_path)
    
    # Create data config for starVLA's get_vla_dataset
    data_cfg = create_vla_data_config(args)
    
    # Load VLA dataset using starVLA's loader
    print(f"Loading VLA dataset using starVLA's get_vla_dataset...")
    print(f"Data root: {args.vla_data_root}")
    print(f"Data mix: {args.data_mix}")
    
    try:
        vla_dataset = get_vla_dataset(
            data_cfg=data_cfg,
            mode="train",
            balance_dataset_weights=False,
            balance_trajectory_weights=False,
            seed=42,
        )
        print(f"Successfully loaded VLA dataset with {len(vla_dataset)} samples")
    except Exception as e:
        print(f"Failed to load VLA dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Determine how many samples to process
    total_samples = len(vla_dataset)
    if args.sample_size is not None:
        num_samples = min(args.sample_size, total_samples)
        print(f"Processing first {num_samples} samples (out of {total_samples})")
    else:
        num_samples = total_samples
        print(f"Processing all {num_samples} samples")
    
    # Process dataset
    train_output_jsonl = output_path / f"{args.data_mix}_train.jsonl"
    eval_output_jsonl = output_path / f"{args.data_mix}_eval.jsonl"
    
    print(f"Processing VLA dataset samples...")
    processed_samples = []
    skipped_count = 0
    
    for idx in tqdm(range(num_samples), desc="Processing samples"):
        try:
            # Get sample from starVLA dataset
            sample = vla_dataset[idx]
            
            # Process sample
            processed, skip = process_vla_sample(
                sample,
                idx,
                fast_processor,
                image_save_dir,
            )
            if processed is not None:
                processed_samples.append(processed)
            skipped_count += skip
            
        except Exception as e:
            print(f"\nError getting sample {idx}: {e}")
            import traceback
            traceback.print_exc()
            skipped_count += 1
            continue
    
    print(f"\nProcessed {len(processed_samples)} samples, skipped {skipped_count}")
    
    if len(processed_samples) == 0:
        print("Error: No samples were successfully processed!")
        return
    
    # Split train/eval if needed
    if args.split_eval:
        eval_size = int(len(processed_samples) * args.eval_ratio)
        if eval_size == 0:
            eval_size = min(1, len(processed_samples))
        
        train_samples = processed_samples[:-eval_size]
        eval_samples = processed_samples[-eval_size:]
        
        print(f"Train samples: {len(train_samples)}, Eval samples: {len(eval_samples)}")
        
        # Save eval set
        with open(eval_output_jsonl, "w") as f:
            for sample in eval_samples:
                f.write(json.dumps(sample) + "\n")
        print(f"Saved eval set to {eval_output_jsonl}")
    else:
        train_samples = processed_samples
    
    # Save train set
    with open(train_output_jsonl, "w") as f:
        for sample in train_samples:
            f.write(json.dumps(sample) + "\n")
    
    print(f"Saved train set to {train_output_jsonl}")
    
    # Print sample for verification
    if len(train_samples) > 0:
        print("\nSample from processed data:")
        sample = train_samples[0]
        print(f"ID: {sample['id']}")
        print(f"Images: {sample['images'][:3]}..." if len(sample['images']) > 3 else f"Images: {sample['images']}")
        print(f"Instruction: {sample['instruction'][:100]}..." if len(sample['instruction']) > 100 else f"Instruction: {sample['instruction']}")
        print(f"Action tokens (first 100 chars): {sample['action_tokens'][:100]}...")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
