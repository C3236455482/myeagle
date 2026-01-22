#!/bin/bash
# Test script for prepare_vla_data.py
# This script tests the data preparation pipeline with a small sample

set -e  # Exit on error

echo "=========================================="
echo "Testing VLA Data Preparation Pipeline"
echo "=========================================="

# Configuration
VLA_DATA_ROOT="/ch/code/spec-vla/dataset/LEROBOT_LIBERO_DATA"
DATA_MIX="libero_all"
FAST_TOKENIZER_PATH="/ch/code/spec-vla/pretrained_model/fast"
OUTPUT_PATH="/ch/code/spec-vla/SpecForge/cache/dataset/"
SAMPLE_SIZE=500  # Test with 10 samples

echo "Configuration:"
echo "  Data root: $VLA_DATA_ROOT"
echo "  Data mix: $DATA_MIX"
echo "  Fast tokenizer: $FAST_TOKENIZER_PATH"
echo "  Output: $OUTPUT_PATH"
echo "  Sample size: $SAMPLE_SIZE"
echo ""

# Run the preparation script
/opt/conda/envs/starVLA/bin/python prepare_vla_data.py \
    --vla-data-root "$VLA_DATA_ROOT" \
    --data-mix "$DATA_MIX" \
    --fast-tokenizer-path "$FAST_TOKENIZER_PATH" \
    --output-path "$OUTPUT_PATH" \
    --sample-size "$SAMPLE_SIZE" \
    --video-backend torchvision_av

echo ""
echo "=========================================="
echo "Test completed!"
echo "=========================================="
echo "Output files:"
ls -lh "$OUTPUT_PATH"/*.jsonl
echo ""
echo "Sample images:"
ls -lh "$OUTPUT_PATH"/images/ | head -20
