# ==========================
# DeepSeek-OCR Configuration
# ==========================

import os
from transformers import AutoTokenizer

# -------------------------------------------------------------------------
# Model Modes
# -------------------------------------------------------------------------
# Choose ONE preset below by uncommenting or assigning manually.
# Each preset defines the visual encoder base and crop behavior.

# Tiny
# BASE_SIZE, IMAGE_SIZE, CROP_MODE = 512, 512, False

# Small
# BASE_SIZE, IMAGE_SIZE, CROP_MODE = 640, 640, False

# Base (default recommended for most setups)
BASE_SIZE, IMAGE_SIZE, CROP_MODE = 1024, 640, True  # “Gundam” style: mix of Base + cropped

# Large
# BASE_SIZE, IMAGE_SIZE, CROP_MODE = 1280, 1280, False

# Gundam (high-resolution + cropped regions)
# BASE_SIZE, IMAGE_SIZE, CROP_MODE = 1024, 640, True

# -------------------------------------------------------------------------
# Performance & Model Parameters
# -------------------------------------------------------------------------
MIN_CROPS = 2
MAX_CROPS = 9             # Reduce if you hit CUDA OOM; try 6 on 24GB GPUs
MAX_CONCURRENCY = 100     # Decrease for limited VRAM
NUM_WORKERS = 64          # Parallel image preprocess threads
PRINT_NUM_VIS_TOKENS = False
SKIP_REPEAT = True
MODEL_PATH = 'deepseek-ai/DeepSeek-OCR'  # or your fine-tuned path

# ------------------------------------------------------------------------- 
# Prompts
# -------------------------------------------------------------------------
PROMPT = '<image>\n<|grounding|>Convert the document to markdown.'
# Common alternatives:
# PROMPT = '<image>\nFree OCR.'                            # Simple OCR, no structure
# PROMPT = '<image>\n<|grounding|>OCR this image.'         # Layout OCR
# PROMPT = '<image>\n<|grounding|>Parse the figure.'       # For figures/diagrams
# PROMPT = '<image>\nDescribe this image in detail.'        # Captioning mode
# PROMPT = '<image>\nLocate <|ref|>xxxx<|/ref|> in the image.'  # Region-specific rec
# PROMPT = '<image>\n<|grounding|>Convert to markdown (Chinese).' # Example localized

# -------------------------------------------------------------------------
# Tokenizer
# -------------------------------------------------------------------------
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

# -------------------------------------------------------------------------
# Tokenizer
# -------------------------------------------------------------------------

def list_top_level_folders(base_path):
    """Return a list of only the immediate subfolders (non-recursive)."""
    return [
        os.path.join(base_path, d)
        for d in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, d))
    ]
