"""Offline Qwen3 decision engine. Prompts are literal text without chat templates."""
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  USE_HUB_KERNELS="NO", DISABLE_KERNEL_MAPPING="1")
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file, save_file


class Engine:
    def __init__(self, base_path, device="cuda", seed=42):
        self.device = torch.device(device)
        self.path = Path(base_path).resolve(strict=True)
        self._seed(seed)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            str(self.path), dtype=self.dtype, attn_implementation="sdpa",
            local_files_only=True, use_kernels=False).to(self.device)
        if self.lm.config.model_type != "qwen3":
            raise ValueError("Expected a Qwen3 causal LM")
        self.lm.config.use_cache = False
        self.lm.requires_grad_(False).eval()
        self.hidden_size = self.lm.config.hidden_size
        self.adapter = self.head = self.meta = None

    def _seed(self, seed):
        torch.random.default_generator.manual_seed(seed)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.manual_seed(seed)

    def close(self):
        self.adapter = self.head = self.lm = self.tok = self.meta = None
        if self.device.type == "cuda":
            import gc
            gc.collect()
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
