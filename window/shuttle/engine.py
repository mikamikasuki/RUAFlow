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

    def _tokens(self, texts, max_length=None):
        cap = self.lm.config.max_position_embeddings
        if max_length is not None:
            cap = min(cap, max_length)
        ids = self.tok(list(texts), add_special_tokens=False, padding=False,
                       truncation=False, return_attention_mask=False)["input_ids"]
        for i, row in enumerate(ids):
            if not 0 < len(row) <= cap:
                raise ValueError(f"Prompt {i} has {len(row)} tokens, expected 1..{cap}")
        return ids

    def _last(self, ids, idx):
        lengths = [len(ids[i]) for i in idx]
        width = max(lengths)
        pad = self.tok.pad_token_id or 0
        rows = [ids[i] + [pad] * (width - len(ids[i])) for i in idx]
        x = torch.tensor(rows, device=self.device)
        pos = torch.tensor(lengths, device=self.device) - 1
        # Strict causal attention makes right padding invisible at every observed
        # position. Omitting an explicit mask keeps SDPA's causal fast path.
        h = self.lm.model(input_ids=x, use_cache=False).last_hidden_state
        return h[torch.arange(len(idx), device=self.device), pos].float()

    @torch.no_grad()
    def _infer(self, texts, batch_size, classify):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if classify and self.head is None:
            raise RuntimeError("Call fit or load first")
        width = len(self.alphabet) if classify else self.hidden_size
        if not texts:
            return torch.empty((0, width), dtype=torch.float32)
        self.lm.eval()
        ids = self._tokens(texts)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        batches = []
        for start in range(0, len(order), batch_size):
            h = self._last(ids, order[start:start+batch_size])
            batches.append((self.head(h) if classify else h).cpu())
        result = torch.empty((len(ids), width), dtype=torch.float32)
        result[order] = torch.cat(batches)
        return result

    def encode(self, texts, batch_size=16):
        """Return CPU float32 [N,H] features. Call reset first for bare base features."""
        return self._infer(texts, batch_size, False)

    def _mask(self, legal, n):
        if legal is None:
            return None
        if len(legal) != n:
            raise ValueError("legal must have one entry per prompt")
        if isinstance(legal, torch.Tensor):
            if legal.dtype != torch.bool or legal.shape != (n, len(self.alphabet)):
                raise ValueError("Expected bool mask [N,A]")
            mask = legal.detach().cpu()
        else:
            mask = torch.zeros((n, len(self.alphabet)), dtype=torch.bool)
            for i, labels in enumerate(legal):
                allowed = set(self.alphabet if labels is None else labels)
                if allowed.difference(self.alphabet):
                    raise ValueError(f"Unknown legal label at row {i}")
                mask[i] = torch.tensor([c in allowed for c in self.alphabet])
        if not mask.any(1).all():
            raise ValueError("Every row needs at least one legal label")
        return mask

    def logits(self, texts, batch_size=16, legal=None):
        scores = self._infer(texts, batch_size, True)
        mask = self._mask(legal, len(texts))
        return scores if mask is None else scores.masked_fill_(~mask, -torch.inf)

    def predict(self, texts, batch_size=16, legal=None):
        idx = self.logits(texts, batch_size, legal).argmax(1).tolist()
        return [self.alphabet[i] for i in idx]

    def _init_head(self, alphabet, kind):
        self.alphabet = alphabet
        if kind == "linear":
            self.head = nn.Linear(self.hidden_size, len(alphabet)).to(self.device)
        elif kind == "lm":
            ids = [self.tok.encode(c, add_special_tokens=False) for c in alphabet]
            if any(len(t) != 1 for t in ids) or len({t[0] for t in ids}) != len(ids):
                raise ValueError("LM labels must correspond to distinct single tokens")
            self.head = nn.Linear(self.hidden_size, len(alphabet), bias=False).to(self.device)
            self.head.requires_grad_(False)
            self.head.weight.copy_(self.lm.lm_head.weight[[t[0] for t in ids]])
        else:
            raise ValueError("head must be 'linear' or 'lm'")

    def fit(self, records, steps, batch_size, lr, seed, out, rank=8,
            alphabet="KIDREW0123", *, legal=None, weights=None, top_layers=4,
            head_lr=None, head="linear", max_length=None, log_every=0):
        """Start a fresh adapter. A step uses exactly batch_size examples, cycling
        over shuffled epochs. legal is a sequence of strings or a bool tensor.
        Sample weights are normalized over the dataset, preserving relative scale
        across batches. max_length rejects overlong prompts without truncation.
        """
        from peft import LoraConfig, get_peft_model
        n = len(records)
        if not n or min(steps, batch_size, rank, top_layers) < 1:
            raise ValueError("Need examples and positive steps, batch_size, rank and top_layers")
        if not isinstance(alphabet, str) or len(set(alphabet)) != len(alphabet) or len(alphabet) < 2:
            raise ValueError("alphabet must contain at least two unique characters")
        if head_lr is None:
            head_lr = lr
        if not all(math.isfinite(x) and x > 0 for x in (lr, head_lr)):
            raise ValueError("Learning rates must be finite and positive")
        self.reset()
        self._seed(seed)
        rng = random.Random(seed)
        texts, labels = zip(*records)
        ids = self._tokens(texts, max_length)
        mapping = {c:i for i,c in enumerate(alphabet)}
        y = torch.tensor([mapping[c] for c in labels])
        self._init_head(alphabet, head)
        mask = self._mask(legal, n)
        if mask is not None:
            if not mask[torch.arange(n), y].all():
                raise ValueError("Illegal target label")
            mask = mask.to(self.device)
        w = torch.ones(n) if weights is None else torch.as_tensor(weights, dtype=torch.float32, device="cpu").detach()
        if w.shape != (n,) or not torch.isfinite(w).all() or w.min() < 0 or w.max() <= 0:
            raise ValueError("Need finite nonnegative row weights with positive sum")
        w = (w / w.mean()).to(self.device)
        y = y.to(self.device)
        depth = len(self.lm.model.layers)
        layers = list(range(max(0, depth-top_layers), depth))
        config = LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=0.,
                            target_modules=["q_proj", "v_proj"], bias="none",
                            task_type="CAUSAL_LM", layers_to_transform=layers,
                            layers_pattern="layers")
        self.adapter = get_peft_model(self.lm, config)
        self.adapter.train()
        lora = [p for p in self.lm.parameters() if p.requires_grad]
        if len(lora) != 4 * len(layers):
            raise RuntimeError("Unexpected trainable Q/V parameter count")
        groups = [dict(params=lora, lr=lr)]
        params = list(lora)
        if head == "linear":
            groups.append(dict(params=list(self.head.parameters()), lr=head_lr))
            params.extend(self.head.parameters())
        opt = torch.optim.AdamW(groups, weight_decay=0.)
        losses = []
        pending = []
        token_count = padded = 0
        start = time.perf_counter()
        for step in range(steps):
            while len(pending) < batch_size:
                epoch = list(range(n))
                rng.shuffle(epoch)
                # Randomized buckets reduce padding while retaining all samples.
                window = batch_size * 8
                chunks = []
                for j in range(0, n, window):
                    block = sorted(epoch[j:j+window], key=lambda i: len(ids[i]))
                    chunks.extend(block[k:k+batch_size] for k in range(0, len(block), batch_size))
                rng.shuffle(chunks)
                pending.extend(i for chunk in chunks for i in chunk)
            idx = pending[-batch_size:]
            del pending[-batch_size:]
            lengths = [len(ids[i]) for i in idx]
            token_count += sum(lengths)
            padded += max(lengths) * batch_size
            ix = torch.tensor(idx, device=self.device)
            opt.zero_grad(set_to_none=True)
            scores = self.head(self._last(ids, idx))
            if mask is not None:
                scores = scores.masked_fill(~mask[ix], -torch.inf)
            loss = (F.cross_entropy(scores, y[ix], reduction="none") * w[ix]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            losses.append(loss.detach())
            if log_every and (step+1) % log_every == 0:
                print(f"step={step+1} loss={loss.item():.5f}", flush=True)
        opt.zero_grad(set_to_none=True)
        self.adapter.eval()
        trace = torch.stack(losses).cpu()
        if not torch.isfinite(trace).all() or not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError("Non-finite loss or model parameter")
        self.meta = dict(base_path=str(self.path), alphabet=alphabet, head=head,
                         seed=seed, rank=rank, layers=layers, lr=lr, head_lr=head_lr,
                         batch_size=batch_size, steps=steps, trainable=sum(p.numel() for p in params),
                         records=n, examples=steps*batch_size, tokens=token_count,
                         padded_tokens=padded, seconds=time.perf_counter()-start,
                         losses=trace.tolist(), loss=trace.mean().item())
        if out is not None:
            self.save(out)
        return self.meta.copy()

    def save(self, out):
        if self.meta is None:
            raise RuntimeError("No trained model")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.adapter.save_pretrained(str(out / "adapter"), safe_serialization=True,
                                     save_embedding_layers=False)
        save_file(self.head.state_dict(), str(out / "head.safetensors"))
        (out / "engine.json").write_text(json.dumps(self.meta, indent=2, allow_nan=False),
                                         encoding="utf-8")

    def load(self, out):
        from peft import PeftModel
        out = Path(out)
        meta = json.loads((out / "engine.json").read_text(encoding="utf-8"))
        if Path(meta["base_path"]) != self.path:
            raise ValueError("Checkpoint base path mismatch")
        self.reset()
        self._init_head(meta["alphabet"], meta["head"])
        self.head.load_state_dict(load_file(str(out / "head.safetensors")))
        self.head.eval()
        self.adapter = PeftModel.from_pretrained(self.lm, str(out / "adapter"),
                                                 local_files_only=True, is_trainable=False)
        self.adapter.eval()
        self.meta = meta
        return self

    def reset(self):
        if self.adapter is not None:
            self.lm = self.adapter.unload()
        self.adapter = self.head = self.meta = None
        self.lm.requires_grad_(False).eval()

    def close(self):
        self.adapter = self.head = self.lm = self.tok = self.meta = None
        if self.device.type == "cuda":
            import gc
            gc.collect()
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
