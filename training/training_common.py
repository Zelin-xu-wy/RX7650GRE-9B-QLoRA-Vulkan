#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared QLoRA training helpers: model loading/swapping, assertions, assistant-only data.

Designed for transformers 5.27.1 + peft 0.22.0 + bitsandbytes 0.51.0 (ROCm 7.15/7.17 shim).
Model, data, and template paths are configurable via CLI flags or environment variables.
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset

from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
from bitsandbytes.nn import EmbeddingNF4, Linear4bit
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

MODEL_DIR = os.environ.get(
    "QLORA_MODEL_DIR",
    "/path/to/base-hf-model",
)
DATA_DIR = os.environ.get("QLORA_DATA_DIR", "/path/to/data")
TEMPLATE_PATH = os.environ.get(
    "QLORA_CHAT_TEMPLATE",
    str(Path(__file__).with_name("chat_template_assistant_only.jinja")),
)
VOCAB_SIZE = 248320
HIDDEN_SIZE = 4096
LOSS_CHUNK_TOKENS = 32  # v5.3 chunked CE with checkpoint (memory path only)

# v5.1 LoRA profiles, ordered from T5 baseline to full extension.
PROFILE_TARGETS: Dict[str, List[str]] = {
    "q+v": ["q_proj", "v_proj"],
    "qkvo": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "no_mlp": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
    ],
    "full": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}
# v5.1 parameter baselines (r=16, alpha=32, dropout=0.05, bias=none).
PROFILE_EXPECTED: Dict[str, Dict[str, int]] = {
    "q+v": {"modules": 16, "params": 2228224},
    "qkvo": {"modules": 32, "params": 3932160},
    "no_mlp": {"modules": 104, "params": 14942208},
    "full": {"modules": 200, "params": 40108032},
}

DTYPE_NAMES = {"bf16": torch.bfloat16, "fp16": torch.float16}
DTYPE_STR = {torch.bfloat16: "bf16", torch.float16: "fp16"}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def gib(n: int) -> float:
    return n / (1024 ** 3)


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard causal-LM cross entropy: logits[..., :-1, :] predicts labels[..., 1:].

    v5.1 T4 caught the earlier same-position CE bug (loss ~9); this helper is the
    single loss path shared by T4/T5/train_qlora.

    v5.3 memory-path-only change (audit-directed): chunk the shifted token dimension
    into LOSS_CHUNK_TOKENS=32 chunks, cast only one chunk of logits to fp32 inside a
    non-reentrant checkpoint, and accumulate reduction="sum" cross_entropy over all
    valid (non-ignore_index) labels. The final loss divides by the total valid-token
    count, so the mathematical definition (mean CE over valid tokens, ignore_index=-100,
    standard causal shift) is unchanged. This avoids keeping the full seq_len x vocab
    fp32 logits/softmax buffers in GPU memory.
    """
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:]
    valid_count = int((shift_labels != -100).sum().item())
    if valid_count == 0:
        return logits.sum() * 0.0

    flat_logits = shift_logits.reshape(-1, logits.shape[-1])
    flat_labels = shift_labels.reshape(-1)
    total_tokens = int(flat_labels.shape[0])

    def _chunk_ce(chunk_logits: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            chunk_logits.float(),
            chunk_labels,
            ignore_index=-100,
            reduction="sum",
        )

    total = None
    for start in range(0, total_tokens, LOSS_CHUNK_TOKENS):
        end = min(start + LOSS_CHUNK_TOKENS, total_tokens)
        part = checkpoint(
            _chunk_ce,
            flat_logits[start:end],
            flat_labels[start:end],
            use_reentrant=False,
        )
        total = part if total is None else total + part
    assert total is not None
    return total / valid_count


def gpu_used_windows() -> Optional[Dict[str, Any]]:
    """Windows GPU Adapter Memory Dedicated Usage counter (same as B9)."""
    ps = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    script = (
        "Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' | "
        "Select-Object -ExpandProperty CounterSamples | "
        "ForEach-Object { \"$($_.InstanceName),$([math]::Round($_.CookedValue/1GB,3))\" }"
    )
    try:
        out = subprocess.check_output(
            [ps, "-NoProfile", "-Command", script],
            stderr=subprocess.DEVNULL,
            timeout=20,
        ).decode("utf-8", "replace")
    except Exception as exc:
        return {"unavailable": repr(exc)}
    vals = []
    for ln in out.strip().splitlines():
        ln = ln.strip()
        if not ln or "," not in ln:
            continue
        name, val = ln.rsplit(",", 1)
        try:
            vals.append((name, float(val)))
        except ValueError:
            pass
    if not vals:
        return {"unavailable": "no samples"}
    nums = [v for _, v in vals]
    return {
        "max_GiB": max(nums),
        "sum_GiB": sum(nums),
        "detail": vals,
    }


class WholeCardPoller:
    """Background sampler for Windows GPU Adapter Memory Dedicated Usage.

    The stage snapshots show exact state at checkpoints; this poller catches
    transient whole-card peaks during a long load/forward/backward. Failures
    are ignored so it can never mask the explicit stage readings.
    """

    def __init__(self, interval_s: float = 0.75):
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Tuple[float, float]] = []
        self.max_GiB: float = 0.0
        self.unavailable_reason: Optional[str] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            r = gpu_used_windows()
            if r and "max_GiB" in r:
                v = float(r["max_GiB"])
                self.samples.append((time.time(), v))
                if v > self.max_GiB:
                    self.max_GiB = v
            else:
                if self.unavailable_reason is None and r:
                    self.unavailable_reason = str(r)
            self._stop.wait(self.interval_s)

    def start(self) -> "WholeCardPoller":
        self._thread = threading.Thread(target=self._run, name="gpu-used-poller", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        return {
            "max_GiB": round(self.max_GiB, 3),
            "samples": len(self.samples),
            "unavailable_reason": self.unavailable_reason,
        }


def mem_snapshot(tag: str, reset_peak: bool = True) -> Dict[str, Any]:
    torch.cuda.synchronize()
    cur = gib(torch.cuda.memory_allocated())
    res = gib(torch.cuda.memory_reserved())
    peak = gib(torch.cuda.max_memory_allocated())
    whole = gpu_used_windows()
    rec: Dict[str, Any] = {
        "stage": tag,
        "allocated_GiB": round(cur, 3),
        "reserved_GiB": round(res, 3),
        "stage_peak_allocated_GiB": round(peak, 3),
        "whole_card_used": whole,
    }
    if whole and "max_GiB" in whole:
        rec["whole_card_used_GiB"] = round(float(whole["max_GiB"]), 3)
        log(
            f"  [MEM {tag}] allocated={cur:.3f} GiB reserved={res:.3f} GiB "
            f"stage_peak={peak:.3f} GiB whole_card_used={whole['max_GiB']:.3f} GiB "
            f"(sum={whole['sum_GiB']:.3f})"
        )
    else:
        rec["whole_card_used_GiB"] = None
        log(
            f"  [MEM {tag}] allocated={cur:.3f} GiB reserved={res:.3f} GiB "
            f"stage_peak={peak:.3f} GiB whole_card_used=UNAVAILABLE ({whole})"
        )
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    return rec


def get_info_list(info: Dict[str, Any], *keys: str) -> List[Any]:
    for k in keys:
        if k in info:
            v = info[k]
            return list(v) if v is not None else []
    return []


def assert_loading_info(loading_info: Dict[str, Any]) -> Dict[str, Any]:
    log(f"loading_info keys={list(loading_info.keys())}")
    missing = get_info_list(loading_info, "missing_keys")
    mismatched = get_info_list(loading_info, "mismatched_keys")
    unexpected = get_info_list(loading_info, "unexpected_keys")
    errors = get_info_list(loading_info, "error_msgs")
    bad_unexpected = [k for k in unexpected if not re.match(r"^mtp\.", str(k))]
    log(
        f"loading_info: missing={len(missing)} mismatched={len(mismatched)} "
        f"unexpected={len(unexpected)} unexpected_mtp={len(unexpected) - len(bad_unexpected)} "
        f"unexpected_bad={len(bad_unexpected)} errors={len(errors)}"
    )
    if missing:
        log(f"  missing sample: {missing[:10]}")
    if mismatched:
        log(f"  mismatched sample: {mismatched[:10]}")
    if unexpected:
        log(f"  unexpected sample: {unexpected[:10]}")
    if errors:
        log(f"  error_msgs sample: {errors[:10]}")
    assert missing == [], f"missing_keys must be []: {missing[:10]}"
    assert mismatched == [], f"mismatched_keys must be []: {mismatched[:10]}"
    assert bad_unexpected == [], f"unexpected keys not matching ^mtp.*: {bad_unexpected[:10]}"
    assert errors == [], f"loading errors: {errors[:10]}"
    return {
        "missing": len(missing),
        "mismatched": len(mismatched),
        "unexpected_total": len(unexpected),
        "unexpected_mtp": len(unexpected) - len(bad_unexpected),
        "unexpected_bad": len(bad_unexpected),
    }


def get_base_model(model: nn.Module) -> nn.Module:
    if isinstance(model, PeftModel):
        return model.get_base_model()
    if hasattr(model, "get_base_model"):
        try:
            return model.get_base_model()
        except Exception:
            pass
    return model


def assert_lm_head(
    model: nn.Module,
    dtype: torch.dtype,
    tag: str,
    require_plain_linear: bool = True,
) -> Dict[str, Any]:
    base = get_base_model(model)
    head = base.lm_head
    w = head.weight
    info = {
        "tag": tag,
        "head_type": type(head).__name__,
        "dtype": str(w.dtype),
        "shape": list(w.shape),
        "requires_grad": bool(w.requires_grad),
        "device": str(w.device),
        "dtype_ok": w.dtype == dtype,
        "shape_ok": tuple(w.shape) == (VOCAB_SIZE, HIDDEN_SIZE),
        "requires_grad_false": (w.requires_grad is False),
        "device_cuda0": (w.device.type == "cuda" and w.device.index == 0),
        "plain_linear_ok": (type(head) is nn.Linear) if require_plain_linear else True,
    }
    log(f"  [LM_HEAD {tag}] {json.dumps(info, ensure_ascii=False)}")
    assert info["dtype_ok"], f"{tag}: lm_head dtype {w.dtype} != {dtype}"
    assert info["shape_ok"], f"{tag}: lm_head shape {tuple(w.shape)} != ({VOCAB_SIZE},{HIDDEN_SIZE})"
    assert info["requires_grad_false"], f"{tag}: lm_head.weight.requires_grad must be False"
    assert info["device_cuda0"], f"{tag}: lm_head device {w.device} not cuda:0"
    if require_plain_linear:
        assert info["plain_linear_ok"], f"{tag}: lm_head must be plain nn.Linear, got {type(head).__name__}"
    return info


def assert_all_params_on_gpu(model: nn.Module, tag: str) -> Dict[str, Any]:
    bad: List[Tuple[str, str]] = []
    total = 0
    n_params = 0
    for name, p in model.named_parameters():
        n_params += 1
        total += p.numel()
        if p.device.type != "cuda" or p.device.index != 0:
            bad.append((name, str(p.device)))
    log(f"  [ALL_GPU {tag}] named_parameters={n_params} elements={total} non_cuda0={len(bad)}")
    if bad:
        log(f"    non_cuda0 sample: {bad[:10]}")
    assert not bad, f"{tag}: {len(bad)} parameters not on cuda:0: {bad[:5]}"
    return {"named_parameters": n_params, "elements": total, "non_cuda0": 0}


def assert_embedding_nf4(model: nn.Module, tag: str) -> Dict[str, Any]:
    base = get_base_model(model)
    emb = base.model.language_model.embed_tokens
    info = {
        "type": type(emb).__name__,
        "weight_type": type(emb.weight).__name__,
        "device": str(emb.weight.device),
        "num_embeddings": int(emb.num_embeddings),
        "embedding_dim": int(emb.embedding_dim),
        "has_quant_state": hasattr(emb.weight, "quant_state") and emb.weight.quant_state is not None,
        "is_params4bit": type(emb.weight).__name__ == "Params4bit",
    }
    log(f"  [EMBED {tag}] {json.dumps(info, ensure_ascii=False)}")
    assert isinstance(emb, EmbeddingNF4), f"{tag}: embed_tokens is {type(emb).__name__}, expected EmbeddingNF4"
    assert info["num_embeddings"] == VOCAB_SIZE and info["embedding_dim"] == HIDDEN_SIZE
    assert info["has_quant_state"], f"{tag}: EmbeddingNF4 weight has no quant_state"
    assert info["is_params4bit"], f"{tag}: EmbeddingNF4 weight type {info['weight_type']} != Params4bit"
    assert info["device"].startswith("cuda:0"), f"{tag}: EmbeddingNF4 weight on {info['device']}"
    return info


def assert_peft_lora(model: nn.Module, profile: str) -> Dict[str, Any]:
    base = get_base_model(model)
    peft_cfg = model.peft_config["default"]
    lora_names = [n for n, _ in model.named_parameters() if "lora_" in n]
    a_weight_names = [n for n in lora_names if ".lora_A." in n and n.endswith(".weight")]
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for _, p in trainable)
    lora_param_count = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    lora_bad_frozen = []
    for n, _ in trainable:
        if "lm_head" in n or "embed_tokens" in n:
            lora_bad_frozen.append(n)
    # Check module tree for LoRA under lm_head / embed_tokens.
    bad_modules = []
    for n, m in model.named_modules():
        if ("lm_head" in n or "embed_tokens" in n) and (
            "lora_A" in n or "lora_B" in n or "lora_embedding" in n
        ):
            bad_modules.append(n)
    modules_to_save = list(getattr(peft_cfg, "modules_to_save", None) or [])
    info = {
        "profile": profile,
        "target_modules": list(peft_cfg.target_modules),
        "r": int(peft_cfg.r),
        "lora_alpha": int(peft_cfg.lora_alpha),
        "lora_dropout": float(peft_cfg.lora_dropout),
        "lora_modules_counted": len(a_weight_names),
        "lora_param_count": lora_param_count,
        "trainable_param_count": trainable_count,
        "trainable_named_params": len(trainable),
        "modules_to_save": modules_to_save,
        "lora_under_frozen_bad": bad_modules + lora_bad_frozen,
        "base_lm_head_type": type(base.lm_head).__name__,
        "base_lm_head_requires_grad": bool(base.lm_head.weight.requires_grad),
    }
    log(f"  [PEFT {profile}] {json.dumps(info, ensure_ascii=False)}")
    exp = PROFILE_EXPECTED[profile]
    assert info["r"] == 16 and info["lora_alpha"] == 32
    assert abs(info["lora_dropout"] - 0.05) < 1e-9
    assert info["lora_modules_counted"] == exp["modules"], (
        f"profile {profile}: LoRA modules {info['lora_modules_counted']} != {exp['modules']}"
    )
    assert info["trainable_param_count"] == exp["params"], (
        f"profile {profile}: trainable {info['trainable_param_count']} != {exp['params']}"
    )
    assert lora_param_count == trainable_count, "all trainable params must be LoRA params"
    assert not bad_modules and not lora_bad_frozen, (
        f"LoRA leaked into frozen lm_head/embedding: {bad_modules + lora_bad_frozen[:5]}"
    )
    assert "lm_head" not in modules_to_save and "embed_tokens" not in modules_to_save
    assert info["base_lm_head_type"] == "Linear", f"lm_head became {info['base_lm_head_type']}"
    assert info["base_lm_head_requires_grad"] is False
    assert_embedding_nf4(model, f"peft {profile}")
    # all trainable params on cuda:0
    bad_dev = [(n, str(p.device)) for n, p in trainable if p.device.type != "cuda" or p.device.index != 0]
    assert not bad_dev, f"trainable params not on cuda:0: {bad_dev[:5]}"
    return info


def load_safetensors_tensor(key: str) -> torch.Tensor:
    idx_path = os.path.join(MODEL_DIR, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        assert key in wm, f"{key} not in weight_map"
        shard = os.path.join(MODEL_DIR, wm[key])
    else:
        shard = os.path.join(MODEL_DIR, "model.safetensors")
    assert os.path.exists(shard), f"shard missing (model not complete?): {shard}"
    from safetensors import safe_open

    with safe_open(shard, framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
    log(f"  [SAFETENSORS] loaded {key} from {os.path.basename(shard)} shape={list(t.shape)} dtype={t.dtype}")
    return t


def build_v51_model(
    lora_profile: str = "q+v",
    dtype_name: str = "bf16",
    add_lora: bool = True,
    record_memory: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Assemble the v5.1 training model in the reviewed order.

    Order:
      A. 4-bit load (lm_head initially 4-bit; llm_int8_skip_modules=[]).
      B. Assert loading info / tie_word_embeddings.
      C. Delete visual -> gc/empty_cache.
      D. Replace bf16 embed_tokens with EmbeddingNF4 (old bf16 copied to CPU,
         removed from GPU before quantizing new embedding).
      E. Free 4-bit lm_head; load original bf16 lm_head.weight to CPU; install
         plain bf16 nn.Linear frozen head on cuda:0.
      F. prepare_model_for_kbit_training with lm_head temporarily shielded from
         peft 0.22's generic bf16/fp16 -> fp32 cast (the head is already the
         final bf16 frozen head; shield only avoids upcasting it), then restore
         and assert dtype/shape/requires_grad/device.
      G. Assert every parameter on cuda:0; wrap LoRA (r16/alpha32/dropout0.05)
         and assert no LoRA/modules_to_save on lm_head/embedding; counts match v5.1.
    """
    assert lora_profile in PROFILE_TARGETS, f"unknown profile {lora_profile}"
    assert dtype_name in DTYPE_NAMES, f"unknown dtype {dtype_name}"
    dtype = DTYPE_NAMES[dtype_name]
    log("=" * 78)
    log(f"build_v51_model: profile={lora_profile} dtype={dtype_name} add_lora={add_lora}")
    log(f"torch={torch.__version__} hip={getattr(torch.version, 'hip', None)} device={torch.cuda.get_device_name(0)}")
    log("=" * 78)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stages: List[Dict[str, Any]] = []
    global_peak = {"allocated_GiB": 0.0, "whole_card_GiB": 0.0}
    baseline_whole = gpu_used_windows()
    log(f"  [BASELINE] before CUDA init whole_card_used={baseline_whole}")

    def stage(tag: str) -> Dict[str, Any]:
        nonlocal global_peak
        rec = mem_snapshot(tag) if record_memory else {"stage": tag}
        if record_memory:
            global_peak["allocated_GiB"] = max(
                global_peak["allocated_GiB"], float(rec["stage_peak_allocated_GiB"])
            )
            if rec.get("whole_card_used_GiB") is not None:
                global_peak["whole_card_GiB"] = max(
                    global_peak["whole_card_GiB"], float(rec["whole_card_used_GiB"])
                )
        stages.append(rec)
        return rec

    stage("before_load")

    assert os.path.isdir(MODEL_DIR), f"model dir missing: {MODEL_DIR}"
    # Fail fast if model shards are not complete.
    idx_path = os.path.join(MODEL_DIR, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        missing_files = sorted({fn for fn in wm.values() if not os.path.exists(os.path.join(MODEL_DIR, fn))})
        assert not missing_files, f"model shards missing (A-line not complete): {missing_files}"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_storage=torch.uint8,
        # [] (not None) is required so bitsandbytes does NOT auto-skip lm_head;
        # lm_head must start as 4-bit per v5.1.
        llm_int8_skip_modules=[],
    )
    t0 = time.time()
    model, loading_info = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR,
        dtype=dtype,
        device_map={"": 0},
        quantization_config=bnb_cfg,
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        use_kernels=False,  # transformers 5.27 auto-kernelize hits kernels-community/activation trust error offline
        output_loading_info=True,
    )
    log(f"  loaded model in {time.time() - t0:.1f}s class={type(model).__name__}")
    assert type(model) is Qwen3_5ForConditionalGeneration, f"unexpected model class {type(model).__name__}"
    assert model.config.tie_word_embeddings is False, "tie_word_embeddings must be False"
    info = {"loading_info": assert_loading_info(loading_info), "stages": stages, "dtype": dtype_name}
    log(f"  initial lm_head type={type(model.lm_head).__name__} weight_type={type(model.lm_head.weight).__name__} dtype={model.lm_head.weight.dtype}")
    assert isinstance(model.lm_head, Linear4bit), (
        f"initial lm_head must be 4-bit Linear4bit, got {type(model.lm_head).__name__}"
    )
    stage("after_load_4bit")

    # C. Delete visual tower.
    assert hasattr(model.model, "visual"), "model.model.visual not found"
    visual_params = sum(p.numel() for p in model.model.visual.parameters())
    log(f"  deleting model.model.visual: params={visual_params}")
    delattr(model.model, "visual")
    gc.collect()
    torch.cuda.empty_cache()
    assert not hasattr(model.model, "visual"), "visual still present"
    stage("after_del_visual")

    # D. Replace embedding with EmbeddingNF4.
    old_embed = model.model.language_model.embed_tokens
    assert type(old_embed).__name__.startswith("Embedding"), f"unexpected embed type {type(old_embed).__name__}"
    old_weight_cpu = old_embed.weight.detach().to("cpu", copy=True).to(dtype=dtype).contiguous()
    log(f"  old embed_tokens: type={type(old_embed).__name__} weight_dtype={old_embed.weight.dtype} copied_to_cpu={list(old_weight_cpu.shape)} {old_weight_cpu.dtype}")
    # Remove the GPU reference to the old bf16 embedding before quantizing the new one.
    model.model.language_model.embed_tokens = None
    del old_embed
    gc.collect()
    torch.cuda.empty_cache()
    emb = EmbeddingNF4(VOCAB_SIZE, HIDDEN_SIZE, dtype=dtype)
    with torch.no_grad():
        emb.load_state_dict({"weight": old_weight_cpu})
    del old_weight_cpu
    gc.collect()
    emb = emb.to("cuda:0")
    model.model.language_model.embed_tokens = emb
    gc.collect()
    torch.cuda.empty_cache()
    emb_info = assert_embedding_nf4(model, "after_replace")
    info["embedding"] = emb_info
    stage("after_embedding_nf4")

    # E. Free 4-bit lm_head, install bf16 frozen plain Linear lm_head.
    log("  loading original bf16 lm_head.weight from safetensors (CPU)...")
    lm_head_cpu_src = load_safetensors_tensor("lm_head.weight")
    assert tuple(lm_head_cpu_src.shape) == (VOCAB_SIZE, HIDDEN_SIZE)
    new_head = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False, dtype=dtype)
    with torch.no_grad():
        new_head.weight.copy_(lm_head_cpu_src.to(dtype=dtype))
    del lm_head_cpu_src
    gc.collect()
    new_head.requires_grad_(False)
    log(f"  new lm_head CPU: type={type(new_head).__name__} dtype={new_head.weight.dtype} shape={list(new_head.weight.shape)} requires_grad={new_head.weight.requires_grad}")
    old_head = model.lm_head
    model.lm_head = None
    del old_head
    gc.collect()
    torch.cuda.empty_cache()
    stage("after_free_4bit_lm_head")

    new_head = new_head.to("cuda:0")
    model.lm_head = new_head
    gc.collect()
    torch.cuda.empty_cache()
    head_info = assert_lm_head(model, dtype, "after_install_bf16_frozen", require_plain_linear=True)
    info["lm_head"] = head_info
    log(f"  after swap: lm_head type={type(model.lm_head).__name__} dtype={model.lm_head.weight.dtype} requires_grad={model.lm_head.weight.requires_grad}")
    stage("after_install_bf16_lm_head")

    # F. prepare_model_for_kbit_training.
    # peft 0.22 casts every bf16/fp16 non-Params4bit param to fp32. Our final lm_head
    # is a plain bf16 nn.Linear (not Params4bit), so the generic cast would turn it
    # into fp32 (~3.79GiB) and violate v5.1. Shield it during the generic cast,
    # restore the exact same frozen bf16 head afterward, then assert.
    saved_head = model.lm_head
    model.lm_head = nn.Identity()
    log("  calling prepare_model_for_kbit_training(use_gradient_checkpointing=True, activation_checkpointing_kwargs={'use_reentrant': False}) with lm_head temporarily shielded from fp32 cast")
    prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        auto_clear_cache=False,  # avoid ROCm empty_cache while bf16->fp32 casts may still be in flight
    )
    torch.cuda.synchronize()
    model.lm_head = saved_head
    model.config.use_cache = False
    gc.collect()
    torch.cuda.empty_cache()
    assert model.lm_head is saved_head
    head_after_prepare = assert_lm_head(model, dtype, "after_prepare_model_for_kbit_training", require_plain_linear=True)
    info["lm_head_after_prepare"] = head_after_prepare
    log(f"  prepare done: lm_head dtype={model.lm_head.weight.dtype} requires_grad={model.lm_head.weight.requires_grad}; use_cache={model.config.use_cache}")
    stage("after_prepare_restore_lm_head")

    # G. Full parameter device check (not just hf_device_map).
    gpu_info = assert_all_params_on_gpu(model, "base_after_v51_assembly")
    info["base_all_gpu"] = gpu_info
    log(f"  activation checkpointing flags: is_activation_checkpointing={getattr(model, 'is_activation_checkpointing', None)} use_cache={model.config.use_cache}")

    if add_lora:
        targets = PROFILE_TARGETS[lora_profile]
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        lora_info = assert_peft_lora(model, lora_profile)
        info["lora"] = lora_info
        assert_all_params_on_gpu(model, f"peft_{lora_profile}")
        model.train()
        get_base_model(model).config.use_cache = False
        gc.collect()
        torch.cuda.empty_cache()
        stage("after_peft_lora_clean")
        # assert lm_head again after PEFT wrapping
        head_after_peft = assert_lm_head(model, dtype, "after_peft_wrap", require_plain_linear=True)
        info["lm_head_after_peft"] = head_after_peft
        info["trainable_params"] = lora_info["trainable_param_count"]
        model.print_trainable_parameters()
    else:
        info["lora"] = None
        model.eval()

    info["global_peak_allocated_GiB"] = round(global_peak["allocated_GiB"], 3)
    info["max_stage_whole_card_used_GiB"] = round(global_peak["whole_card_GiB"], 3)
    info["baseline_whole_card_used"] = baseline_whole
    info["stages"] = stages
    log(f"  BUILD_SUMMARY: global_peak_allocated={info['global_peak_allocated_GiB']:.3f} GiB max_stage_whole_card_used={info['max_stage_whole_card_used_GiB']:.3f} GiB")
    return model, info


# ---------------------------------------------------------------------------
# Assistant-only tokenization / dataset
# ---------------------------------------------------------------------------
def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=True)
    tok.padding_side = "right"
    # Do not set a global truncation; tokenization is done without truncation and
    # over-length whole samples are discarded outside apply_chat_template.
    return tok


def load_records(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
            if limit is not None and len(recs) >= limit:
                break
    return recs


def tokenize_example(
    messages: List[Dict[str, Any]],
    tokenizer,
    chat_template: str,
    max_length: int,
) -> Tuple[Optional[List[int]], Optional[List[int]], Dict[str, Any]]:
    out = tokenizer.apply_chat_template(
        messages,
        chat_template=chat_template,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
        padding=False,
        truncation=False,
        sanitize_control_tokens=False,
    )
    ids = list(out["input_ids"])
    mask = list(out["assistant_masks"])
    assert len(ids) == len(mask), f"mask len {len(mask)} != ids len {len(ids)}"
    n_assist = sum(1 for m in messages if m.get("role") == "assistant")
    segs = 0
    in_seg = False
    for v in mask:
        if v and not in_seg:
            segs += 1
            in_seg = True
        elif not v:
            in_seg = False
    assert n_assist > 0 and sum(mask) > 0, "assistant mask is empty"
    assert segs == n_assist, f"assistant mask segments {segs} != assistant turns {n_assist}"
    meta = {
        "total_tokens": len(ids),
        "assistant_tokens": sum(mask),
        "assistant_turns": n_assist,
    }
    if len(ids) > max_length:
        return None, None, meta
    labels = [int(t) if int(m) else -100 for t, m in zip(ids, mask)]
    return ids, labels, meta


class AssistantOnlyDataset(Dataset):
    """Tokenize full conversations without truncation; discard samples > max_length."""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_length: int = 384,
        max_samples: Optional[int] = None,
        chat_template_path: str = TEMPLATE_PATH,
        verbose: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
        self.features: List[Dict[str, List[int]]] = []
        self.stats = {
            "path": jsonl_path,
            "max_length": max_length,
            "seen": 0,
            "kept": 0,
            "discarded_over_length": 0,
            "discarded_empty_mask": 0,
            "total_tokens_kept": 0,
            "assistant_tokens_kept": 0,
            "max_len_seen": 0,
        }
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.stats["seen"] += 1
                rec = json.loads(line)
                try:
                    ids, labels, meta = tokenize_example(
                        rec["messages"], tokenizer, self.chat_template, max_length
                    )
                except AssertionError:
                    self.stats["discarded_empty_mask"] += 1
                    continue
                self.stats["max_len_seen"] = max(self.stats["max_len_seen"], meta["total_tokens"])
                if ids is None:
                    self.stats["discarded_over_length"] += 1
                    continue
                self.features.append(
                    {
                        "input_ids": ids,
                        "labels": labels,
                        "attention_mask": [1] * len(ids),
                    }
                )
                self.stats["kept"] += 1
                self.stats["total_tokens_kept"] += len(ids)
                self.stats["assistant_tokens_kept"] += meta["assistant_tokens"]
                if max_samples is not None and len(self.features) >= max_samples:
                    break
        if verbose:
            log(f"  [DATA] {json.dumps(self.stats, ensure_ascii=False)}")
        assert len(self.features) > 0, f"no usable samples from {jsonl_path} at max_length={max_length}"

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.features[idx]


class AssistantOnlyCollator:
    def __init__(self, pad_token_id: int, pad_to_length: Optional[int] = None):
        self.pad_token_id = int(pad_token_id)
        self.pad_to_length = int(pad_to_length) if pad_to_length is not None else None

    def __call__(self, batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        bsz = len(batch)
        batch_max = max(len(x["input_ids"]) for x in batch)
        max_len = self.pad_to_length if self.pad_to_length is not None else batch_max
        assert batch_max <= max_len, f"sample length {batch_max} > pad_to_length {max_len}"
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            n = len(x["input_ids"])
            input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(x["attention_mask"], dtype=torch.long)
            labels[i, :n] = torch.tensor(x["labels"], dtype=torch.long)
        # Right padding check: every sample's real tokens are a prefix.
        for i, x in enumerate(batch):
            n = len(x["input_ids"])
            assert int(attention_mask[i, :n].sum()) == n
            if n < max_len:
                assert int(attention_mask[i, n:].sum()) == 0
                assert bool((labels[i, n:] == -100).all())
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def check_model_for_training(model: nn.Module, dtype_name: str) -> None:
    dtype = DTYPE_NAMES[dtype_name]
    assert_lm_head(model, dtype, "pre_train", require_plain_linear=True)
    assert_all_params_on_gpu(model, "pre_train")
    assert_embedding_nf4(model, "pre_train")
    base = get_base_model(model)
    assert getattr(base, "is_activation_checkpointing", False) is True, (
        "activation/gradient checkpointing not enabled; call build_v51_model"
    )
    assert getattr(base.config, "use_cache", None) is False, "use_cache must be False"