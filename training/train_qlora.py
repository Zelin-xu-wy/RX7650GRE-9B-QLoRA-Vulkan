#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v5.4 QLoRA training script for DeepSeek-V4-Pro-Qwen3.5-9B (heretic-hf).

Locked pilot baseline (v5.4 final):
- profile q+v (16 modules / 2,228,224 trainable params), seq_len=256, batch=1,
  grad_accum=16, 1 epoch, lr=1e-4, save_steps=50.
- Only q+v / seq=256 is the pre-training baseline; higher LoRA profiles and
  seq=384 are deferred A/B experiments. seq=192 is not used.

Key v5.4 constraints enforced here:
- Load via AutoModelForImageTextToText / Qwen3_5ForConditionalGeneration (never AutoModelForCausalLM).
- 4-bit load initially with lm_head 4-bit, then delete visual, replace embed_tokens with
  EmbeddingNF4, free 4-bit lm_head, install plain bf16 (or fp16 fallback) frozen lm_head.
- prepare_model_for_kbit_training(...) + LM head assertions live in training_common.build_v51_model;
  this script refuses to train unless check_model_for_training passes.
- Assistant-only loss via custom jinja {% generation %} template: mask system/user and empty
  think blocks; keep <|im_end|>; multi-turn per-turn masks; right padding; over-length whole
  samples are discarded (no right truncation inside apply_chat_template).
- AdamW, batch=1, grad_accum=16 default, gradient checkpointing use_reentrant=False, use_cache=False.
- Saves ONLY PEFT adapter directories (+ optimizer/scheduler/RNG trainer_state.pt); never saves
  full base model; never calls merge_and_unload.
- Runtime memory gates (audit P0-1): preflight Windows desktop baseline must be <=0.525 GiB;
  PyTorch allocated peak <=7.0 GiB; whole-card used <=7.4 GiB; exceeding any gate raises and stops.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
import traceback
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from bitsandbytes.nn.modules import Embedding4bit

from training_common import (
    DATA_DIR,
    DTYPE_NAMES,
    MODEL_DIR,
    PROFILE_EXPECTED,
    PROFILE_TARGETS,
    AssistantOnlyCollator,
    AssistantOnlyDataset,
    PeftModel,
    WholeCardPoller,
    assert_lm_head,
    assert_peft_lora,
    build_v51_model,
    causal_lm_loss,
    check_model_for_training,
    gib,
    gpu_used_windows,
    load_tokenizer,
    log,
    mem_snapshot,
)

VOCAB_SIZE = 248320
BASELINE_MAX_GIB = 0.525
ALLOCATED_LIMIT_GIB = 7.0
WHOLE_CARD_LIMIT_GIB = 7.4


@contextmanager
def peft_load_key_scan_skip_embedding_serialization():
    orig = Embedding4bit._save_to_state_dict

    def _skip(self, destination, prefix, keep_vars):
        return None

    Embedding4bit._save_to_state_dict = _skip
    try:
        yield
    finally:
        Embedding4bit._save_to_state_dict = orig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="v5.4 QLoRA training (adapter-only save, locked baseline)")
    ap.add_argument("--model_path", default=MODEL_DIR)
    ap.add_argument("--data_path", "--train_file", dest="data_path", default=f"{DATA_DIR}/train.jsonl")
    ap.add_argument("--output_dir", default="/mnt/d/ai/train/psyche-qlora/output")
    ap.add_argument("--profile", choices=list(PROFILE_TARGETS), default="q+v",
                    help="LoRA profile; v5.4 baseline is q+v")
    ap.add_argument("--dtype", choices=sorted(DTYPE_NAMES), default="bf16")
    ap.add_argument("--max_length", type=int, default=256,
                    help="locked baseline seq_len=256 (384/higher profiles are deferred A/B)")
    ap.add_argument("--limit", "--max_samples", dest="limit", type=int, default=0,
                    help="optional max usable samples (0=all)")
    ap.add_argument("--num_train_epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=0, help="optimizer steps limit, 0=epochs")
    ap.add_argument("--stop_after_step", type=int, default=0,
                    help="cleanly stop and save state after this optimizer step (for T8 resume tests); 0=off")
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--log_steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume_from_checkpoint", default="", help="checkpoint dir with adapter + trainer_state.pt")
    ap.add_argument("--init_adapter_from", default="",
                    help="checkpoint dir with adapter weights only; load adapter but NOT trainer_state.pt; "
                         "optimizer/scheduler/step/epoch/RNG start fresh; mutually exclusive with --resume_from_checkpoint")
    ap.add_argument("--result_id", default="")
    ap.add_argument("--baseline_max_gib", type=float, default=BASELINE_MAX_GIB)
    ap.add_argument("--allocated_limit_gib", type=float, default=ALLOCATED_LIMIT_GIB)
    ap.add_argument("--whole_limit_gib", type=float, default=WHOLE_CARD_LIMIT_GIB)
    return ap


def save_adapter_only(model, output_dir: str, step: int) -> str:
    """Save only PEFT adapter (+ tokenizer is saved once separately).

    P0-3 fix: do not let PEFT call model.state_dict() over the whole model, because
    the bitsandbytes Embedding4bit module cannot be serialized. Collect only the
    trainable LoRA parameters and pass them explicitly via state_dict=.
    """
    from safetensors.torch import load_file

    out = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(out, exist_ok=True)
    assert hasattr(model, "save_pretrained"), "model has no save_pretrained"
    adapter_sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.named_parameters()
        if v.requires_grad
    }
    param_count = int(sum(v.numel() for v in adapter_sd.values()))
    assert param_count == 2228224, f"unexpected adapter param count: {param_count} != 2228224"
    banned_prefixes = ("embedding", "lm_head", "base_layer")
    banned = [k for k in adapter_sd if any(tok in k.lower() for tok in banned_prefixes)]
    assert not banned, f"unexpected non-adapter keys in adapter state_dict: {banned[:5]}"
    assert all(("lora_A" in k or "lora_B" in k) for k in adapter_sd), "adapter state_dict contains non-LoRA keys"
    log(f"  [SAVE] adapter state_dict tensors={len(adapter_sd)} params={param_count}")

    model.save_pretrained(out, state_dict=adapter_sd, safe_serialization=True)

    files = sorted(os.listdir(out))
    log(f"  [SAVE] adapter step={step} dir={out} files={files}")
    assert "adapter_config.json" in files, f"adapter_config.json missing in {out}"
    assert any(f.startswith("adapter_model.") for f in files), f"adapter_model.* missing in {out}"

    weight_files = [f for f in files if f.startswith("adapter_model.") and f.endswith(".safetensors")]
    assert len(weight_files) == 1, f"expected exactly one adapter_model.safetensors in {out}, got {weight_files}"
    saved_sd = load_file(os.path.join(out, weight_files[0]))
    saved_count = int(sum(v.numel() for v in saved_sd.values()))
    assert saved_count == 2228224, f"saved adapter param count: {saved_count} != 2228224"
    saved_banned = [k for k in saved_sd if any(tok in k.lower() for tok in banned_prefixes)]
    assert not saved_banned, f"saved adapter contains forbidden keys: {saved_banned[:5]}"
    assert all(("lora_A" in k or "lora_B" in k) for k in saved_sd), "saved adapter contains non-LoRA keys"
    assert all(".default." not in k for k in saved_sd), "saved adapter keys still contain adapter name '.default.'"
    log(f"  [SAVE] adapter self-check OK tensors={len(saved_sd)} params={saved_count} keys_sample={sorted(saved_sd)[:2]}")

    total_bytes = sum(
        os.path.getsize(os.path.join(out, f)) for f in files if os.path.isfile(os.path.join(out, f))
    )
    assert total_bytes < 1024 * 1024 * 1024, f"adapter dir unexpectedly large ({total_bytes} bytes)"
    return out


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    output_dir: str,
    step: int,
    meta: Dict[str, Any],
) -> str:
    """Save PEFT adapter + full resumable trainer state (T8)."""
    out = save_adapter_only(model, output_dir, step)
    state: Dict[str, Any] = dict(meta)
    state.update(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda_all": torch.cuda.get_rng_state_all(),
            },
        }
    )
    state_path = os.path.join(out, "trainer_state.pt")
    torch.save(state, state_path)
    assert os.path.isfile(state_path), f"trainer_state.pt missing: {state_path}"
    log(f"  [SAVE] trainer_state step={step} bytes={os.path.getsize(state_path)} path={state_path}")
    return out


def load_trainer_state(path: str) -> Dict[str, Any]:
    state_path = os.path.join(path, "trainer_state.pt")
    assert os.path.isfile(state_path), f"resume requires trainer_state.pt, missing: {state_path}"
    try:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(state_path, map_location="cpu")
    assert isinstance(state, dict), f"bad trainer_state type: {type(state)}"
    for key in ("optimizer_step", "micro_count", "epoch_index", "pos_in_epoch", "history",
                "optimizer", "scheduler", "rng", "total_steps", "config"):
        assert key in state, f"trainer_state missing key: {key}"
    return state


def restore_rng(rng: Dict[str, Any]) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    torch.cuda.set_rng_state_all(rng["torch_cuda_all"])


def _safe_whole_gib() -> float:
    w = gpu_used_windows()
    if w and "max_GiB" in w:
        return float(w["max_GiB"])
    return float("nan")


def run(args: argparse.Namespace) -> bool:
    if os.path.abspath(args.model_path) != os.path.abspath(MODEL_DIR):
        import training_common
        training_common.MODEL_DIR = os.path.abspath(args.model_path)
    result_id = args.result_id or f"TRAIN-V52-{time.strftime('%Y%m%d-%H%M%S')}"
    print("=" * 78)
    print(f"v5.4 QLoRA training RESULT_ID={result_id}")
    print(
        f"profile={args.profile} dtype={args.dtype} max_length={args.max_length} "
        f"epochs={args.num_train_epochs} max_steps={args.max_steps} grad_accum={args.grad_accum} "
        f"lr={args.lr} save_steps={args.save_steps} stop_after_step={args.stop_after_step}"
    )
    print(f"model_path={args.model_path}")
    print(f"data_path={args.data_path}")
    print(f"output_dir={args.output_dir}")
    if args.resume_from_checkpoint and args.init_adapter_from:
        print("TRAIN_EXCEPTION: --resume_from_checkpoint and --init_adapter_from are mutually exclusive")
        print("TRAIN_RESULT: FAIL")
        return False
    if args.init_adapter_from:
        init_dir = args.init_adapter_from
        adapter_files = os.listdir(init_dir) if os.path.isdir(init_dir) else []
        has_adapter_config = "adapter_config.json" in adapter_files
        has_adapter_weights = any(f.startswith("adapter_model.") for f in adapter_files)
        if not os.path.isdir(init_dir) or not has_adapter_config or not has_adapter_weights:
            print(f"TRAIN_EXCEPTION: invalid --init_adapter_from dir (need adapter_config.json + adapter_model.*): {init_dir}")
            print("TRAIN_RESULT: FAIL")
            return False
    print("=" * 78)

    # P0-1 preflight: measure desktop baseline BEFORE CUDA/model allocation.
    pre_whole = gpu_used_windows()
    baseline_gib = float(pre_whole["max_GiB"]) if pre_whole and "max_GiB" in pre_whole else float("nan")
    print(f"PREFLIGHT desktop whole-card baseline={pre_whole} baseline_max_gib={args.baseline_max_gib}")
    if not math.isfinite(baseline_gib):
        print(f"TRAIN_EXCEPTION: baseline whole-card reading unavailable: {pre_whole}")
        print("TRAIN_RESULT: FAIL")
        return False
    if baseline_gib > args.baseline_max_gib + 1e-6:
        print(
            f"TRAIN_EXCEPTION: desktop baseline {baseline_gib:.3f} GiB > allowed "
            f"{args.baseline_max_gib:.3f} GiB; clean desktop/start guard before training"
        )
        print("TRAIN_RESULT: FAIL")
        return False

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    summary: Dict[str, Any] = {
        "result_id": result_id,
        "args": vars(args),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "total_gpu_mem_GiB": round(gib(torch.cuda.get_device_properties(0).total_memory), 3),
        "preflight_baseline_GiB": round(baseline_gib, 3),
    }
    ok = False
    poller: Optional[WholeCardPoller] = None
    train_poller: Optional[WholeCardPoller] = None
    try:
        build_poller = WholeCardPoller(interval_s=0.5).start()
        # 1) Model: v5.4 assembly + assertions.
        if args.resume_from_checkpoint or args.init_adapter_from:
            init_from = args.resume_from_checkpoint or args.init_adapter_from
            if args.init_adapter_from:
                log("init_adapter_from: building v5.4 base without LoRA, then loading adapter weights only "
                    "(trainer_state.pt NOT loaded; optimizer/scheduler/step/epoch/RNG start fresh)")
            else:
                log("resume_from_checkpoint: building v5.4 base without LoRA, then loading adapter")
            base_model, build_info = build_v51_model(
                lora_profile=args.profile,
                dtype_name=args.dtype,
                add_lora=False,
                record_memory=True,
            )
            with peft_load_key_scan_skip_embedding_serialization():
                model = PeftModel.from_pretrained(
                    base_model, init_from, is_trainable=True
                )
            lora_info = assert_peft_lora(model, args.profile)
            model.train()
            summary["lora"] = lora_info
            if args.resume_from_checkpoint:
                summary["resume_from"] = args.resume_from_checkpoint
            else:
                summary["init_adapter_from"] = args.init_adapter_from
        else:
            model, build_info = build_v51_model(
                lora_profile=args.profile,
                dtype_name=args.dtype,
                add_lora=True,
                record_memory=True,
            )
        summary["build"] = build_info
        summary["lora"] = summary.get("lora") or build_info.get("lora")
        check_model_for_training(model, args.dtype)

        tokenizer = load_tokenizer()
        log(
            f"tokenizer: padding_side={tokenizer.padding_side} pad_token_id={tokenizer.pad_token_id} "
            f"eos_token_id={tokenizer.eos_token_id}"
        )
        assert tokenizer.padding_side == "right" and tokenizer.pad_token_id is not None

        # Save tokenizer once (small), plus args metadata. No base model weights.
        tokenizer.save_pretrained(args.output_dir)
        with open(os.path.join(args.output_dir, "training_args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, ensure_ascii=False, indent=2)

        # 2) Data: no truncation inside apply_chat_template; over-length whole samples discarded.
        dataset = AssistantOnlyDataset(
            args.data_path,
            tokenizer,
            max_length=args.max_length,
            max_samples=(args.limit if args.limit and args.limit > 0 else None),
            verbose=True,
        )
        summary["dataset_stats"] = dataset.stats
        collator = AssistantOnlyCollator(tokenizer.pad_token_id, pad_to_length=args.max_length)

        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(trainable) > 0
        summary["trainable_param_count"] = sum(p.numel() for p in trainable)
        assert summary["trainable_param_count"] == PROFILE_EXPECTED[args.profile]["params"]
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
        opt_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
        assert id(base.lm_head.weight) not in opt_ids
        assert id(base.model.language_model.embed_tokens.weight) not in opt_ids

        steps_per_epoch = max(math.ceil(len(dataset) / args.grad_accum), 1)
        if args.max_steps and args.max_steps > 0:
            total_steps = args.max_steps
        else:
            total_steps = max(int(math.ceil(steps_per_epoch * args.num_train_epochs)), 1)
        warmup_steps = int(math.floor(total_steps * args.warmup_ratio))

        def lr_lambda(step_idx: int) -> float:
            if warmup_steps > 0 and step_idx < warmup_steps:
                return float(step_idx + 1) / float(warmup_steps)
            progress = float(step_idx - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            progress = min(max(progress, 0.0), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        model.train()
        base.config.use_cache = False
        gc.collect()
        torch.cuda.empty_cache()

        build_poll = build_poller.stop()
        summary["build_poller"] = build_poll
        log(f"  build poller max whole-card={build_poll}")

        # Resume state (after model/optimizer/scheduler created).
        optimizer_step = 0
        micro_count = 0
        epoch_index = 0
        pos = 0
        history: List[Dict[str, Any]] = []
        start_step = 0
        start_epoch = 0
        start_pos = 0
        state_config = {
            "profile": args.profile,
            "dtype": args.dtype,
            "max_length": args.max_length,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "total_steps": total_steps,
        }
        if args.resume_from_checkpoint:
            state = load_trainer_state(args.resume_from_checkpoint)
            # T8 exact continuity requires same deterministic total_steps/config.
            for k in ("profile", "dtype", "max_length", "grad_accum", "seed", "lr", "warmup_ratio", "total_steps"):
                if state["config"].get(k) != state_config[k]:
                    raise RuntimeError(
                        f"resume config mismatch for {k}: checkpoint={state['config'].get(k)} vs current={state_config[k]}"
                    )
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            optimizer_step = int(state["optimizer_step"])
            micro_count = int(state["micro_count"])
            epoch_index = int(state["epoch_index"])
            pos = int(state["pos_in_epoch"])
            history = list(state["history"])
            restore_rng(state["rng"])
            state_config["resumed_from_step"] = optimizer_step
            summary["resume"] = {
                "checkpoint": args.resume_from_checkpoint,
                "start_step": optimizer_step,
                "start_epoch": epoch_index,
                "start_pos": pos,
                "total_steps": total_steps,
            }
            log(
                f"  [RESUME] loaded adapter + trainer_state from {args.resume_from_checkpoint} "
                f"optimizer_step={optimizer_step} micro_count={micro_count} "
                f"epoch={epoch_index} pos={pos} history={len(history)}"
            )
            start_step, start_epoch, start_pos = optimizer_step, epoch_index, pos
        elif args.init_adapter_from:
            log(
                f"  [INIT_ADAPTER] adapter={args.init_adapter_from} "
                "fresh optimizer/scheduler/step/epoch/RNG; trainer_state.pt not loaded"
            )

        log(
            f"training plan: samples={len(dataset)} micro_per_epoch={len(dataset)} "
            f"steps_per_epoch={steps_per_epoch} total_optimizer_steps={total_steps} "
            f"warmup_steps={warmup_steps} start_step={start_step}"
        )

        train_poller = WholeCardPoller(interval_s=0.4).start()
        max_alloc_seen = 0.0
        max_whole_seen = 0.0
        max_steps_record = total_steps
        effective_stop = args.stop_after_step if args.stop_after_step > start_step else 0
        if start_step >= total_steps:
            raise RuntimeError(f"resume start_step={start_step} >= total_steps={total_steps}; nothing to do")

        def check_mem_gate(tag: str) -> None:
            nonlocal max_alloc_seen, max_whole_seen
            torch.cuda.synchronize()
            alloc_peak = gib(torch.cuda.max_memory_allocated())
            max_alloc_seen = max(max_alloc_seen, alloc_peak)
            poll_whole = float(train_poller.max_GiB) if train_poller is not None else 0.0
            max_whole_seen = max(max_whole_seen, poll_whole)
            if alloc_peak > args.allocated_limit_gib + 1e-9:
                raise RuntimeError(
                    f"MEMORY GATE [{tag}]: allocated peak {alloc_peak:.3f} GiB > {args.allocated_limit_gib:.3f} GiB"
                )
            if poll_whole > args.whole_limit_gib + 1e-9:
                raise RuntimeError(
                    f"MEMORY GATE [{tag}]: whole-card poller {poll_whole:.3f} GiB > {args.whole_limit_gib:.3f} GiB"
                )

        def do_optimizer_step(step_losses: List[float], partial: bool = False) -> None:
            nonlocal optimizer_step, accum_loss, accum_batches, stop, interrupted, accum_start_t, max_alloc_seen, max_whole_seen
            grad_norm_sq = 0.0
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                g = p.grad
                if g is None:
                    raise RuntimeError(f"missing LoRA gradient: {n}")
                if not torch.isfinite(g).all():
                    raise RuntimeError(f"non-finite LoRA gradient: {n}")
                grad_norm_sq += float(g.float().norm().item()) ** 2
            grad_norm = math.sqrt(grad_norm_sq)
            if not math.isfinite(grad_norm) or grad_norm <= 0.0:
                raise RuntimeError(f"invalid LoRA grad norm: {grad_norm}")
            assert base.lm_head.weight.grad is None, "lm_head got grad"
            assert base.model.language_model.embed_tokens.weight.grad is None, "embedding got grad"
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            mean_loss = sum(step_losses) / max(len(step_losses), 1)
            torch.cuda.synchronize()
            dt = time.time() - accum_start_t
            mem = mem_snapshot(f"train_step_{optimizer_step}")
            max_alloc_seen = max(max_alloc_seen, float(mem["stage_peak_allocated_GiB"]))
            if mem.get("whole_card_used_GiB") is not None:
                max_whole_seen = max(max_whole_seen, float(mem["whole_card_used_GiB"]))
            rec = {
                "step": optimizer_step,
                "loss": mean_loss,
                "grad_norm": grad_norm,
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": round(time.time() - t0, 2),
                "step_dt_s": round(dt, 3),
                "allocated_GiB": mem["allocated_GiB"],
                "reserved_GiB": mem["reserved_GiB"],
                "stage_peak_allocated_GiB": mem["stage_peak_allocated_GiB"],
                "whole_card_used_GiB": mem["whole_card_used_GiB"],
            }
            if partial:
                rec["partial"] = True
            history.append(rec)
            if optimizer_step % max(args.log_steps, 1) == 0 or partial:
                log(
                    f"  TRAIN step={optimizer_step}/{total_steps} loss={mean_loss:.4f} "
                    f"grad_norm={grad_norm:.4e} lr={rec['lr']:.3e} dt={dt:.2f}s "
                    f"alloc={mem['allocated_GiB']} peak={mem['stage_peak_allocated_GiB']} "
                    f"whole={mem['whole_card_used_GiB']}"
                )
            # Hard runtime gates (not just logs).
            if float(mem["stage_peak_allocated_GiB"]) > args.allocated_limit_gib + 1e-9:
                raise RuntimeError(
                    f"MEMORY GATE [step {optimizer_step}]: allocated peak "
                    f"{mem['stage_peak_allocated_GiB']:.3f} GiB > {args.allocated_limit_gib:.3f} GiB"
                )
            if mem.get("whole_card_used_GiB") is not None and float(mem["whole_card_used_GiB"]) > args.whole_limit_gib + 1e-9:
                raise RuntimeError(
                    f"MEMORY GATE [step {optimizer_step}]: whole-card "
                    f"{mem['whole_card_used_GiB']:.3f} GiB > {args.whole_limit_gib:.3f} GiB"
                )
            check_mem_gate(f"step_{optimizer_step}")
            if args.save_steps and args.save_steps > 0 and optimizer_step % args.save_steps == 0:
                save_checkpoint(
                    model, optimizer, scheduler, args.output_dir, optimizer_step,
                    {
                        "optimizer_step": optimizer_step,
                        "micro_count": micro_count,
                        "epoch_index": epoch_index,
                        "pos_in_epoch": pos,
                        "history": history,
                        "total_steps": total_steps,
                        "config": state_config,
                    },
                )
            if args.max_steps and args.max_steps > 0 and optimizer_step >= args.max_steps:
                stop = True
            if optimizer_step >= total_steps:
                stop = True
            if effective_stop and optimizer_step >= effective_stop:
                interrupted = True
                stop = True

        stop = False
        interrupted = False
        accum_loss = 0.0
        accum_batches = 0
        accum_start_t = time.time()
        # deterministic per-epoch permutation; resume restores epoch + position
        while epoch_index < args.num_train_epochs and not stop:
            gen = torch.Generator()
            gen.manual_seed(args.seed + epoch_index * 1000)
            order = torch.randperm(len(dataset), generator=gen).tolist()
            if epoch_index == start_epoch:
                pos = start_pos
            else:
                pos = 0
            log(f"epoch {epoch_index + 1}/{args.num_train_epochs}: start_pos={pos} len={len(order)}")
            while pos < len(order) and not stop:
                if optimizer_step >= total_steps:
                    stop = True
                    break
                idx = order[pos]
                pos += 1
                batch = collator([dataset[idx]])
                input_ids = batch["input_ids"].to("cuda:0")
                attention_mask = batch["attention_mask"].to("cuda:0")
                labels = batch["labels"].to("cuda:0")
                step_t0 = time.time()
                if accum_batches == 0:
                    accum_start_t = step_t0
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = out.logits
                assert tuple(logits.shape) == (1, args.max_length, VOCAB_SIZE) or (
                    logits.shape[0] == 1 and logits.shape[1] == input_ids.shape[1] and logits.shape[2] == VOCAB_SIZE
                )
                loss = causal_lm_loss(logits, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at micro {micro_count}: {loss.item()}")
                (loss / args.grad_accum).backward()
                micro_count += 1
                accum_loss += float(loss.item())
                accum_batches += 1
                del out, logits, loss, input_ids, attention_mask, labels, batch
                check_mem_gate(f"micro_{micro_count}")
                if micro_count % args.grad_accum == 0:
                    do_optimizer_step([accum_loss / max(accum_batches, 1)])
                    accum_loss = 0.0
                    accum_batches = 0
            if not stop:
                epoch_index += 1
                pos = 0

        # If a partial accumulation remains, do final step (only if not already interrupted/stopped).
        if accum_batches > 0 and not stop and optimizer_step < total_steps:
            do_optimizer_step([accum_loss / max(accum_batches, 1)], partial=True)
            accum_loss = 0.0
            accum_batches = 0

        # Final adapter+state save (also covers interrupted checkpoint not on save_steps boundary).
        final_dir = save_checkpoint(
            model, optimizer, scheduler, args.output_dir, optimizer_step,
            {
                "optimizer_step": optimizer_step,
                "micro_count": micro_count,
                "epoch_index": epoch_index,
                "pos_in_epoch": pos,
                "history": history,
                "total_steps": total_steps,
                "config": state_config,
            },
        )
        head_final = assert_lm_head(model, DTYPE_NAMES[args.dtype], "after_train", require_plain_linear=True)
        train_poll = train_poller.stop()
        train_poller = None
        max_whole_seen = max(max_whole_seen, float(train_poll.get("max_GiB", 0.0)))
        summary.update(
            {
                "final_adapter_dir": final_dir,
                "optimizer_steps": optimizer_step,
                "micro_batches": micro_count,
                "history": history,
                "final_lm_head": head_final,
                "elapsed_s": round(time.time() - t0, 2),
                "train_poller": train_poll,
                "memory_gates": {
                    "baseline_GiB": round(baseline_gib, 3),
                    "baseline_max_GiB": args.baseline_max_gib,
                    "baseline_ok": baseline_gib <= args.baseline_max_gib + 1e-6,
                    "allocated_peak_GiB": round(max_alloc_seen, 3),
                    "allocated_limit_GiB": args.allocated_limit_gib,
                    "allocated_ok": max_alloc_seen <= args.allocated_limit_gib + 1e-9,
                    "whole_card_max_GiB": round(max_whole_seen, 3),
                    "whole_limit_GiB": args.whole_limit_gib,
                    "whole_ok": max_whole_seen <= args.whole_limit_gib + 1e-9,
                },
                "status": "interrupted" if interrupted else "completed",
            }
        )
        ok = True
        print("TRAIN_SUMMARY_JSON:", json.dumps(summary, ensure_ascii=False, default=str))
        print("TRAIN_RESULT:", "INTERRUPTED" if interrupted else "DONE")
    except Exception as exc:
        print("TRAIN_EXCEPTION:", repr(exc))
        traceback.print_exc()
        summary["exception"] = repr(exc)
        summary["elapsed_s"] = round(time.time() - t0, 2)
        summary["status"] = "failed"
        if train_poller is not None:
            try:
                summary["train_poller_on_fail"] = train_poller.stop()
            except Exception:
                pass
        ok = False
        print("TRAIN_SUMMARY_JSON:", json.dumps(summary, ensure_ascii=False, default=str))
        print("TRAIN_RESULT: FAIL")
    print(f"END {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    return ok


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.resume_from_checkpoint and args.init_adapter_from:
        ap.error("--resume_from_checkpoint and --init_adapter_from are mutually exclusive")
    return 0 if run(args) else 1


if __name__ == "__main__":
    sys.exit(main())