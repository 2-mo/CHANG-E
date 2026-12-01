"""Launch InternVL2 LoRA SFT or multimodal GRPO through ms-swift."""

import argparse
import json
from math import ceil
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .data import read_jsonl, write_json, write_jsonl


def localize_split(dataset, source, target, group_batch=1):
    rows = [{**row, "images": [str((dataset / image).resolve(strict=True)) for image in row["images"]]}
            for row in read_jsonl(dataset / source)]
    n = len(rows)
    if not n:
        raise ValueError(f"Empty split: {source}")
    padded = ceil(n / group_batch) * group_batch
    write_jsonl(target, (rows[index % n] for index in range(padded)))
    return n, padded


def command(args, run, train, val, model=None):
    common = [
        "--model", model or args.model, "--model_type", "internvl2", "--template", "internvl2",
        "--train_type", "lora", "--lora_rank", "8", "--lora_alpha", "32",
        "--target_modules", "all-linear", "--freeze_vit", "true", "--freeze_aligner", "true",
        "--torch_dtype", "bfloat16", "--attn_impl", args.attention,
        "--dataset", str(train), "--output_dir", str(run), "--add_version", "false",
        "--max_length", str(args.max_length), "--dataset_num_proc", "2", "--dataloader_num_workers", "2",
        "--per_device_train_batch_size", str(args.batch_size),
        "--per_device_eval_batch_size", "2", "--gradient_accumulation_steps", str(args.accumulation),
        "--learning_rate", str(args.learning_rate), "--save_steps", str(args.save_steps),
        "--save_total_limit", "2", "--logging_steps", str(args.logging_steps),
        "--seed", str(args.seed), "--data_seed", str(args.seed), "--report_to", "none",
        "--use_hf", "true",
    ]
    if args.steps:
        common += ["--max_steps", str(args.steps)]
    else:
        common += ["--num_train_epochs", str(args.epochs)]
    if args.stage == "sft":
        common += [
            "--val_dataset", str(val), "--eval_strategy", "steps", "--eval_steps", str(args.save_steps),
            "--load_best_model_at_end", "true", "--metric_for_best_model", "loss",
        ]
        return [sys.executable, "-m", "swift.cli.main", "sft", *common]

    plugin = Path(__file__).with_name("reward_plugin.py").resolve()
    common += [
        "--rlhf_type", "grpo",
        "--external_plugins", str(plugin), "--reward_funcs", "change_prosody",
        "--num_generations", str(args.generations), "--max_completion_length", str(args.completion_tokens),
        "--beta", str(args.beta), "--temperature", str(args.temperature),
        "--eval_strategy", "no", "--use_vllm", str(args.vllm).lower(), "--log_completions", "true",
    ]
    if args.generation_batch_size:
        common += ["--generation_batch_size", str(args.generation_batch_size)]
    if args.vllm:
        common += ["--vllm_mode", "colocate", "--vllm_gpu_memory_utilization", str(args.rollout_memory),
                   "--vllm_max_model_len", str(args.max_length + args.completion_tokens), "--vllm_enforce_eager", "true"]
    return [sys.executable, "-m", "swift.cli.main", "rlhf", *common]


def verify_grpo(run):
    from safetensors import safe_open

    last = next(row["last_model_checkpoint"] for row in reversed(list(read_jsonl(run / "logging.jsonl")))
                if row.get("last_model_checkpoint"))
    with safe_open(Path(last) / "adapter_model.safetensors", framework="pt") as weights:
        updated = sum(bool(weights.get_tensor(name).count_nonzero())
                      for name in weights.keys() if ".lora_B." in name)
    if not updated:
        raise RuntimeError("GRPO did not update its newly initialized LoRA weights")
    print(f"Verified {updated} nonzero GRPO LoRA B tensors in {last}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "grpo"))
    parser.add_argument("--model", help="Base model for SFT or merged SFT model for GRPO")
    parser.add_argument("--dataset", type=Path, default=Path("data/moonseeker-v1"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--completion-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--image-tiles", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1792)
    parser.add_argument("--attention", default="eager")
    parser.add_argument("--vllm", action="store_true")
    parser.add_argument("--generation-batch-size", type=int)
    parser.add_argument("--rollout-memory", type=float, default=0.28)
    args = parser.parse_args()
    args.model = args.model or ("models/base" if args.stage == "sft" else "models/sft-v1")
    if args.stage == "grpo" and not (Path(args.model) / "config.json").is_file():
        parser.error("GRPO needs a merged SFT model. Run python -m change.model --merge-sft CHECKPOINT first.")
    args.learning_rate = args.learning_rate or (1e-4 if args.stage == "sft" else 5e-6)
    dataset, run = args.dataset.resolve(strict=True), args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    local_train, local_val = run / "train.jsonl", run / "val.jsonl"
    group_batch = 1
    if args.stage == "grpo" and not args.steps:
        replicas = int(os.environ.get("NPROC_PER_NODE", "1")) * int(os.environ.get("NNODES", "1"))
        generation_batch = args.generation_batch_size or args.batch_size * args.accumulation * replicas
        if generation_batch % args.generations:
            parser.error("The generation batch size must be divisible by --generations")
        group_batch = generation_batch // args.generations
    original, padded = localize_split(dataset, f"{args.stage}_train.jsonl", local_train, group_batch)
    if args.stage == "sft":
        localize_split(dataset, "sft_val.jsonl", local_val)
    root = str(Path(__file__).resolve().parent.parent)
    env = {**os.environ, "MAX_NUM": str(args.image_tiles), "TOKENIZERS_PARALLELISM": "false"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    write_json(run / "launch.json", {
        "command": command(args, run, local_train, local_val),
        "dataset": str(dataset), "max_image_tiles": args.image_tiles,
        "original_train_rows": original, "padded_train_rows": padded,
    })
    # HF Datasets treats square brackets in dataset paths as glob metacharacters.
    with TemporaryDirectory(prefix="change-swift-") as work:
        alias = Path(work) / "split"
        alias.symlink_to(run, target_is_directory=True)
        model = Path(args.model)
        model_alias = None
        if args.vllm and model.is_dir():
            # vLLM also globs for model weights. Keep its parent path free of square brackets.
            model_alias = Path(work) / model.name
            model_alias.mkdir()
            for source in model.resolve().iterdir():
                target = model_alias / source.name
                if source.name == "config.json":
                    config = json.loads(source.read_text(encoding="utf-8"))
                    config["max_dynamic_patch"] = args.image_tiles
                    write_json(target, config)
                else:
                    target.symlink_to(source, target_is_directory=source.is_dir())
        cli = command(args, run, alias / local_train.name, alias / local_val.name,
                      model=str(model_alias) if model_alias else None)
        subprocess.run(cli, env=env, check=True)
        if model_alias:
            for path in run.glob("checkpoint-*/adapter_config.json"):
                config = json.loads(path.read_text(encoding="utf-8"))
                config["base_model_name_or_path"] = str(model.resolve())
                write_json(path, config)
    if args.stage == "grpo":
        verify_grpo(run)


if __name__ == "__main__":
    main()
