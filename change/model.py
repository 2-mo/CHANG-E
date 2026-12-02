"""Stage the pinned InternVL2-2B snapshot with its Transformers 4.57 compatibility fixes."""

import argparse
import json
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

BASE_ID = "OpenGVLab/InternVL2-2B"
BASE_REVISION = "6865d4c6bfa67375f3ef027965972e8a88298e27"
BASE_SHA256 = "c57c830f03c9141b77b70f84735a0473458a0ebf99250515b0962f20cd9fa3dc"
MODEL_FILES = (
    "config.json", "configuration.json", "configuration_intern_vit.py", "configuration_internlm2.py",
    "configuration_internvl_chat.py", "modeling_intern_vit.py", "modeling_internlm2.py",
    "modeling_internvl_chat.py", "model.safetensors", "conversation.py", "generation_config.json",
    "preprocessor_config.json", "added_tokens.json", "special_tokens_map.json", "tokenizer.model",
    "tokenizer_config.json", "tokenization_internlm2.py", "tokenization_internlm2_fast.py",
)


def replace(path, original, amended):
    source = path.read_text(encoding="utf-8")
    if amended in source:
        return
    if source.count(original) != 1:
        raise ValueError(f"Unexpected model source in {path}. Use snapshot {BASE_REVISION}")
    path.write_text(source.replace(original, amended, 1), encoding="utf-8")


def adapt(snapshot):
    config = snapshot / "configuration_internvl_chat.py"
    replace(config, "    is_composition = True\n", "    is_composition = True\n    has_no_defaults_at_init = True\n")
    replace(config, "        if llm_config is None:\n            llm_config = {}\n",
            "        if llm_config is None:\n            llm_config = {'architectures': ['InternLM2ForCausalLM']}\n")
    decoder = snapshot / "modeling_internlm2.py"
    replace(decoder, "from transformers.activations import ACT2FN\n",
            "from transformers.activations import ACT2FN\nfrom transformers.generation import GenerationMixin\n")
    replace(decoder, "class InternLM2ForCausalLM(InternLM2PreTrainedModel):\n",
            "class InternLM2ForCausalLM(InternLM2PreTrainedModel, GenerationMixin):\n"
            "    @classmethod\n"
            "    def _supports_default_dynamic_cache(cls):\n"
            "        return False\n\n")


def stage_base(output, source):
    output.parent.mkdir(parents=True, exist_ok=True)
    endpoint = f"https://www.modelscope.cn/models/{BASE_ID}/resolve/{BASE_REVISION}"
    with TemporaryDirectory(dir=output.parent, prefix=".model-") as work:
        staging = Path(work) / "model"
        staging.mkdir()
        for name in MODEL_FILES:
            target = staging / name
            if source is not None:
                shutil.copyfile(source / name, target)
            else:
                print(f"Downloading {name}", flush=True)
                with urlopen(f"{endpoint}/{name}", timeout=60) as remote, target.open("wb") as local:
                    shutil.copyfileobj(remote, local, length=1024 * 1024)
        with (staging / "model.safetensors").open("rb") as weights:
            if file_digest(weights, "sha256").hexdigest() != BASE_SHA256:
                raise ValueError("Base checkpoint differs from the pinned InternVL2-2B weights")
        adapt(staging)
        staging.rename(output)


def link_model_for_vllm(model, directory, image_tiles):
    """Give vLLM a glob-safe local path and the same image tile limit as Swift."""
    model = Path(model).resolve(strict=True)
    alias = Path(directory) / "model"
    alias.mkdir()
    for source in model.iterdir():
        target = alias / source.name
        if source.name == "config.json":
            config = json.loads(source.read_text(encoding="utf-8"))
            config["max_dynamic_patch"] = image_tiles
            target.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            target.symlink_to(source, target_is_directory=source.is_dir())
    return alias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local base model directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merge-sft", type=Path, help="Merge the given SFT LoRA for the GRPO reference")
    args = parser.parse_args()
    output = args.output or Path("models/sft-v1" if args.merge_sft else "models/base")
    if output.exists():
        parser.error(f"Choose a new model directory: {output}")
    if args.merge_sft:
        adapter = args.merge_sft.resolve(strict=True)
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        source = (args.source or Path(config["base_model_name_or_path"])).resolve(strict=True)
        project = str(Path(__file__).resolve().parent.parent)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (project, os.getenv("PYTHONPATH"))))}
        subprocess.run([
            sys.executable, "-m", "swift.cli.main", "export", "--model", str(source), "--model_type", "internvl2",
            "--adapters", str(adapter), "--merge_lora", "true",
            "--output_dir", str(output.resolve()), "--torch_dtype", "bfloat16", "--attn_impl", "eager",
            "--use_hf", "true",
        ], env=env, check=True)
    else:
        stage_base(output, args.source)


if __name__ == "__main__":
    main()
