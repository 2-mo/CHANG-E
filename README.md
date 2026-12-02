# CHANG-E · 月球赋诗大模型

CHANG-E 从探月图片和已有候选诗稿构建数据，在 InternVL2-2B 上做 LoRA SFT，再用格律奖励做多模态 GRPO。训练权重可通过命令行生成五言诗，也可接入本地 Flask 页面。

## 环境

在仓库根目录运行命令。使用 Python 3.11 和支持 BF16 的 CUDA GPU。训练和推理使用 `requirements.txt` 中锁定的直接依赖。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## 数据与模型

复现训练时，从 [数据 Release](https://github.com/2-mo/CHANG-E/releases/tag/data-v1) 下载 `chang-e-data-v1.tar.gz`，在仓库根目录解压。数据包包含图片、数据清单和已经划分的 SFT、GRPO 数据，可直接使用下文的训练命令。

```bash
tar -xzf chang-e-data-v1.tar.gz
python -m change.model
```

从 MoonSeeker 原始数据重新构建时，使用以下命令。

```bash
python -m change.data \
  --images ../MoonSeeker/images \
  --archive ../MoonSeeker/jsons/new_result.json
python -m change.model
```

`change.data` 接收 MoonSeeker 的候选诗 JSONL 和图片目录。它去掉思考文本与注释，按精确摘要和图像差值哈希分组，以固定种子划分 80/10/10，训练集每幅图默认留两首。`data/moonseeker-v1/` 内有图片副本、SFT 与 GRPO 分片、来源清单和数据校验值。每次重建使用新输出目录，便于追踪数据版本。

`change.model` 从 ModelScope 下载固定版本的 InternVL2-2B，校验权重并将 Transformers 接口兼容修正应用到工作副本。已有该版本的本地权重时可传 `--source`。导入后的训练和推理使用仓库内的 `data/` 和 `models/`。

## 训练、推理与评测

```bash
CUDA_VISIBLE_DEVICES=0 python -m change.train sft \
  --run runs/sft-v1 --epochs 2 --accumulation 4 --save-steps 110

CUDA_VISIBLE_DEVICES=0 python -m change.model \
  --merge-sft runs/sft-v1/checkpoint-436

CUDA_VISIBLE_DEVICES=0 python -m change.train grpo \
  --run runs/grpo-v1 --model models/sft-v1 \
  --steps 80 --batch-size 1 --accumulation 4 --save-steps 40

CUDA_VISIBLE_DEVICES=0 python -m change.inference image.jpg \
  --model models/sft-v1 --adapter runs/grpo-v1/checkpoint-80 --json

CUDA_VISIBLE_DEVICES=0 python -m change.evaluate \
  --sft-model models/sft-v1 --grpo runs/grpo-v1/checkpoint-80 \
  --base-baseline --output runs/test-v1
```

以 SFT 日志的 `best_model_checkpoint` 为准替换示例路径。两阶段冻结视觉塔及连接层。GRPO 在合并后的 SFT 模型上训练新 LoRA，每张图生成四份候选，KL 以停用新 LoRA 的 SFT 模型作参考。训练结束自动检查新 LoRA 的权重更新。采样和训练通过 ms-swift，默认使用 PyTorch 推理后端。

格律奖励包含八句五字、平水韵、正格平仄关键字位和重复句。韵脚按第 2、4、6、8 句计分，重用韵脚扣分。平仄在四个五律正格中选整首匹配度最高的模板。读音有歧义时给部分匹配分，字表外字不计匹配。拗救、对仗、贴图程度和诗意适合结合人工评审。韵表来源见 [数据说明](change/assets/README.md)。

`change.evaluate` 在同一批留出图片上比较底座、SFT 单次、SFT 四选一和 GRPO 单次，输出逐图结果、指标、乱序盲评材料及对应答案键。用 `--split val` 选择候选设置，再用默认的测试集做最终评测。

## 本地 Demo

页面使用一个写诗模型在同一次回答中依次生成构思、标题、正文和备注。先从同一份已分组的数据导出 QwQ 的原始构思和备注，再用合并后的 SFT 模型补训一个 LoRA。

```bash
python -m change.structured --archive ../MoonSeeker/jsons/new_result.json

CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 python -m change.train sft \
  --model models/sft-v1 --dataset data/moonseeker-structured-v2 \
  --run runs/sft-reasoning-full --epochs 2 --batch-size 1 --accumulation 4 --save-steps 218 \
  --image-tiles 2 --max-length 3072
```

```bash
CUDA_VISIBLE_DEVICES=0 python -m change.demo \
  --model models/sft-v1 --adapter runs/sft-reasoning-full/checkpoint-436 \
  --image-tiles 2 --port 7860
```

打开 `http://127.0.0.1:7860`，上传图片并点击「赋诗」。通过 `--example` 可加入本地示例图。页面打开时会为第一张示例图赋诗。`POST /api/poem/stream` 用 NDJSON 传输同一次生成。思维链在限高区域内随输出滚动，出诗后折叠为一行预览。诗题和正文中的生僻字在生成结束后加注现代普通话拼音。诗下方显示备注、格律分、平仄匹配和本次生成用时。`POST /api/poem` 可通过 `--candidates 4` 配置批量择优。

流式演示在正文收齐后检查八句五字和诗题，再按四联展示。结构不完整时用同一模型重新生成整篇，最多尝试三次。客户端收到 `retry` 时清空该次构思、诗文和备注，再展示下一次生成。

安装 `vllm==0.11.0` 并合并完整构思 SFT 权重后，可在同一 Flask 页面使用 vLLM 流式推理。

```bash
CUDA_VISIBLE_DEVICES=0 python -m change.demo \
  --backend vllm --model models/sft-reasoning-full --image-tiles 2 --port 7860
```

`--gpu-memory-utilization` 默认使用单张 GPU 显存的 35%。

### 完整 GRPO 与单次出诗对照

从完整构思 SFT 的合并权重开始，以直接出诗提示做一整轮 GRPO。两张 GPU 使用环境中的 vLLM 0.11.0 采样，每张训练图生成四首。训练约束奖励只评估诗的格式、韵、平仄和重复。

```bash
CUDA_VISIBLE_DEVICES=0 python -m change.model \
  --merge-sft runs/sft-reasoning-full/checkpoint-436 --output models/sft-reasoning-full

CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 python -m change.train grpo \
  --model models/sft-reasoning-full --run runs/grpo-direct-full --epochs 1 \
  --batch-size 2 --accumulation 8 --generation-batch-size 64 --save-steps 52 \
  --image-tiles 2 --max-length 1152 --completion-tokens 96 --vllm

CUDA_VISIBLE_DEVICES=0 python -m change.evaluate \
  --sft-model models/sft-reasoning-full --grpo runs/grpo-direct-full/checkpoint-104 \
  --base-baseline --single-only --image-tiles 2 --output runs/test-full-direct
```

直接出诗使用同样的提示和解码设置，在同一批留出图上各生成一次。指标和样例见 [评测报告](EXPERIMENT.md)。

演示使用 GRPO 时，先合并 `runs/grpo-direct-full/checkpoint-104`，再将合并目录传给 `change.demo --backend vllm --model`。Flask 仍使用同一个结构化流式接口。

Git 跟踪代码、版本化韵表与说明。复现数据通过 GitHub Release 分发。原始诗稿、模型权重和运行结果保存在本地。
