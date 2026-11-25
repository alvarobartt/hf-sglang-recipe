# `hf-sglang-recipe`

`hf-sglang-recipe` is a Hugging Face CLI extension that generates a baseline SGLang serving command for a Hub model or local checkpoint.

- Read context length and check support against SGLang `0.5.23` or `--version`
- Detect custom code, chat parsers and native checkpoint formats
- Estimate memory with [hf-mem](https://github.com/alvarobartt/hf-mem) using `--gpu-memory` and the optional `hf-mem` extra
- Python 3.12+ and `httpx2`

## Installation

```bash
hf extensions install alvarobartt/hf-sglang-recipe
```

## Usage

Run with `uvx`, or use `hf sglang-recipe MODEL` after installing the extension.

```console
$ uvx hf-sglang-recipe google/gemma-4-E2B-it
python -m sglang.launch_server \
  --model-path google/gemma-4-E2B-it \
  --context-length 131072 \
  --revision 4adf15748de9e1a0097b6274cee9c15836c41c37 \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4
```

## Agents

Coding agents can follow the [`hf-sglang-recipe` skill](skills/hf-sglang-recipe/SKILL.md) to generate serving commands.
