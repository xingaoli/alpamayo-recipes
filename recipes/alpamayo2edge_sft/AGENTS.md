# AGENTS.md

Scope: this directory. A nested `AGENTS.md` takes precedence for its subtree.

## Environment

- Use the in-repo `.venv` beside this file: `source .venv/bin/activate`, or call
  `.venv/bin/python` directly. It runs CPython 3.12.4 with torch 2.8.0+cu128.
- Never create an environment outside the checkout, and never write to
  `~/envs`. README install blocks that put the environment under
  `"$YOUR_HOME/envs/..."` are stale for this checkout; ignore them and use
  `.venv`.

## Do not run `uv sync`

- Do not run `uv sync`. It reconciles the environment with `uv.lock` and
  removes every package that is not in the lock, including `flash-attn` and
  packages installed by hand.
- `uv run` syncs the environment by default too. Use `uv run --no-sync ...` or
  invoke `.venv/bin/python` directly.
- Add or change packages with `uv pip install --python .venv/bin/python <spec>`.
  Unlike `uv sync`, it does not remove existing packages.
- Do not use `uv sync --extra flash` as an alternative: the lock pins only the
  flash-attn sdist, and this host has `nvcc` 12.1; flash-attn 2.8.3 needs CUDA
  >= 12.3 to build.
- If a sync is unavoidable, run `uv sync --locked --inexact` (keeps extraneous
  packages) and reinstall flash-attn from its wheel afterwards.

## flash-attn

- Installed: 2.8.3, prebuilt wheel for `cp312`, `torch2.8`, `cu12`,
  `cxx11abiTRUE`.
- Cached wheel (may disappear on reboot):
  `/tmp/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
- If it is missing, download it from the Hugging Face mirror:

  ```bash
  curl -L -o /tmp/flash_attn.whl \
    "https://hf-mirror.com/strangertoolshf/flash_attention_2_wheelhouse/resolve/main/wheelhouse-flash_attn-2.8.3/linux_x86_64/torch2.8/cu12/abiTRUE/cp312/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
  ```

- Install it without dependency resolution:

  ```bash
  uv pip install --no-deps --python .venv/bin/python /tmp/flash_attn.whl
  ```

## Checks

```bash
.venv/bin/python -c "import torch, flash_attn; print(torch.__version__, flash_attn.__version__)"
uv pip check --python .venv/bin/python
```
