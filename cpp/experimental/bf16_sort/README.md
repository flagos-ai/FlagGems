# Stable BF16 row sorting on SM90 and MP31

Build the optional module in the PyTorch environment that loads FlagGems.

```bash
python cpp/experimental/bf16_sort/build.py cuda
python cpp/experimental/bf16_sort/build.py musa
```

Choose the matching build command and set `FLAG_GEMS_BF16_STABLE_SORT=1` before importing FlagGems. The module is called through `torch.sort(..., stable=True)` within the normal FlagGems registration scope and through `flag_gems.sort_stable`.

Short rows use a block sort. The long-row implementation sorts two radix digits and uses a warp scan across tiles for stable offsets. The intermediate carries the high digit and original index in 32 bits. Values are loaded from the original input after sorting, preserving signed zeros and NaN payloads. Each backend selects its measured width and row-count ranges.

```bash
FLAG_GEMS_BF16_STABLE_SORT=1 python -m pytest -q tests/test_bf16_stable_rows.py
```
