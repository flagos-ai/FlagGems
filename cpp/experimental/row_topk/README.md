# Optional row TopK for SM90 and MP31

Build from an editable FlagGems checkout in the PyTorch environment that will load the extension. Select the compiler for the target GPU.

```bash
python cpp/experimental/row_topk/build.py cuda   # SM90
python cpp/experimental/row_topk/build.py musa   # MP31
```

Set `FLAG_GEMS_ENABLE_PLATFORM_TOPK=1` before importing FlagGems. The extension participates in normal scoped dispatch.

```python
import torch
import flag_gems

with flag_gems.use_gems(include=["topk"]):
    values, indices = torch.topk(scores, 2048, dim=-1)
```

FP32 and BF16 inputs up to one million elements along the reduction dimension and K up to 4096 are eligible. The backend moves a non-last reduction axis to the end and restores the output layout. The regular FlagGems implementation handles other shapes and dtypes. Allocate inputs and warm the selected operator/device before capturing a graph.

Small K uses per-warp register selection and a merge of partial results. Short rows with larger K use a block radix sort. Long rows use radix selection and sort the compacted winners. BF16 uses the original 16-bit representation, including a two-digit radix and a block-local histogram for batched short or medium rows. For MP31 BF16 with moderate K and long rows, tile-local radix selection keeps the scores in registers until compaction. A final block orders the compacted winners. The public operator returns source value bits and int64 indices. At a tied boundary any legal set is allowed by the PyTorch TopK contract.

Run the targeted tests with the extension enabled.

```bash
FLAG_GEMS_ENABLE_PLATFORM_TOPK=1 python -m pytest -q tests/test_platform_topk.py
```
