# PR 10678 — comment & check-fail 修复验证记录

- FIX_KIND: comment + check-fail
- PR head: 0b47d35ae51eae896685a56cf43ce49d8ad211a1
- Base:    a61b4c37cad74f3dc2a8bd1f41103e78d64e1b15

## 验证矩阵

| 项 | 命令 | 结果 | 退出码 |
|---|---|---|---|
| collect | pytest tests/test_lift.py --collect-only -q | 966 tests collected | 0 |
| collect | tests/test_greater_equal.py --collect-only -q | 1352 tests collected | 0 |
| 静态门 | pre-commit run --all-files | 全部 Passed | 0 |
| quick-cpu | pytest 7文件 --ref=cpu --quick -q | 5340 passed, 168 skipped | 0 |
| GPU full-1 | pytest 5文件 --ref=cpu -q | 4326 passed, 168 skipped | 0 |
| GPU full-2 | pytest 3文件 --ref=cpu -q | 2627 passed, 56 skipped | 0 |
| GPU full-3 | pytest 2文件 --ref=cpu -q | 1381 passed | 0 |
| GPU full-all | pytest 7文件 --ref=cpu -q | 5678 passed, 168 skipped, 95.33s | 0 |
| 语义探针1 | fp16/bf16 tensor vs int scalar(5 对) | 全 OK | 0 |
| 语义探针2 | int64 >2^24 pair(3 对) | 全 OK | 0 |
| 语义探针3 | lgamma 1e-40(3 dtype) | 全 close=True | 0 |

## bin913 评论逐项落实

| # | 级别 | 问题 | 落实 |
|---|---|---|---|
| 1 | P2 | scalar_utils int 标量未 wrap 到 fp16/bf16 | scalar_utils.py 35-37 行 wrap;+回归 test_greater_equal.py 半精度用例 |
| 2 | P2 | int64 比较修复无判别性 | 4 个测试文件 _make_int_input 加 >2^24 pinned 对 |
| 3 | P2 | lgamma subnormal 修复无判别性 | payload 1e-46→1e-40(test_lgamma_.py) |
| 4 | P3 | lift 网格过重 | (1024,1024)→(257,257),(16,128,64,60)→(16,17,17,33);case 数不变 966 |
| 5 | P3 | helper 复制粘贴 5 文件 | 上移 accuracy_utils.make_float_input/make_int_input,5 文件去重 |
| 6 | P3 | torch.equal vs _assert_bits_equal | 属风格问题,不改动;行为等价 |
| 7 | P3 | uint32/uint64 ≥2^63 乱序 | 单开 issue,本 PR 不动 |

## check fail 根因

python-op CANCELLED: tests/test_lift.py 966 case 超过单 job 时限;unittest-required FAILURE 为聚合失败。
修复后 lift 网格元素量降 92%,预计 job 时长显著下降。
