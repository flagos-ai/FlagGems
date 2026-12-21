import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg


def _rand_input(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        return torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    if dtype in utils.FP8_DTYPES:
        return torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(
            dtype
        )
    return torch.randn(shape, dtype=dtype, device=flag_gems.device)


# Same-numel shape pairs that are NOT broadcast-compatible. These exercise the
# reshape (rather than broadcast) path of resize_as.
if cfg.QUICK_MODE:
    RESIZE_AS_NON_BROADCAST_SHAPES = [
        ((2, 3), (3, 2)),
    ]
else:
    RESIZE_AS_NON_BROADCAST_SHAPES = [
        ((2, 3), (3, 2)),
        ((4, 4), (8, 2)),
        ((2, 6), (3, 4)),
        ((2, 2, 3), (3, 2, 2)),
        ((12,), (3, 4)),
        ((3, 4), (4, 3)),
        ((1024, 1024), (2048, 512)),
    ]


@pytest.mark.resize_as
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES
)
def test_resize_as(shape, dtype):
    # resize_as requires same number of elements
    # Create target shape with same number of elements but different shape
    numel = 1
    for s in shape:
        numel *= s
    # Use various reshapes while keeping same numel
    target_shapes = [
        (numel,),
        (1, numel) if numel > 1 else (1,),
        (numel, 1) if numel > 1 else (1, 1),
    ]
    for target_shape in target_shapes:
        if target_shape == shape:
            continue
        inp = _rand_input(shape, dtype)
        template = _rand_input(target_shape, dtype)

        ref_inp = utils.to_reference(inp)
        ref_template = utils.to_reference(template)

        ref_out = ref_inp.resize_as(ref_template)
        res_out = flag_gems.resize_as(inp, template)

        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as_
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES
)
def test_resize_as_(shape, dtype):
    numel = 1
    for s in shape:
        numel *= s
    target_shapes = [
        (numel,),
        (1, numel) if numel > 1 else (1,),
        (numel, 1) if numel > 1 else (1, 1),
    ]
    for target_shape in target_shapes:
        if target_shape == shape:
            continue
        inp = _rand_input(shape, dtype)
        template = _rand_input(target_shape, dtype)

        ref_inp = utils.to_reference(inp.clone())
        ref_template = utils.to_reference(template)

        ref_inp.resize_as_(ref_template)
        flag_gems.resize_as_(inp, template)

        utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.resize_as
def test_resize_as_mismatched_numel():
    inp = torch.randn(3, 4, device=flag_gems.device)
    template = torch.randn(5, 5, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.resize_as(inp, template)


@pytest.mark.resize_as
@pytest.mark.parametrize("src_shape, tgt_shape", RESIZE_AS_NON_BROADCAST_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_resize_as_non_broadcastable(src_shape, tgt_shape, dtype):
    inp = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    template = torch.randn(tgt_shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as_
@pytest.mark.parametrize("src_shape, tgt_shape", RESIZE_AS_NON_BROADCAST_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_resize_as__non_broadcastable(src_shape, tgt_shape, dtype):
    inp = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    template = torch.randn(tgt_shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.clone())
    ref_template = utils.to_reference(template)

    ref_inp.resize_as_(ref_template)
    flag_gems.resize_as_(inp, template)

    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.resize_as
def test_resize_as_empty():
    # Exercises the early-return branch for empty tensors (numel == 0).
    inp = torch.randn(0, 3, dtype=torch.float32, device=flag_gems.device)
    template = torch.randn(3, 0, dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_resize_as_non_contiguous(dtype):
    # Exercises reshape's copy path on a non-contiguous source (transpose).
    inp = torch.randn(
        4, 3, dtype=dtype, device=flag_gems.device
    ).T  # (3, 4) non-contiguous
    template = torch.randn(2, 6, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    utils.gems_assert_equal(res_out, ref_out)
    assert not inp.is_contiguous(), "input must remain non-contiguous"


@pytest.mark.resize_as
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_resize_as_non_contiguous_template(dtype):
    # Exercises the output allocation path when the template is non-contiguous:
    # the result must follow the template's shape (not its strides).
    inp = torch.randn(2, 6, dtype=dtype, device=flag_gems.device)
    template = torch.randn(
        3, 4, dtype=dtype, device=flag_gems.device
    ).T  # (4, 3) non-contiguous

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    utils.gems_assert_equal(res_out, ref_out)
    assert not template.is_contiguous(), "template must remain non-contiguous"


# ---------------------------------------------------------------------------
# Spec-grid expansion. resize_as keeps numel and reshapes, so each source
# shape derives same-numel target shapes; the spec's value ranges do not
# apply (no arithmetic), but the full dtype window and 0-5 dim shape parity
# do. Model-like shapes complement the existing SPECIAL_SHAPES coverage.
# ---------------------------------------------------------------------------

RESIZE_AS_SPEC_SRC_SHAPES = [
    (1,),  # single element
    (2048,),  # model hidden
    (16, 4096),  # transformer activation
    (7, 512),  # small batch x hidden
    (32, 15, 64),  # 3-dim activation
    (2, 3, 4, 5),  # small 4-dim, all dims distinct
    (1, 1),  # degenerate dims of size 1
]

RESIZE_AS_SPEC_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
]

# _rand_input cannot draw randn for int dtypes on the device; route those
# through the int32 randint path instead.
RESIZE_AS_SPEC_RAND_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
]


def _spec_rand_input(shape, dtype):
    if dtype in RESIZE_AS_SPEC_RAND_DTYPES:
        return _rand_input(shape, dtype)
    return torch.randint(-100, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )


def _spec_targets(shape):
    numel = 1
    for s in shape:
        numel *= s
    return [
        (numel,),
        (1, numel) if numel > 1 else (1,),
        (numel, 1) if numel > 1 else (1, 1),
    ]


@pytest.mark.resize_as
@pytest.mark.parametrize("dtype", RESIZE_AS_SPEC_DTYPES)
@pytest.mark.parametrize("shape", RESIZE_AS_SPEC_SRC_SHAPES)
def test_resize_as_spec_shapes(shape, dtype):
    for target_shape in _spec_targets(shape):
        if target_shape == shape:
            continue
        inp = _spec_rand_input(shape, dtype)
        template = _spec_rand_input(target_shape, dtype)

        ref_inp = utils.to_reference(inp)
        ref_template = utils.to_reference(template)

        ref_out = ref_inp.resize_as(ref_template)
        res_out = flag_gems.resize_as(inp, template)

        assert res_out.shape == ref_out.shape
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as_
@pytest.mark.parametrize("dtype", RESIZE_AS_SPEC_DTYPES)
@pytest.mark.parametrize("shape", RESIZE_AS_SPEC_SRC_SHAPES)
def test_resize_as__spec_shapes(shape, dtype):
    for target_shape in _spec_targets(shape):
        if target_shape == shape:
            continue
        inp = _spec_rand_input(shape, dtype)
        template = _spec_rand_input(target_shape, dtype)

        ref_inp = utils.to_reference(inp.clone())
        ref_template = utils.to_reference(template)

        ref_inp.resize_as_(ref_template)
        flag_gems.resize_as_(inp, template)

        utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.resize_as
@pytest.mark.parametrize("src_shape, tgt_shape", RESIZE_AS_NON_BROADCAST_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int32, torch.int64])
def test_resize_as_non_broadcast_spec_dtype(src_shape, tgt_shape, dtype):
    inp = torch.randint(-100, 100, src_shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    template = torch.randint(-100, 100, tgt_shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as
@pytest.mark.parametrize(
    "src_shape, tgt_shape",
    [
        ((3, 4), (5, 5)),
        ((12,), (13,)),
        ((), (2,)),
        ((1,), (2,)),
        ((2, 2), (5,)),
    ],
)
def test_resize_as_error_numel_spec(src_shape, tgt_shape):
    # numel mismatches must raise exactly like the ATen contract, including
    # the 0-dim corner. Empty-vs-empty pairs are NOT mismatches (both numel
    # 0) — test_resize_as_empty_spec_dtype covers them as valid resizes.
    inp = torch.randn(src_shape, device=flag_gems.device)
    template = torch.randn(tgt_shape, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.resize_as(inp, template)


@pytest.mark.resize_as
@pytest.mark.parametrize(
    "src_shape, tgt_shape",
    [((0, 3), (1, 0)), ((2, 2), (4,)), ((), (1,))],
)
def test_resize_as_valid_numel_spec(src_shape, tgt_shape):
    # Same-numel pairs that look like mismatches but are valid resizes: both
    # empty shapes, flat-to-2d, 0-dim to single element. The reverse (1,) ->
    # () works through flag_gems but trips a PyTorch autograd view bug on the
    # CPU reference (view() rejects an empty size tuple), so it stays out.
    inp = torch.randn(src_shape, device=flag_gems.device)
    template = torch.randn(tgt_shape, device=flag_gems.device)

    res_out = flag_gems.resize_as(inp, template)

    assert res_out.shape == torch.Size(tgt_shape)


@pytest.mark.resize_as
@pytest.mark.parametrize("dtype", RESIZE_AS_SPEC_DTYPES)
def test_resize_as_empty_spec_dtype(dtype):
    # The early-return branch for empty tensors, swept across dtypes.
    inp = _spec_rand_input((0, 3), dtype)
    template = _spec_rand_input((3, 0), dtype)

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.bfloat16])
def test_resize_as_non_contiguous_spec_dtype(dtype):
    # The transpose source path, extended past the float dtypes.
    inp = (
        torch.randint(0, 100, (4, 3), dtype=torch.int32, device="cpu")
        .to(dtype=dtype, device=flag_gems.device)
        .T
    )
    template = _spec_rand_input((2, 6), dtype)

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    utils.gems_assert_equal(res_out, ref_out)
    assert not inp.is_contiguous(), "input must remain non-contiguous"


@pytest.mark.resize_as
@pytest.mark.parametrize("dtype", RESIZE_AS_SPEC_DTYPES)
@pytest.mark.parametrize(
    "src_shape, tgt_shape",
    [
        ((1024, 1024), (2048, 512)),
        ((20, 320, 15), (96, 1000)),
        ((16, 128, 64, 60), (8, 16, 64, 96, 10)),
    ],
)
def test_resize_as_spec_model_shapes(src_shape, tgt_shape, dtype):
    # Large model-like same-numel reshape pairs across the full dtype window.
    inp = _spec_rand_input(src_shape, dtype)
    template = _spec_rand_input(tgt_shape, dtype)

    ref_inp = utils.to_reference(inp)
    ref_template = utils.to_reference(template)

    ref_out = ref_inp.resize_as(ref_template)
    res_out = flag_gems.resize_as(inp, template)

    assert res_out.shape == tgt_shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as_
@pytest.mark.parametrize("dtype", RESIZE_AS_SPEC_DTYPES)
@pytest.mark.parametrize(
    "src_shape, tgt_shape",
    [
        ((1024, 1024), (2048, 512)),
        ((20, 320, 15), (96, 1000)),
        ((16, 128, 64, 60), (8, 16, 64, 96, 10)),
    ],
)
def test_resize_as__spec_model_shapes(src_shape, tgt_shape, dtype):
    inp = _spec_rand_input(src_shape, dtype)
    template = _spec_rand_input(tgt_shape, dtype)

    ref_inp = utils.to_reference(inp.clone())
    ref_template = utils.to_reference(template)

    ref_inp.resize_as_(ref_template)
    flag_gems.resize_as_(inp, template)

    assert inp.shape == tgt_shape
    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.resize_as
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", RESIZE_AS_SPEC_SRC_SHAPES)
def test_resize_as_spec_fp8(shape, dtype):
    for target_shape in _spec_targets(shape):
        if target_shape == shape:
            continue
        inp = _spec_rand_input(shape, dtype)
        template = _spec_rand_input(target_shape, dtype)

        ref_inp = utils.to_reference(inp)
        ref_template = utils.to_reference(template)

        ref_out = ref_inp.resize_as(ref_template)
        res_out = flag_gems.resize_as(inp, template)

        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.resize_as_
@pytest.mark.parametrize(
    "src_shape, tgt_shape",
    [((0, 3), (1, 0)), ((2, 2), (4,)), ((12,), (3, 4)), ((3, 4), (2, 6))],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int8])
def test_resize_as__valid_numel_spec(src_shape, tgt_shape, dtype):
    # In-place variant of the same-numel odd pairs, on float and byte inputs.
    inp = _spec_rand_input(src_shape, dtype)
    template = _spec_rand_input(tgt_shape, dtype)

    ref_inp = utils.to_reference(inp.clone())
    ref_template = utils.to_reference(template)

    ref_inp.resize_as_(ref_template)
    flag_gems.resize_as_(inp, template)

    assert inp.shape == torch.Size(tgt_shape)
    utils.gems_assert_equal(inp, ref_inp)
