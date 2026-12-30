# Hygon numerical replay

These diagnostics are disabled by default. They trade throughput for closer
agreement with a CUDA reference. Both switches are read on each Hygon call.
Unset them to use the standard kernels.

On the reference CUDA device, run `python tools/build_hygon_rsqrt.py`.
It checks all 16,777,216 mantissa/exponent samples and writes
`rsqrt-f32.gz`. Verify the **uncompressed** data before copying the file.

```sh
gzip -dc rsqrt-f32.gz | wc -c
gzip -dc rsqrt-f32.gz | sha256sum
```

The size must be 4,194,304 bytes and the SHA-256 must be
`002e5ef8ce6e36e6beec010a9e941a82c6a8ba997f273b3ab05fbe5d1eb86ba2`.
Other calibrations are rejected. The table is cached per path and device.
Use a new path if replacing a loaded file.

On Hygon, set `FLAGGEMS_HYGON_RSQRT_TABLE` to the absolute gzip file path
for FP32 LayerNorm with FP32 weight and bias and a normalized width from
512 to 4096 divisible by four. Other inputs use the usual implementation.
Set `FLAGGEMS_HYGON_BF16_LINEAR_SM90=1` independently for emulation of
BF16 linear projection accumulation in groups of 16.

Run `pytest tests/test_layer_norm.py tests/test_linear.py -k 'hygon and replay'`
to exercise both modes. With the table path set this uses the calibrated
data. Without it the kernel test uses zero corrections.
