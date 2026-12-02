"""Exact v14 payload lookahead in native-window register holes.

Two compute copies alternate K/V/meta banks. The source loop is transformed
structurally; current arithmetic and page order are unchanged. No payload MOV
swaps, additional VGPRs, shared memory, or unconditional out-of-range loads.
"""

import re

CURRENT = set(range(56, 60)) | set(range(64, 72)) | set(range(80, 88))
LOOKAHEAD = set(range(60, 64)) | set(range(72, 80)) | set(range(88, 96))


def _registers(text):
    result = set()
    for m in re.finditer(r"v\[(\d+):(\d+)\]|\bv(\d+)\b", text):
        if m.group(3) is not None:
            result.add(int(m.group(3)))
        else:
            result.update(range(int(m.group(1)), int(m.group(2)) + 1))
    return result


def _rename(text, bank):
    def reg(n):
        if not bank:
            return n
        if 56 <= n <= 59:
            return n + 4
        if 64 <= n <= 71 or 80 <= n <= 87:
            return n + 8
        return n

    def replace(m):
        if m.group(3) is not None:
            return "v" + str(reg(int(m.group(3))))
        a, b = int(m.group(1)), int(m.group(2))
        ra, rb = reg(a), reg(b)
        assert rb - ra == b - a, ("noncontiguous native operand", m.group(0))
        return f"v[{ra}:{rb}]"

    return re.sub(r"v\[(\d+):(\d+)\]|\bv(\d+)\b", replace, text)


def pipeline(code):
    prefix, loop = code.split(".Lk14_loop:;\n", 1)
    initial, rest = loop.split("sl_wait vmcnt(0);\n", 1)
    compute, tail = rest.split("sl_add_i32 s20, s20, 0x1;", 1)
    _, slow_final = tail.split(".Lk14_slow:;\n", 1)
    slow, final = slow_final.split(".Lk14_done:;\n", 1)
    slow = ".Lk14_slow:;\n" + slow
    # Prefetch destinations must be dead for the *whole* current compute,
    # including lazy-max rescaling paths. Preserve current source descriptors.
    assert not (_registers(compute + slow) & LOOKAHEAD), (
        "VGPR interference",
        _registers(compute + slow) & LOOKAHEAD,
    )
    assert not re.search(
        r"\bs(?:[4-7]|14|15)\b|s\[(?:4|5|6|7|14|15):", compute + slow
    ), "SGPR interference"
    _, payload = initial.split("sl_wait smcnt(0);\n", 1)
    assert "sl_mul_i64_i32 s[10:11], s8," in payload
    assert payload.count("sl_add_i64 s[40:41], s[16:17], s[10:11]") == 1
    assert "sl_wait" not in payload

    # Global descriptor s4:7 and page-id s14 are unused by current arithmetic.
    def future_id(delta, label):
        return (
            "sl_add_i32 s15, s20, 0x%x;\nsl_cmp_lt_i32 wcr, s15, s21;\n"
            "sl_cbr_wcrz %s;\nsl_shl_b32 s9, s15, 0x2;\n"
            "sl_lsa_load_b32x1 s14, s[36:37], s9, #0, ca;\n%s:;\n"
        ) % (delta, label, label)

    def prefetch(bank, label):
        packet = (
            _rename(payload, bank)
            .replace("s[40:41]", "s[4:5]")
            .replace("s[40:43]", "s[4:7]")
        )
        packet = packet.replace("s[10:11], s8,", "s[10:11], s14,")
        return (
            "sl_add_i32 s15, s20, 0x1;\nsl_cmp_lt_i32 wcr, s15, s21;\n"
            f"sl_cbr_wcrz .Lpipe_no_next_{label};\nsl_wait smcnt(0);\n"
            + packet
            + future_id(2, f".Lpipe_no_future_{label}")
            + f".Lpipe_no_next_{label}:;\n"
        )

    def body(bank, label, other):
        main = _rename(compute, bank).replace(".Lk14_", f".Lpipe{label}_")
        return (
            f".Lpipe{label}_head:;\n"
            + prefetch(1 - bank, label)
            + main
            + "sl_add_i32 s20, s20, 0x1;\nsl_cmp_lt_i32 wcr, s20, s21;\n"
            "sl_cbr_wcrz .Lk14_done;\nsl_wait vmcnt(0);\n"
            + f"sl_jump .Lpipe{other}_head;\n"
        )

    result = (
        prefix + "sl_mov_b32 s6, 0x40000000;\nsl_mov_b32 s7, 0xffffffff;\n" + initial
    )
    result += future_id(1, ".Lpipe_initial_no_next") + "sl_wait vmcnt(0);\n"
    result += body(0, "A", "B") + body(1, "B", "A")
    result += _rename(slow, 0).replace(".Lk14_", ".LpipeA_") + _rename(slow, 1).replace(
        ".Lk14_", ".LpipeB_"
    )
    result += ".Lk14_done:;\n" + final
    assert max(_registers(result)) == max(_registers(code))
    return result


def normalize_v2(code):
    """Lift existing K-only pipeline into the exact single-packet source form.

    Arithmetic is byte-for-byte retained; only original asynchronous loads,
    descriptors and associated waits are replaced before applying pipeline().
    """
    prefix, rest = code.split(".Lk14_loop:;\n", 1)
    start = prefix.rindex("sl_mull_u32 s9, s20, 0x4;\n")
    prefix = prefix[:start]
    loads, compute = rest.split(".Lk15_nx:;\n", 1)
    compute = (
        compute.replace("sl_wait vmcnt(12);\n", "")
        .replace("sl_wait vmcnt(8);\n", "")
        .replace("sl_wait vmcnt(10);\n", "")
    )
    begin = compute.index("sl_wait smcnt(0);\n")
    end = compute.index("sl_mov_b64 tcr, s[44:45];\n", begin)
    old = compute[begin:end]
    assert old.count("ml_lsa_load_dword") == 8
    compute = compute[:begin] + compute[end:]
    assert "sl_wait vmcnt" not in compute.split("sl_add_i32 s20, s20, 0x1;", 1)[0]
    # The remaining vmcnt(0) is finalization, after .Lk14_done only.
    initial = (
        "sl_mull_u32 s9, s20, 0x4;\nsl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca;\n"
        "sl_wait smcnt(0);\nsl_mul_i64_i32 s[10:11], s8, 0x1080;\n"
        "sl_add_i64 s[40:41], s[16:17], s[10:11];\n"
    )
    so = ("noreg", "s47", "s13", "s12")
    for i in range(8):
        initial += f"ml_lsa_load_dword v{64+i}, s[40:43], unsigned v115, {so[i//4]}, #{256*(i%4)}, ca;\n"
    for i in range(4):
        initial += f"ml_lsa_load_dword v{80+i}, s[40:43], unsigned v115, s13, #{512*(i//2)+256*(i%2)}, ca;\n"
    for i in range(4):
        initial += (
            f"ml_lsa_load_dword v{56+i}, s[40:43], unsigned v116, s46, #{16*i}, ca;\n"
        )
    return prefix + ".Lk14_loop:;\n" + initial + "sl_wait vmcnt(0);\n" + compute
