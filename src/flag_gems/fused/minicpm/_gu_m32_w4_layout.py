"""Warp ownership and register layout helpers for M32 W4 gate/up projection on BI-V150."""


def output_coordinate(warp, lane, accumulator):
    gu, rem = divmod(accumulator, 16)
    nf, rem = divmod(rem, 8)
    mt, r = divmod(rem, 4)
    return (
        (warp // 4) * 32 + mt * 16 + lane // 16 + 4 * r,
        gu * 128 + (warp % 4) * 32 + nf * 16 + lane % 16,
    )


def a_lds_offset(warp, lane, step, mt, word):
    """Byte address relative to the current natural-A SME stage."""
    kw = 2 * step + word
    return (warp // 4) * 2048 + mt * 1024 + ((4 * lane + kw * 64) & 255) + kw * 256


def b_lds_offset(warp, lane, step, gu, nf):
    """Byte address of four packed nibbles, relative to current B stage."""
    return (warp % 4) * 1024 + gu * 4096 + nf * 512 + step * 256 + 4 * lane


def core_assembly():
    e = []
    emit = e.append
    # v0..31 accumulators; v32..39 two K32 A sets; v40..47 packed B;
    # v48/49 decoded B; v50 lane-byte; v51 address; v52 B base. All fixed registers
    # are declared by the consumer, including scalar temporaries.
    for i, reg in enumerate((16, 17, 20, 21, 36, 37, 38, 39, 40)):
        emit(f"ml_mov_v2s_b32 s{reg}, ${112 + i}, 0x0")
    emit("ml_mov_b32 v50, $121")
    emit("sl_mov_b32 s18, 0x40000000")
    emit("sl_mov_b32 s19, s37")
    emit("sl_mov_b32 s22, 0x40000000")
    emit("sl_mov_b32 s23, 0x40")
    for reg in range(32):
        emit(f"ml_mov_b32 v{reg}, 0x0")
    emit("sl_mov_b32 s2, 0x0")

    def copy(stage, label):
        # Four M16 natural-A tiles are transported once per CTA.
        emit("sl_cmp_lt_i32 wcr, s38, 0x4")
        emit(f"sl_cbr_wcrz .Le253_skipA_{label}")
        emit("sl_shl_b32 s4, s38, 0xa")
        emit(f"sl_add_i32 s33, s39, {stage}")
        emit("sl_add_i32 s33, s33, s4")
        emit("sl_mov_b32 s32, 0x0")
        emit("sl_sme_load_16x1b64_rowxfb8 s[16:19], s[32:33], 0x0, 0x0, 0x0, 0x1")
        emit(f".Le253_skipA_{label}:")
        # Eight packed 1024B B units remain compressed through LDS.
        emit("sl_shl_b32 s4, s38, 0xa")
        emit(f"sl_shl_b32 s5, {stage}, 0x1")
        emit("sl_add_i32 s31, s40, s5")
        emit("sl_add_i32 s31, s31, s4")
        emit("sl_mov_b32 s30, 0x0")
        emit("sl_sme_load_16x1b64_rowxfb8 s[20:23], s[30:31], 0x0, 0x0, 0x0, 0x1")
        emit("sl_add_i64 s[16:17], s[16:17], 0x40")
        emit("sl_add_i64 s[20:21], s[20:21], 0x2000")

    copy("s2", "first")
    emit(".Le253_k64:")
    emit("sl_wait g2scnt(0)")
    emit("sl_barrier")
    emit("sl_xor_b32 s3, s2, 0x1000")
    emit("sl_cmp_gt_i32 wcr, s36, 0x1")
    emit("sl_cbr_wcrz .Le253_no_next")
    copy("s3", "next")
    emit(".Le253_no_next:")
    emit("sl_srl_b32 s6, s38, 0x2")
    emit("sl_shl_b32 s6, s6, 0xb")
    emit("sl_add_i32 s6, s6, s39")
    emit("sl_add_i32 s6, s6, s2")
    emit("sl_add_i32 s8, s6, 0x400")
    emit("sl_and_b32 s7, s38, 0x3")
    emit("sl_shl_b32 s7, s7, 0xa")
    emit("sl_shl_b32 s5, s2, 0x1")
    emit("sl_add_i32 s7, s7, s40")
    emit("sl_add_i32 s7, s7, s5")
    emit("ml_add_i32 v52, s7, v50")
    # Sixteen loads are issued before consumption: eight per K32. The
    # pending-count waits preserve the proven E245 producer-consumer order.
    for step in range(2):
        for mt in range(2):
            for w in range(2):
                kw = 2 * step + w
                emit(f"ml_add_i32 v51, v50, 0x{kw * 64:x}")
                emit("ml_and_b32 v51, v51, 0xff")
                emit(f"ml_add_i32 v51, s{6 if mt == 0 else 8}, v51")
                emit(
                    f"ml_slb_load_b32x1 v{32 + step * 4 + mt * 2 + w}, v51, noreg, #{kw * 256}, null"
                )
        for gu in range(2):
            for nf in range(2):
                off = gu * 4096 + nf * 512 + step * 256
                emit(f"ml_add_i32 v51, v52, 0x{off:x}")
                emit(
                    f"ml_slb_load_b32x1 v{40 + step * 4 + gu * 2 + nf}, v51, noreg, #0, null"
                )
    for step in range(2):
        emit(f"sl_wait lmcnt({8 if step == 0 else 0})")
        for gu in range(2):
            for nf in range(2):
                packed = 40 + step * 4 + gu * 2 + nf
                emit(f"ml_shl_b32 v48, v{packed}, 0x4")
                emit("ml_and_b32 v48, v48, 0xf0f0f0f0")
                emit(f"ml_and_b32 v49, v{packed}, 0xf0f0f0f0")
                for mt in range(2):
                    acc = gu * 16 + nf * 8 + mt * 4
                    a = 32 + step * 4 + mt * 2
                    emit(
                        f"ml_matrix_mad_i32_i8_m16n16k32 v[{acc}:{acc+3}], v[{a}:{a+1}], v[48:49], v[{acc}:{acc+3}]"
                    )
    emit("sl_add_i32 s36, s36, 0xffffffff")
    emit("sl_mov_b32 s2, s3")
    emit("sl_cmp_gt_i32 wcr, s36, 0x0")
    emit("sl_cbr_wcrnz .Le253_k64")
    return ";\n".join(e) + ";\n"


def h32_assembly():
    e = []
    for bit in range(4):
        e.append(f"ml_xor_b32 $32, $49, 0x{1 << bit:x}")
        for reg in range(16):
            e.append(f"ml_slb_shuffle_rtn_b32 ${16+reg}, ${reg}, $32")
        e.append("sl_wait lmcnt(0)")
        e.append(f"ml_shl_b32 $32, $49, 0x{31-bit:x}")
        e.append("ml_and_b32 $32, $32, 0x80000000")
        for reg in range(16):
            e.append(f"ml_xor_b32 ${reg}, ${reg}, $32")
            e.append(f"ml_add_f32 ${reg}, ${reg}, ${16+reg}")
    # Register bit 3 is logical column bit4. Bits5/6 are the two
    # cross-warp dimensions, and must be evaluated in this order later.
    for reg in range(8):
        e.append(f"ml_add_f32 $32, ${reg}, ${reg+8}")
        e.append(f"ml_sub_f32 ${reg+8}, ${reg}, ${reg+8}")
        e.append(f"ml_mov_b32 ${reg}, $32")
    return ";\n".join(e) + ";\n"


def max8_assembly():
    e = []
    for bit in range(4):
        e.append(f"ml_xor_b32 $16, $25, 0x{1 << bit:x}")
        for reg in range(8):
            e.append(f"ml_slb_shuffle_rtn_b32 ${8+reg}, ${reg}, $16")
        e.append("sl_wait lmcnt(0)")
        for reg in range(8):
            e.append(f"ml_max_f32 ${reg}, ${reg}, ${8+reg}")
    return ";\n".join(e) + ";\n"
