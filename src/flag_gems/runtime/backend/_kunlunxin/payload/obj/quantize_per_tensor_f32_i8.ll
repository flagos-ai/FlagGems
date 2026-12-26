; ModuleID = '-'
source_filename = "-"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

; Function Attrs: mustprogress nounwind
define noundef i32 @gems_quantize_per_tensor_f32_i8(i64 noundef %x_addr, i64 noundef %out_addr, i64 noundef %n, float noundef %inv_scale, i32 noundef %zero_point, i32 noundef %qmin, i32 noundef %qmax, i32 noundef %is_signed) local_unnamed_addr #0 {
entry:
  %inbuf = alloca [1024 x float], align 64
  %outbuf = alloca [1024 x i8], align 64
  %0 = inttoptr i64 %x_addr to ptr addrspace(1)
  %1 = inttoptr i64 %out_addr to ptr addrspace(1)
  %2 = tail call noundef range(i32 0, 255) i32 @llvm.xpu.load_param(i32 0), !range !4
  %3 = tail call noundef range(i32 1, 65) i32 @llvm.xpu.load_param(i32 2), !range !5
  %mul = mul nuw nsw i32 %3, %2
  %4 = tail call noundef range(i32 0, 64) i32 @llvm.xpu.core_id(), !range !6
  %add = add nuw nsw i32 %mul, %4
  %5 = tail call noundef range(i32 1, 256) i32 @llvm.xpu.load_param(i32 1), !range !7
  %mul5 = mul nuw nsw i32 %5, %3
  %add6 = add nsw i64 %n, 63
  %div = sdiv i64 %add6, 64
  %conv = zext nneg i32 %add to i64
  %mul7 = mul nsw i64 %div, %conv
  %conv8 = zext nneg i32 %mul5 to i64
  %div9 = sdiv i64 %mul7, %conv8
  %add10 = add nuw nsw i32 %add, 1
  %conv11 = zext nneg i32 %add10 to i64
  %mul12 = mul nsw i64 %div, %conv11
  %div14 = sdiv i64 %mul12, %conv8
  %mul15 = shl nsw i64 %div9, 6
  %mul16 = shl nsw i64 %div14, 6
  %spec.select = tail call i64 @llvm.smin.i64(i64 %mul16, i64 %n)
  %cmp17.not = icmp slt i64 %mul15, %spec.select
  br i1 %cmp17.not, label %if.end19, label %cleanup

if.end19:                                         ; preds = %entry
  call void @llvm.lifetime.start.p0(i64 4096, ptr nonnull %inbuf) #8
  call void @llvm.lifetime.start.p0(i64 1024, ptr nonnull %outbuf) #8
  %conv20 = sitofp i32 %zero_point to float
  %conv21 = sitofp i32 %qmin to float
  %sub = fsub float %conv21, %conv20
  %conv22 = sitofp i32 %qmax to float
  %sub23 = fsub float %conv22, %conv20
  %tobool.not = icmp eq i32 %is_signed, 0
  %add24 = fadd float %conv20, 1.280000e+02
  %cond = select i1 %tobool.not, float %conv20, float %add24
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.cond.cleanup109
  call void @llvm.lifetime.end.p0(i64 1024, ptr nonnull %outbuf) #8
  call void @llvm.lifetime.end.p0(i64 4096, ptr nonnull %inbuf) #8
  br label %cleanup

for.body:                                         ; preds = %if.end19, %for.cond.cleanup109
  %u94.0290 = phi <64 x i8> [ undef, %if.end19 ], [ %u94.2, %for.cond.cleanup109 ]
  %pos.0289 = phi i64 [ %mul15, %if.end19 ], [ %add130, %for.cond.cleanup109 ]
  %u.0288 = phi <64 x i8> [ undef, %if.end19 ], [ %u.2, %for.cond.cleanup109 ]
  %sub26 = sub nsw i64 %spec.select, %pos.0289
  %cond32234 = call i64 @llvm.smin.i64(i64 %sub26, i64 1024)
  %cond32 = trunc i64 %cond32234 to i32
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %0, i64 %pos.0289
  %mul33 = shl nsw i32 %cond32, 2
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %inbuf, ptr addrspace(1) %add.ptr, i32 0, i32 %mul33)
  call void @llvm.xpu.mfence.v2(i32 5)
  %and = and i32 %cond32, -64
  %cmp37282 = icmp sgt i32 %and, 0
  br i1 %tobool.not, label %for.cond36.preheader, label %for.cond67.preheader

for.cond67.preheader:                             ; preds = %for.body
  br i1 %cmp37282, label %for.body70, label %if.end105

for.cond36.preheader:                             ; preds = %for.body
  br i1 %cmp37282, label %for.body39, label %if.end105

for.body39:                                       ; preds = %for.cond36.preheader, %for.body39
  %i.0284 = phi i32 [ %add65, %for.body39 ], [ 0, %for.cond36.preheader ]
  %u.1283 = phi <64 x i8> [ %41, %for.body39 ], [ %u.0288, %for.cond36.preheader ]
  %add.ptr41 = getelementptr inbounds float, ptr %inbuf, i32 %i.0284
  %6 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr41, i32 0)
  %7 = bitcast <16 x i32> %6 to <16 x float>
  %add.ptr45 = getelementptr inbounds i8, ptr %add.ptr41, i32 64
  %8 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr45, i32 0)
  %9 = bitcast <16 x i32> %8 to <16 x float>
  %add.ptr49 = getelementptr inbounds i8, ptr %add.ptr41, i32 128
  %10 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr49, i32 0)
  %11 = bitcast <16 x i32> %10 to <16 x float>
  %add.ptr53 = getelementptr inbounds i8, ptr %add.ptr41, i32 192
  %12 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr53, i32 0)
  %13 = bitcast <16 x i32> %12 to <16 x float>
  %14 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %7)
  %15 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %14)
  %16 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %15)
  %17 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %16)
  %18 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %17)
  %19 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %18)
  %20 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %9)
  %21 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %20)
  %22 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %21)
  %23 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %22)
  %24 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %23)
  %25 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %24)
  %26 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %11)
  %27 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %26)
  %28 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %27)
  %29 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %28)
  %30 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %29)
  %31 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %30)
  %32 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %13)
  %33 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %32)
  %34 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %33)
  %35 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %34)
  %36 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %35)
  %37 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %36)
  %38 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %u.1283, <16 x float> %19, i32 0)
  %39 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %38, <16 x float> %25, i32 1)
  %40 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %39, <16 x float> %31, i32 2)
  %41 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %40, <16 x float> %37, i32 3)
  %add.ptr64 = getelementptr inbounds i8, ptr %outbuf, i32 %i.0284
  call void @llvm.xpu.vstore_mask64_mz(<64 x i8> %41, <64 x i1> <i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true>, ptr nonnull %add.ptr64, i32 0)
  %add65 = add nuw nsw i32 %i.0284, 64
  %cmp37 = icmp slt i32 %add65, %and
  br i1 %cmp37, label %for.body39, label %if.end105, !llvm.loop !8

for.body70:                                       ; preds = %for.cond67.preheader, %for.body70
  %u94.1280 = phi <64 x i8> [ %77, %for.body70 ], [ %u94.0290, %for.cond67.preheader ]
  %i66.0279 = phi i32 [ %add103, %for.body70 ], [ 0, %for.cond67.preheader ]
  %add.ptr73 = getelementptr inbounds float, ptr %inbuf, i32 %i66.0279
  %42 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr73, i32 0)
  %43 = bitcast <16 x i32> %42 to <16 x float>
  %add.ptr78 = getelementptr inbounds i8, ptr %add.ptr73, i32 64
  %44 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr78, i32 0)
  %45 = bitcast <16 x i32> %44 to <16 x float>
  %add.ptr83 = getelementptr inbounds i8, ptr %add.ptr73, i32 128
  %46 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr83, i32 0)
  %47 = bitcast <16 x i32> %46 to <16 x float>
  %add.ptr88 = getelementptr inbounds i8, ptr %add.ptr73, i32 192
  %48 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr88, i32 0)
  %49 = bitcast <16 x i32> %48 to <16 x float>
  %50 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %43)
  %51 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %50)
  %52 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %51)
  %53 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %52)
  %54 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %53)
  %55 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %54)
  %56 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %45)
  %57 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %56)
  %58 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %57)
  %59 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %58)
  %60 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %59)
  %61 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %60)
  %62 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %47)
  %63 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %62)
  %64 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %63)
  %65 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %64)
  %66 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %65)
  %67 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %66)
  %68 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %49)
  %69 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %68)
  %70 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %69)
  %71 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %70)
  %72 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %71)
  %73 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %cond, <16 x float> %72)
  %74 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %u94.1280, <16 x float> %55, i32 0)
  %75 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %74, <16 x float> %61, i32 1)
  %76 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %75, <16 x float> %67, i32 2)
  %77 = call noundef <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8> %76, <16 x float> %73, i32 3)
  %78 = bitcast <64 x i8> %77 to <16 x float>
  %79 = call noundef <16 x float> @llvm.xpu.svxor_f_mr1_rn(float 0xB810101000000000, <16 x float> %78)
  %add.ptr101 = getelementptr inbounds i8, ptr %outbuf, i32 %i66.0279
  %80 = bitcast <16 x float> %79 to <64 x i8>
  call void @llvm.xpu.vstore_mask64_mz(<64 x i8> %80, <64 x i1> <i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true>, ptr nonnull %add.ptr101, i32 0)
  %add103 = add nuw nsw i32 %i66.0279, 64
  %cmp68 = icmp slt i32 %add103, %and
  br i1 %cmp68, label %for.body70, label %if.end105, !llvm.loop !10

if.end105:                                        ; preds = %for.body70, %for.body39, %for.cond67.preheader, %for.cond36.preheader
  %u.2 = phi <64 x i8> [ %u.0288, %for.cond36.preheader ], [ %u.0288, %for.cond67.preheader ], [ %41, %for.body39 ], [ %u.0288, %for.body70 ]
  %u94.2 = phi <64 x i8> [ %u94.0290, %for.cond36.preheader ], [ %u94.0290, %for.cond67.preheader ], [ %u94.0290, %for.body39 ], [ %77, %for.body70 ]
  %cmp108286.not = icmp eq i32 %and, %cond32
  br i1 %cmp108286.not, label %for.cond.cleanup109, label %for.body110

for.cond.cleanup109:                              ; preds = %if.end118, %if.end105
  call void @llvm.xpu.mfence.v2(i32 1)
  %add.ptr128 = getelementptr inbounds i8, ptr addrspace(1) %1, i64 %pos.0289
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %add.ptr128, ptr nonnull %outbuf, i32 0, i32 %cond32)
  call void @llvm.xpu.mfence.v2(i32 5)
  %add130 = add nsw i64 %pos.0289, 1024
  %cmp25 = icmp slt i64 %add130, %spec.select
  br i1 %cmp25, label %for.body, label %for.cond.cleanup, !llvm.loop !11

for.body110:                                      ; preds = %if.end105, %if.end118
  %i106.0287 = phi i32 [ %inc, %if.end118 ], [ %and, %if.end105 ]
  %arrayidx = getelementptr inbounds [1024 x float], ptr %inbuf, i32 0, i32 %i106.0287
  %81 = load float, ptr %arrayidx, align 4, !tbaa !12
  %mul111 = fmul float %81, %inv_scale
  %cmp112 = fcmp olt float %mul111, %sub
  br i1 %cmp112, label %if.end118, label %if.else114

if.else114:                                       ; preds = %for.body110
  %cmp115 = fcmp ogt float %mul111, %sub23
  br i1 %cmp115, label %if.then116, label %if.end118

if.then116:                                       ; preds = %if.else114
  br label %if.end118

if.end118:                                        ; preds = %for.body110, %if.else114, %if.then116
  %v.0 = phi float [ %sub23, %if.then116 ], [ %mul111, %if.else114 ], [ %sub, %for.body110 ]
  %add119 = fadd float %v.0, 0x4168000000000000
  %sub120 = fadd float %add119, 0xC168000000000000
  %add121 = fadd float %sub120, %conv20
  %conv122 = fptosi float %add121 to i32
  %conv123 = trunc i32 %conv122 to i8
  %arrayidx124 = getelementptr inbounds [1024 x i8], ptr %outbuf, i32 0, i32 %i106.0287
  store i8 %conv123, ptr %arrayidx124, align 1, !tbaa !16
  %inc = add nsw i32 %i106.0287, 1
  %cmp108 = icmp slt i32 %inc, %cond32
  br i1 %cmp108, label %for.body110, label %for.cond.cleanup109, !llvm.loop !17

cleanup:                                          ; preds = %entry, %for.cond.cleanup
  ret i32 0
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree nosync nounwind memory(none)
declare i32 @llvm.xpu.load_param(i32) #2

; Function Attrs: nofree nosync nounwind memory(none)
declare i32 @llvm.xpu.core_id() #2

; Function Attrs: nounwind memory(argmem: readwrite)
declare void @llvm.xpu.gm2lm_v3(ptr, ptr addrspace(1), i32, i32) #3

; Function Attrs: nounwind
declare void @llvm.xpu.mfence.v2(i32) #4

; Function Attrs: nofree nounwind memory(read)
declare <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr, i32) #5

; Function Attrs: nofree nosync nounwind memory(none)
declare <16 x float> @llvm.xpu.svmul_f_mr1_rn(float, <16 x float>) #2

; Function Attrs: nofree nosync nounwind memory(none)
declare <16 x float> @llvm.xpu.svmax_f_mr1_rn(float, <16 x float>) #2

; Function Attrs: nofree nosync nounwind memory(none)
declare <16 x float> @llvm.xpu.svmin_f_mr1_rn(float, <16 x float>) #2

; Function Attrs: nofree nosync nounwind memory(none)
declare <16 x float> @llvm.xpu.svadd_f_mr1_rn(float, <16 x float>) #2

; Function Attrs: nofree nosync nounwind memory(none)
declare <64 x i8> @llvm.xpu.vfloat2ufix8(<64 x i8>, <16 x float>, i32) #2

; Function Attrs: nounwind memory(write)
declare void @llvm.xpu.vstore_mask64_mz(<64 x i8>, <64 x i1>, ptr, i32) #6

; Function Attrs: nofree nosync nounwind memory(none)
declare <16 x float> @llvm.xpu.svxor_f_mr1_rn(float, <16 x float>) #2

; Function Attrs: nounwind memory(argmem: readwrite)
declare void @llvm.xpu.lm2gm_v3(ptr addrspace(1), ptr, i32, i32) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smin.i64(i64, i64) #7

attributes #0 = { mustprogress nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "target-features"="+bigcore" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) "target-features"="+bigcore" }
attributes #2 = { nofree nosync nounwind memory(none) "target-features"="+bigcore" }
attributes #3 = { nounwind memory(argmem: readwrite) "target-features"="+bigcore" }
attributes #4 = { nounwind "target-features"="+bigcore" }
attributes #5 = { nofree nounwind memory(read) "target-features"="+bigcore" }
attributes #6 = { nounwind memory(write) "target-features"="+bigcore" }
attributes #7 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #8 = { nounwind }

!llvm.module.flags = !{!0, !1}
!xpu.host.triple = !{!2}
!llvm.ident = !{!3}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{!"x86_64-baidu-linux-gnu"}
!3 = !{!"KUNLUNXIN XPU C/C++ Compiler Version 4.0.0, based on clang version 19.1.7 (b526e9ed77e93b92ce71f434d0bfd2c7ad245c37)"}
!4 = !{i32 0, i32 255}
!5 = !{i32 1, i32 65}
!6 = !{i32 0, i32 64}
!7 = !{i32 1, i32 256}
!8 = distinct !{!8, !9}
!9 = !{!"llvm.loop.mustprogress"}
!10 = distinct !{!10, !9}
!11 = distinct !{!11, !9}
!12 = !{!13, !13, i64 0}
!13 = !{!"float", !14, i64 0}
!14 = !{!"omnipotent char", !15, i64 0}
!15 = !{!"Simple C++ TBAA"}
!16 = !{!14, !14, i64 0}
!17 = distinct !{!17, !9}
