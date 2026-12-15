; ModuleID = '-'
source_filename = "-"
target datalayout = "e-m:e-p:32:32-p1:64:64-p2:32:32-p4:32:32-p135:64:64-p134:64:64-p133:32:32-p131:64:64-i1:8:32-i8:8:32-i16:16:32-i64:64:64-f64:64:64-v512:512-a:0:32-n32-S32"
target triple = "xpu3-baidu-none-gnu"

; Function Attrs: convergent mustprogress nounwind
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
  call void @llvm.lifetime.start.p0(i64 4096, ptr nonnull %inbuf) #7
  call void @llvm.lifetime.start.p0(i64 1024, ptr nonnull %outbuf) #7
  %conv20 = sitofp i32 %zero_point to float
  %conv21 = sitofp i32 %qmin to float
  %sub = fsub float %conv21, %conv20
  %conv22 = sitofp i32 %qmax to float
  %sub23 = fsub float %conv22, %conv20
  %tobool.not = icmp eq i32 %is_signed, 0
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.cond.cleanup93
  call void @llvm.lifetime.end.p0(i64 1024, ptr nonnull %outbuf) #7
  call void @llvm.lifetime.end.p0(i64 4096, ptr nonnull %inbuf) #7
  br label %cleanup

for.body:                                         ; preds = %if.end19, %for.cond.cleanup93
  %pos.0255 = phi i64 [ %mul15, %if.end19 ], [ %add114, %for.cond.cleanup93 ]
  %sub25 = sub nsw i64 %spec.select, %pos.0255
  %cond205 = call i64 @llvm.smin.i64(i64 %sub25, i64 1024)
  %cond = trunc i64 %cond205 to i32
  %add.ptr = getelementptr inbounds float, ptr addrspace(1) %0, i64 %pos.0255
  %mul28 = shl nsw i32 %cond, 2
  call void @llvm.xpu.gm2lm_v3(ptr nonnull %inbuf, ptr addrspace(1) %add.ptr, i32 0, i32 %mul28)
  call void @llvm.xpu.mfence.v2(i32 5)
  %and = and i32 %cond, -64
  %cmp31251 = icmp sgt i32 %and, 0
  br i1 %tobool.not, label %for.cond30.preheader, label %for.cond57.preheader

for.cond57.preheader:                             ; preds = %for.body
  br i1 %cmp31251, label %for.body60, label %if.end89

for.cond30.preheader:                             ; preds = %for.body
  br i1 %cmp31251, label %for.body33, label %if.end89

for.body33:                                       ; preds = %for.cond30.preheader, %for.body33
  %i.0252 = phi i32 [ %add55, %for.body33 ], [ 0, %for.cond30.preheader ]
  %add.ptr35 = getelementptr inbounds float, ptr %inbuf, i32 %i.0252
  %6 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr35, i32 0)
  %7 = bitcast <16 x i32> %6 to <16 x float>
  %add.ptr39 = getelementptr inbounds i8, ptr %add.ptr35, i32 64
  %8 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr39, i32 0)
  %9 = bitcast <16 x i32> %8 to <16 x float>
  %add.ptr43 = getelementptr inbounds i8, ptr %add.ptr35, i32 128
  %10 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr43, i32 0)
  %11 = bitcast <16 x i32> %10 to <16 x float>
  %add.ptr47 = getelementptr inbounds i8, ptr %add.ptr35, i32 192
  %12 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr47, i32 0)
  %13 = bitcast <16 x i32> %12 to <16 x float>
  %14 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %7)
  %15 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %14)
  %16 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %15)
  %17 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %16)
  %18 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %17)
  %19 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %18)
  %20 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %9)
  %21 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %20)
  %22 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %21)
  %23 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %22)
  %24 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %23)
  %25 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %24)
  %26 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %11)
  %27 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %26)
  %28 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %27)
  %29 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %28)
  %30 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %29)
  %31 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %30)
  %32 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %13)
  %33 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %32)
  %34 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %33)
  %35 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %34)
  %36 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %35)
  %37 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %36)
  %add.ptr54 = getelementptr inbounds i8, ptr %outbuf, i32 %i.0252
  call void asm sideeffect "vfloat2ufix8_ll.rz vr0, $0\0Avfloat2ufix8_lh.rz vr0, $1\0Avfloat2ufix8_hl.rz vr0, $2\0Avfloat2ufix8_hh.rz vr0, $3\0Avstore.mz vr0{mr1}, 0($4)", "v,v,v,v,r,~{vr0}"(<16 x float> %19, <16 x float> %25, <16 x float> %31, <16 x float> %37, ptr nonnull %add.ptr54) #8, !srcloc !8
  %add55 = add nuw nsw i32 %i.0252, 64
  %cmp31 = icmp slt i32 %add55, %and
  br i1 %cmp31, label %for.body33, label %if.end89, !llvm.loop !9

for.body60:                                       ; preds = %for.cond57.preheader, %for.body60
  %i56.0250 = phi i32 [ %add87, %for.body60 ], [ 0, %for.cond57.preheader ]
  %add.ptr63 = getelementptr inbounds float, ptr %inbuf, i32 %i56.0250
  %38 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr63, i32 0)
  %39 = bitcast <16 x i32> %38 to <16 x float>
  %add.ptr68 = getelementptr inbounds i8, ptr %add.ptr63, i32 64
  %40 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr68, i32 0)
  %41 = bitcast <16 x i32> %40 to <16 x float>
  %add.ptr73 = getelementptr inbounds i8, ptr %add.ptr63, i32 128
  %42 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr73, i32 0)
  %43 = bitcast <16 x i32> %42 to <16 x float>
  %add.ptr78 = getelementptr inbounds i8, ptr %add.ptr63, i32 192
  %44 = call <16 x i32> @llvm.xpu.vload_mask16_mr1(ptr nonnull readonly %add.ptr78, i32 0)
  %45 = bitcast <16 x i32> %44 to <16 x float>
  %46 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %39)
  %47 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %46)
  %48 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %47)
  %49 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %48)
  %50 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %49)
  %51 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %50)
  %52 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %41)
  %53 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %52)
  %54 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %53)
  %55 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %54)
  %56 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %55)
  %57 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %56)
  %58 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %43)
  %59 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %58)
  %60 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %59)
  %61 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %60)
  %62 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %61)
  %63 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %62)
  %64 = call noundef <16 x float> @llvm.xpu.svmul_f_mr1_rn(float %inv_scale, <16 x float> %45)
  %65 = call noundef <16 x float> @llvm.xpu.svmax_f_mr1_rn(float %sub, <16 x float> %64)
  %66 = call noundef <16 x float> @llvm.xpu.svmin_f_mr1_rn(float %sub23, <16 x float> %65)
  %67 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0x4168000000000000, <16 x float> %66)
  %68 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float 0xC168000000000000, <16 x float> %67)
  %69 = call noundef <16 x float> @llvm.xpu.svadd_f_mr1_rn(float %conv20, <16 x float> %68)
  %add.ptr85 = getelementptr inbounds i8, ptr %outbuf, i32 %i56.0250
  call void asm sideeffect "vfloat2fix8_ll.rz vr0, $0\0Avfloat2fix8_lh.rz vr0, $1\0Avfloat2fix8_hl.rz vr0, $2\0Avfloat2fix8_hh.rz vr0, $3\0Avstore.mz vr0{mr1}, 0($4)", "v,v,v,v,r,~{vr0}"(<16 x float> %51, <16 x float> %57, <16 x float> %63, <16 x float> %69, ptr nonnull %add.ptr85) #8, !srcloc !11
  %add87 = add nuw nsw i32 %i56.0250, 64
  %cmp58 = icmp slt i32 %add87, %and
  br i1 %cmp58, label %for.body60, label %if.end89, !llvm.loop !12

if.end89:                                         ; preds = %for.body60, %for.body33, %for.cond57.preheader, %for.cond30.preheader
  %cmp92253.not = icmp eq i32 %and, %cond
  br i1 %cmp92253.not, label %for.cond.cleanup93, label %for.body94

for.cond.cleanup93:                               ; preds = %if.end102, %if.end89
  call void @llvm.xpu.mfence.v2(i32 1)
  %add.ptr112 = getelementptr inbounds i8, ptr addrspace(1) %1, i64 %pos.0255
  call void @llvm.xpu.lm2gm_v3(ptr addrspace(1) %add.ptr112, ptr nonnull %outbuf, i32 0, i32 %cond)
  call void @llvm.xpu.mfence.v2(i32 5)
  %add114 = add nsw i64 %pos.0255, 1024
  %cmp24 = icmp slt i64 %add114, %spec.select
  br i1 %cmp24, label %for.body, label %for.cond.cleanup, !llvm.loop !13

for.body94:                                       ; preds = %if.end89, %if.end102
  %i90.0254 = phi i32 [ %inc, %if.end102 ], [ %and, %if.end89 ]
  %arrayidx = getelementptr inbounds [1024 x float], ptr %inbuf, i32 0, i32 %i90.0254
  %70 = load float, ptr %arrayidx, align 4, !tbaa !14
  %mul95 = fmul float %70, %inv_scale
  %cmp96 = fcmp olt float %mul95, %sub
  br i1 %cmp96, label %if.end102, label %if.else98

if.else98:                                        ; preds = %for.body94
  %cmp99 = fcmp ogt float %mul95, %sub23
  br i1 %cmp99, label %if.then100, label %if.end102

if.then100:                                       ; preds = %if.else98
  br label %if.end102

if.end102:                                        ; preds = %for.body94, %if.else98, %if.then100
  %v.0 = phi float [ %sub23, %if.then100 ], [ %mul95, %if.else98 ], [ %sub, %for.body94 ]
  %add103 = fadd float %v.0, 0x4168000000000000
  %sub104 = fadd float %add103, 0xC168000000000000
  %add105 = fadd float %sub104, %conv20
  %conv106 = fptosi float %add105 to i32
  %conv107 = trunc i32 %conv106 to i8
  %arrayidx108 = getelementptr inbounds [1024 x i8], ptr %outbuf, i32 0, i32 %i90.0254
  store i8 %conv107, ptr %arrayidx108, align 1, !tbaa !18
  %inc = add nsw i32 %i90.0254, 1
  %cmp92 = icmp slt i32 %inc, %cond
  br i1 %cmp92, label %for.body94, label %for.cond.cleanup93, !llvm.loop !19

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

; Function Attrs: nounwind memory(argmem: readwrite)
declare void @llvm.xpu.lm2gm_v3(ptr addrspace(1), ptr, i32, i32) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smin.i64(i64, i64) #6

attributes #0 = { convergent mustprogress nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="xpu3" "target-features"="+bigcore" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) "target-features"="+bigcore" }
attributes #2 = { nofree nosync nounwind memory(none) "target-features"="+bigcore" }
attributes #3 = { nounwind memory(argmem: readwrite) "target-features"="+bigcore" }
attributes #4 = { nounwind "target-features"="+bigcore" }
attributes #5 = { nofree nounwind memory(read) "target-features"="+bigcore" }
attributes #6 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { nounwind }
attributes #8 = { convergent nounwind }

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
!8 = !{i64 2293, i64 2345, i64 2396, i64 2447, i64 2498}
!9 = distinct !{!9, !10}
!10 = !{!"llvm.loop.mustprogress"}
!11 = !{i64 3279, i64 3330, i64 3380, i64 3430, i64 3480}
!12 = distinct !{!12, !10}
!13 = distinct !{!13, !10}
!14 = !{!15, !15, i64 0}
!15 = !{!"float", !16, i64 0}
!16 = !{!"omnipotent char", !17, i64 0}
!17 = !{!"Simple C++ TBAA"}
!18 = !{!16, !16, i64 0}
!19 = distinct !{!19, !10}
