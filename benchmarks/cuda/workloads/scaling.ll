; ModuleID = 'benchmarks/cuda/workloads/scaling.metal'
source_filename = "benchmarks/cuda/workloads/scaling.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx27.0.0"

@_ZZ7row_sumPU9MTLdeviceKfS0_PU9MTLdevicefRU11MTLconstantKjjjjE7partial = internal unnamed_addr addrspace(3) global [8 x float] undef, align 4

; Function Attrs: argmemonly mustprogress nofree norecurse nosync nounwind willreturn
define void @VecAdd_kernel(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %1, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %2, i32 addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4, i32 noundef %5, i32 noundef %6) local_unnamed_addr #0 {
  %8 = load i32, i32 addrspace(2)* %3, align 4, !tbaa !38, !alias.scope !42, !noalias !45
  %9 = icmp ugt i32 %8, %4
  br i1 %9, label %10, label %18

10:                                               ; preds = %7
  %11 = zext i32 %4 to i64
  %12 = getelementptr inbounds float, float addrspace(1)* %2, i64 %11
  %13 = getelementptr inbounds float, float addrspace(1)* %1, i64 %11
  %14 = getelementptr inbounds float, float addrspace(1)* %0, i64 %11
  %15 = load float, float addrspace(1)* %14, align 4, !tbaa !49, !alias.scope !51, !noalias !52
  %16 = load float, float addrspace(1)* %13, align 4, !tbaa !49, !alias.scope !53, !noalias !54
  %17 = fadd float %15, %16
  store float %17, float addrspace(1)* %12, align 4, !tbaa !49, !alias.scope !55, !noalias !56
  br label %18

18:                                               ; preds = %10, %7
  ret void
}

; Function Attrs: argmemonly mustprogress nofree nosync nounwind
define void @fma_serial(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %1, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %2, i32 addrspace(2)* nocapture noundef readnone align 4 dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4, i32 noundef %5, i32 noundef %6) local_unnamed_addr #1 {
  %8 = zext i32 %4 to i64
  %9 = getelementptr inbounds float, float addrspace(1)* %0, i64 %8
  %10 = load float, float addrspace(1)* %9, align 4, !tbaa !49, !alias.scope !57, !noalias !60
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 %8
  %12 = load float, float addrspace(1)* %11, align 4, !tbaa !49, !alias.scope !63, !noalias !64
  br label %15

13:                                               ; preds = %15
  %14 = getelementptr inbounds float, float addrspace(1)* %2, i64 %8
  store float %18, float addrspace(1)* %14, align 4, !tbaa !49, !alias.scope !65, !noalias !66
  ret void

15:                                               ; preds = %7, %15
  %16 = phi i32 [ 0, %7 ], [ %19, %15 ]
  %17 = phi float [ %10, %7 ], [ %18, %15 ]
  %18 = tail call float @air.fma.f32(float %10, float %12, float %17) #5
  %19 = add nuw nsw i32 %16, 1
  %20 = icmp eq i32 %19, 128
  br i1 %20, label %13, label %15, !llvm.loop !67
}

; Function Attrs: argmemonly mustprogress nofree nosync nounwind
define void @fma_four(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %1, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %2, i32 addrspace(2)* nocapture noundef readnone align 4 dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4, i32 noundef %5, i32 noundef %6) local_unnamed_addr #1 {
  %8 = zext i32 %4 to i64
  %9 = getelementptr inbounds float, float addrspace(1)* %0, i64 %8
  %10 = load float, float addrspace(1)* %9, align 4, !tbaa !49, !alias.scope !70, !noalias !73
  %11 = getelementptr inbounds float, float addrspace(1)* %1, i64 %8
  %12 = load float, float addrspace(1)* %11, align 4, !tbaa !49, !alias.scope !76, !noalias !77
  %13 = fneg float %10
  %14 = fneg float %12
  br label %20

15:                                               ; preds = %20
  %16 = fadd float %26, %27
  %17 = fadd float %28, %29
  %18 = fadd float %16, %17
  %19 = getelementptr inbounds float, float addrspace(1)* %2, i64 %8
  store float %18, float addrspace(1)* %19, align 4, !tbaa !49, !alias.scope !78, !noalias !79
  ret void

20:                                               ; preds = %7, %20
  %21 = phi i32 [ 0, %7 ], [ %30, %20 ]
  %22 = phi float [ %14, %7 ], [ %29, %20 ]
  %23 = phi float [ %13, %7 ], [ %28, %20 ]
  %24 = phi float [ %12, %7 ], [ %27, %20 ]
  %25 = phi float [ %10, %7 ], [ %26, %20 ]
  %26 = tail call float @air.fma.f32(float %10, float %12, float %25) #5
  %27 = tail call float @air.fma.f32(float %10, float %10, float %24) #5
  %28 = tail call float @air.fma.f32(float %12, float %12, float %23) #5
  %29 = tail call float @air.fma.f32(float %13, float %12, float %22) #5
  %30 = add nuw nsw i32 %21, 1
  %31 = icmp eq i32 %30, 32
  br i1 %31, label %15, label %20, !llvm.loop !80
}

; Function Attrs: convergent mustprogress nounwind
define void @row_sum(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef readnone "air-buffer-no-alias" %1, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %2, i32 addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4, i32 noundef %5, i32 noundef %6) local_unnamed_addr #2 {
  %8 = load i32, i32 addrspace(2)* %3, align 4, !tbaa !38, !alias.scope !81, !noalias !84
  %9 = icmp eq i32 %8, 0
  br i1 %9, label %13, label %10

10:                                               ; preds = %7
  %11 = mul i32 %8, %6
  %12 = add i32 %11, %5
  br label %15

13:                                               ; preds = %15, %7
  %14 = phi float [ 0.000000e+00, %7 ], [ %22, %15 ]
  br label %28

15:                                               ; preds = %10, %15
  %16 = phi i32 [ 0, %10 ], [ %23, %15 ]
  %17 = phi float [ 0.000000e+00, %10 ], [ %22, %15 ]
  %18 = add i32 %12, %16
  %19 = zext i32 %18 to i64
  %20 = getelementptr inbounds float, float addrspace(1)* %0, i64 %19
  %21 = load float, float addrspace(1)* %20, align 4, !tbaa !49, !alias.scope !87, !noalias !88
  %22 = fadd float %17, %21
  %23 = add nuw i32 %16, 256
  %24 = icmp ult i32 %23, %8
  br i1 %24, label %15, label %13, !llvm.loop !89

25:                                               ; preds = %28
  %26 = and i32 %5, 31
  %27 = icmp eq i32 %26, 0
  br i1 %27, label %36, label %40

28:                                               ; preds = %13, %28
  %29 = phi i16 [ 16, %13 ], [ %34, %28 ]
  %30 = phi float [ %14, %13 ], [ %33, %28 ]
  %31 = freeze float %30
  %32 = tail call float @air.simd_shuffle_xor.f32(float %31, i16 %29) #6
  %33 = fadd float %31, %32
  %34 = lshr i16 %29, 1
  %35 = icmp ult i16 %29, 2
  br i1 %35, label %25, label %28, !llvm.loop !90

36:                                               ; preds = %25
  %37 = lshr i32 %5, 5
  %38 = zext i32 %37 to i64
  %39 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @_ZZ7row_sumPU9MTLdeviceKfS0_PU9MTLdevicefRU11MTLconstantKjjjjE7partial, i64 0, i64 %38
  store float %33, float addrspace(3)* %39, align 4, !tbaa !49
  br label %40

40:                                               ; preds = %36, %25
  tail call void @air.wg.barrier(i32 2, i32 1) #6
  %41 = icmp ult i32 %5, 32
  br i1 %41, label %42, label %60

42:                                               ; preds = %40
  %43 = and i32 %5, 7
  %44 = zext i32 %43 to i64
  %45 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* @_ZZ7row_sumPU9MTLdeviceKfS0_PU9MTLdevicefRU11MTLconstantKjjjjE7partial, i64 0, i64 %44
  %46 = load float, float addrspace(3)* %45, align 4, !tbaa !49
  br label %49

47:                                               ; preds = %49
  %48 = icmp eq i32 %5, 0
  br i1 %48, label %57, label %60

49:                                               ; preds = %42, %49
  %50 = phi i16 [ 4, %42 ], [ %55, %49 ]
  %51 = phi float [ %46, %42 ], [ %54, %49 ]
  %52 = freeze float %51
  %53 = tail call float @air.simd_shuffle_xor.f32(float %52, i16 %50) #6
  %54 = fadd float %52, %53
  %55 = lshr i16 %50, 1
  %56 = icmp ult i16 %50, 2
  br i1 %56, label %47, label %49, !llvm.loop !91

57:                                               ; preds = %47
  %58 = zext i32 %6 to i64
  %59 = getelementptr inbounds float, float addrspace(1)* %2, i64 %58
  store float %54, float addrspace(1)* %59, align 4, !tbaa !49, !alias.scope !92, !noalias !93
  br label %60

60:                                               ; preds = %47, %57, %40
  ret void
}

; Function Attrs: argmemonly mustprogress nofree nosync nounwind
define void @gemm(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %1, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %2, i32 addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4, i32 noundef %5, i32 noundef %6) local_unnamed_addr #1 {
  %8 = load i32, i32 addrspace(2)* %3, align 4, !tbaa !38, !alias.scope !94, !noalias !97
  %9 = add i32 %8, -1
  %10 = and i32 %9, %4
  %11 = sub i32 %4, %10
  %12 = icmp eq i32 %8, 0
  br i1 %12, label %13, label %17

13:                                               ; preds = %17, %7
  %14 = phi float [ 0.000000e+00, %7 ], [ %29, %17 ]
  %15 = zext i32 %4 to i64
  %16 = getelementptr inbounds float, float addrspace(1)* %2, i64 %15
  store float %14, float addrspace(1)* %16, align 4, !tbaa !49, !alias.scope !101, !noalias !102
  ret void

17:                                               ; preds = %7, %17
  %18 = phi i32 [ %30, %17 ], [ 0, %7 ]
  %19 = phi float [ %29, %17 ], [ 0.000000e+00, %7 ]
  %20 = add i32 %11, %18
  %21 = zext i32 %20 to i64
  %22 = getelementptr inbounds float, float addrspace(1)* %0, i64 %21
  %23 = load float, float addrspace(1)* %22, align 4, !tbaa !49, !alias.scope !103, !noalias !104
  %24 = mul i32 %18, %8
  %25 = add i32 %24, %10
  %26 = zext i32 %25 to i64
  %27 = getelementptr inbounds float, float addrspace(1)* %1, i64 %26
  %28 = load float, float addrspace(1)* %27, align 4, !tbaa !49, !alias.scope !105, !noalias !106
  %29 = tail call float @air.fma.f32(float %23, float %28, float %19) #5
  %30 = add nuw i32 %18, 1
  %31 = icmp eq i32 %30, %8
  br i1 %31, label %13, label %17, !llvm.loop !107
}

; Function Attrs: argmemonly mustprogress nofree nosync nounwind
define void @gemm4(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %0, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %1, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %2, i32 addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4, i32 noundef %5, i32 noundef %6) local_unnamed_addr #1 {
  %8 = load i32, i32 addrspace(2)* %3, align 4, !tbaa !38, !alias.scope !108, !noalias !111
  %9 = add i32 %8, -1
  %10 = and i32 %9, %4
  %11 = sub i32 %4, %10
  %12 = shl i32 %11, 2
  %13 = icmp eq i32 %8, 0
  br i1 %13, label %17, label %14

14:                                               ; preds = %7
  %15 = shl i32 %8, 1
  %16 = mul i32 %8, 3
  br label %36

17:                                               ; preds = %36, %7
  %18 = phi i32 [ 0, %7 ], [ %16, %36 ]
  %19 = phi i32 [ 0, %7 ], [ %15, %36 ]
  %20 = phi float [ 0.000000e+00, %7 ], [ %56, %36 ]
  %21 = phi float [ 0.000000e+00, %7 ], [ %61, %36 ]
  %22 = phi float [ 0.000000e+00, %7 ], [ %66, %36 ]
  %23 = phi float [ 0.000000e+00, %7 ], [ %51, %36 ]
  %24 = add i32 %12, %10
  %25 = zext i32 %24 to i64
  %26 = getelementptr inbounds float, float addrspace(1)* %2, i64 %25
  store float %23, float addrspace(1)* %26, align 4, !tbaa !49, !alias.scope !115, !noalias !116
  %27 = add i32 %24, %8
  %28 = zext i32 %27 to i64
  %29 = getelementptr inbounds float, float addrspace(1)* %2, i64 %28
  store float %20, float addrspace(1)* %29, align 4, !tbaa !49, !alias.scope !115, !noalias !116
  %30 = add i32 %24, %19
  %31 = zext i32 %30 to i64
  %32 = getelementptr inbounds float, float addrspace(1)* %2, i64 %31
  store float %21, float addrspace(1)* %32, align 4, !tbaa !49, !alias.scope !115, !noalias !116
  %33 = add i32 %24, %18
  %34 = zext i32 %33 to i64
  %35 = getelementptr inbounds float, float addrspace(1)* %2, i64 %34
  store float %22, float addrspace(1)* %35, align 4, !tbaa !49, !alias.scope !115, !noalias !116
  ret void

36:                                               ; preds = %14, %36
  %37 = phi float [ 0.000000e+00, %14 ], [ %51, %36 ]
  %38 = phi i32 [ 0, %14 ], [ %67, %36 ]
  %39 = phi float [ 0.000000e+00, %14 ], [ %66, %36 ]
  %40 = phi float [ 0.000000e+00, %14 ], [ %61, %36 ]
  %41 = phi float [ 0.000000e+00, %14 ], [ %56, %36 ]
  %42 = mul i32 %38, %8
  %43 = add i32 %42, %10
  %44 = zext i32 %43 to i64
  %45 = getelementptr inbounds float, float addrspace(1)* %1, i64 %44
  %46 = load float, float addrspace(1)* %45, align 4, !tbaa !49, !alias.scope !117, !noalias !118
  %47 = add i32 %38, %12
  %48 = zext i32 %47 to i64
  %49 = getelementptr inbounds float, float addrspace(1)* %0, i64 %48
  %50 = load float, float addrspace(1)* %49, align 4, !tbaa !49, !alias.scope !119, !noalias !120
  %51 = tail call float @air.fma.f32(float %50, float %46, float %37) #5
  %52 = add i32 %47, %8
  %53 = zext i32 %52 to i64
  %54 = getelementptr inbounds float, float addrspace(1)* %0, i64 %53
  %55 = load float, float addrspace(1)* %54, align 4, !tbaa !49, !alias.scope !119, !noalias !120
  %56 = tail call float @air.fma.f32(float %55, float %46, float %41) #5
  %57 = add i32 %47, %15
  %58 = zext i32 %57 to i64
  %59 = getelementptr inbounds float, float addrspace(1)* %0, i64 %58
  %60 = load float, float addrspace(1)* %59, align 4, !tbaa !49, !alias.scope !119, !noalias !120
  %61 = tail call float @air.fma.f32(float %60, float %46, float %40) #5
  %62 = add i32 %47, %16
  %63 = zext i32 %62 to i64
  %64 = getelementptr inbounds float, float addrspace(1)* %0, i64 %63
  %65 = load float, float addrspace(1)* %64, align 4, !tbaa !49, !alias.scope !119, !noalias !120
  %66 = tail call float @air.fma.f32(float %65, float %46, float %39) #5
  %67 = add nuw i32 %38, 1
  %68 = icmp eq i32 %67, %8
  br i1 %68, label %17, label %36, !llvm.loop !121
}

; Function Attrs: mustprogress nofree nosync nounwind readnone willreturn
declare float @air.fma.f32(float, float, float) local_unnamed_addr #3

; Function Attrs: convergent mustprogress nounwind willreturn
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #4

; Function Attrs: convergent mustprogress nounwind willreturn
declare float @air.simd_shuffle_xor.f32(float, i16) local_unnamed_addr #4

attributes #0 = { argmemonly mustprogress nofree norecurse nosync nounwind willreturn "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { argmemonly mustprogress nofree nosync nounwind "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #2 = { convergent mustprogress nounwind "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #3 = { mustprogress nofree nosync nounwind readnone willreturn }
attributes #4 = { convergent mustprogress nounwind willreturn }
attributes #5 = { nounwind readnone willreturn }
attributes #6 = { convergent nounwind willreturn }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.kernel = !{!9, !19, !22, !23, !29, !30}
!air.compile_options = !{!31, !32, !33}
!llvm.ident = !{!34}
!air.version = !{!35}
!air.language_version = !{!36}
!air.source_file_name = !{!37}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32, i32, i32)* @VecAdd_kernel, !10, !11}
!10 = !{}
!11 = !{!12, !13, !14, !15, !16, !17, !18}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"z"}
!15 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"n"}
!16 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!17 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t", !"air.arg_unused"}
!18 = !{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g", !"air.arg_unused"}
!19 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32, i32, i32)* @fma_serial, !10, !20}
!20 = !{!12, !13, !14, !21, !16, !17, !18}
!21 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"n", !"air.arg_unused"}
!22 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32, i32, i32)* @fma_four, !10, !20}
!23 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32, i32, i32)* @row_sum, !10, !24}
!24 = !{!12, !25, !14, !15, !26, !27, !28}
!25 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y", !"air.arg_unused"}
!26 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i", !"air.arg_unused"}
!27 = !{i32 5, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!28 = !{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!29 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32, i32, i32)* @gemm, !10, !11}
!30 = !{void (float addrspace(1)*, float addrspace(1)*, float addrspace(1)*, i32 addrspace(2)*, i32, i32, i32)* @gemm4, !10, !11}
!31 = !{!"air.compile.denorms_disable"}
!32 = !{!"air.compile.fast_math_disable"}
!33 = !{!"air.compile.framebuffer_fetch_enable"}
!34 = !{!"Apple metal version 32023.864 (metalfe-32023.864)"}
!35 = !{i32 2, i32 8, i32 0}
!36 = !{!"Metal", i32 4, i32 0, i32 0}
!37 = !{!"benchmarks/cuda/workloads/scaling.metal"}
!38 = !{!39, !39, i64 0}
!39 = !{!"int", !40, i64 0}
!40 = !{!"omnipotent char", !41, i64 0}
!41 = !{!"Simple C++ TBAA"}
!42 = !{!43}
!43 = distinct !{!43, !44, !"air-alias-scope-arg(3)"}
!44 = distinct !{!44, !"air-alias-scopes(VecAdd_kernel)"}
!45 = !{!46, !47, !48}
!46 = distinct !{!46, !44, !"air-alias-scope-arg(0)"}
!47 = distinct !{!47, !44, !"air-alias-scope-arg(1)"}
!48 = distinct !{!48, !44, !"air-alias-scope-arg(2)"}
!49 = !{!50, !50, i64 0}
!50 = !{!"float", !40, i64 0}
!51 = !{!46}
!52 = !{!47, !48, !43}
!53 = !{!47}
!54 = !{!46, !48, !43}
!55 = !{!48}
!56 = !{!46, !47, !43}
!57 = !{!58}
!58 = distinct !{!58, !59, !"air-alias-scope-arg(0)"}
!59 = distinct !{!59, !"air-alias-scopes(fma_serial)"}
!60 = !{!61, !62}
!61 = distinct !{!61, !59, !"air-alias-scope-arg(1)"}
!62 = distinct !{!62, !59, !"air-alias-scope-arg(2)"}
!63 = !{!61}
!64 = !{!58, !62}
!65 = !{!62}
!66 = !{!58, !61}
!67 = distinct !{!67, !68, !69}
!68 = !{!"llvm.loop.mustprogress"}
!69 = !{!"llvm.loop.unroll.enable"}
!70 = !{!71}
!71 = distinct !{!71, !72, !"air-alias-scope-arg(0)"}
!72 = distinct !{!72, !"air-alias-scopes(fma_four)"}
!73 = !{!74, !75}
!74 = distinct !{!74, !72, !"air-alias-scope-arg(1)"}
!75 = distinct !{!75, !72, !"air-alias-scope-arg(2)"}
!76 = !{!74}
!77 = !{!71, !75}
!78 = !{!75}
!79 = !{!71, !74}
!80 = distinct !{!80, !68, !69}
!81 = !{!82}
!82 = distinct !{!82, !83, !"air-alias-scope-arg(3)"}
!83 = distinct !{!83, !"air-alias-scopes(row_sum)"}
!84 = !{!85, !86}
!85 = distinct !{!85, !83, !"air-alias-scope-arg(0)"}
!86 = distinct !{!86, !83, !"air-alias-scope-arg(2)"}
!87 = !{!85}
!88 = !{!86, !82}
!89 = distinct !{!89, !68}
!90 = distinct !{!90, !68}
!91 = distinct !{!91, !68}
!92 = !{!86}
!93 = !{!85, !82}
!94 = !{!95}
!95 = distinct !{!95, !96, !"air-alias-scope-arg(3)"}
!96 = distinct !{!96, !"air-alias-scopes(gemm)"}
!97 = !{!98, !99, !100}
!98 = distinct !{!98, !96, !"air-alias-scope-arg(0)"}
!99 = distinct !{!99, !96, !"air-alias-scope-arg(1)"}
!100 = distinct !{!100, !96, !"air-alias-scope-arg(2)"}
!101 = !{!100}
!102 = !{!98, !99, !95}
!103 = !{!98}
!104 = !{!99, !100, !95}
!105 = !{!99}
!106 = !{!98, !100, !95}
!107 = distinct !{!107, !68}
!108 = !{!109}
!109 = distinct !{!109, !110, !"air-alias-scope-arg(3)"}
!110 = distinct !{!110, !"air-alias-scopes(gemm4)"}
!111 = !{!112, !113, !114}
!112 = distinct !{!112, !110, !"air-alias-scope-arg(0)"}
!113 = distinct !{!113, !110, !"air-alias-scope-arg(1)"}
!114 = distinct !{!114, !110, !"air-alias-scope-arg(2)"}
!115 = !{!114}
!116 = !{!112, !113, !109}
!117 = !{!113}
!118 = !{!112, !114, !109}
!119 = !{!112}
!120 = !{!113, !114, !109}
!121 = distinct !{!121, !68}
