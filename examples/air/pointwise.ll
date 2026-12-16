; ModuleID = 'target/air/pointwise.air'
source_filename = "examples/air/pointwise.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx27.0.0"

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: readwrite)
define void @vec_add(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %0, ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %1, ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %2, i32 noundef %3) local_unnamed_addr #0 {
  %5 = zext i32 %3 to i64
  %6 = getelementptr inbounds float, ptr addrspace(1) %0, i64 %5
  %7 = load float, ptr addrspace(1) %6, align 4, !tbaa !29, !alias.scope !33, !noalias !36
  %8 = getelementptr inbounds float, ptr addrspace(1) %1, i64 %5
  %9 = load float, ptr addrspace(1) %8, align 4, !tbaa !29, !alias.scope !39, !noalias !40
  %10 = fadd float %7, %9
  %11 = getelementptr inbounds float, ptr addrspace(1) %2, i64 %5
  store float %10, ptr addrspace(1) %11, align 4, !tbaa !29, !alias.scope !41, !noalias !42
  ret void
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(argmem: readwrite)
define void @saxpy(ptr addrspace(1) noundef readonly captures(none) "air-buffer-no-alias" %0, ptr addrspace(1) noundef captures(none) "air-buffer-no-alias" %1, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %2, ptr addrspace(2) noundef readonly align 4 captures(none) dereferenceable(4) "air-buffer-no-alias" %3, i32 noundef %4) local_unnamed_addr #1 {
  %6 = load i32, ptr addrspace(2) %3, align 4, !tbaa !43, !alias.scope !45, !noalias !48
  %7 = icmp ugt i32 %6, %4
  br i1 %7, label %8, label %16

8:                                                ; preds = %5
  %9 = load float, ptr addrspace(2) %2, align 4, !tbaa !29, !alias.scope !52, !noalias !53
  %10 = zext i32 %4 to i64
  %11 = getelementptr inbounds float, ptr addrspace(1) %0, i64 %10
  %12 = load float, ptr addrspace(1) %11, align 4, !tbaa !29, !alias.scope !54, !noalias !55
  %13 = getelementptr inbounds float, ptr addrspace(1) %1, i64 %10
  %14 = load float, ptr addrspace(1) %13, align 4, !tbaa !29, !alias.scope !56, !noalias !57
  %15 = tail call float @air.fma.f32(float %9, float %12, float %14) #3
  store float %15, ptr addrspace(1) %13, align 4, !tbaa !29, !alias.scope !56, !noalias !57
  br label %16

16:                                               ; preds = %8, %5
  ret void
}

; Function Attrs: mustprogress nofree nosync nounwind willreturn memory(none)
declare float @air.fma.f32(float, float, float) local_unnamed_addr #2

attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: readwrite) "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { mustprogress nofree nosync nounwind willreturn memory(argmem: readwrite) "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #2 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #3 = { nounwind willreturn memory(none) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.kernel = !{!9, !16}
!air.compile_options = !{!22, !23, !24}
!llvm.ident = !{!25}
!air.version = !{!26}
!air.language_version = !{!27}
!air.source_file_name = !{!28}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @vec_add, !10, !11}
!10 = !{}
!11 = !{!12, !13, !14, !15}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!14 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"z"}
!15 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!16 = !{ptr @saxpy, !10, !17}
!17 = !{!12, !18, !19, !20, !21}
!18 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"y"}
!19 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!20 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"n"}
!21 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
!22 = !{!"air.compile.denorms_disable"}
!23 = !{!"air.compile.fast_math_disable"}
!24 = !{!"air.compile.framebuffer_fetch_enable"}
!25 = !{!"Apple metal version 32023.864 (metalfe-32023.864)"}
!26 = !{i32 2, i32 8, i32 0}
!27 = !{!"Metal", i32 4, i32 0, i32 0}
!28 = !{!"examples/air/pointwise.metal"}
!29 = !{!30, !30, i64 0}
!30 = !{!"float", !31, i64 0}
!31 = !{!"omnipotent char", !32, i64 0}
!32 = !{!"Simple C++ TBAA"}
!33 = !{!34}
!34 = distinct !{!34, !35, !"air-alias-scope-arg(0)"}
!35 = distinct !{!35, !"air-alias-scopes(vec_add)"}
!36 = !{!37, !38}
!37 = distinct !{!37, !35, !"air-alias-scope-arg(1)"}
!38 = distinct !{!38, !35, !"air-alias-scope-arg(2)"}
!39 = !{!37}
!40 = !{!34, !38}
!41 = !{!38}
!42 = !{!34, !37}
!43 = !{!44, !44, i64 0}
!44 = !{!"int", !31, i64 0}
!45 = !{!46}
!46 = distinct !{!46, !47, !"air-alias-scope-arg(3)"}
!47 = distinct !{!47, !"air-alias-scopes(saxpy)"}
!48 = !{!49, !50, !51}
!49 = distinct !{!49, !47, !"air-alias-scope-arg(0)"}
!50 = distinct !{!50, !47, !"air-alias-scope-arg(1)"}
!51 = distinct !{!51, !47, !"air-alias-scope-arg(2)"}
!52 = !{!51}
!53 = !{!49, !50, !46}
!54 = !{!49}
!55 = !{!50, !51, !46}
!56 = !{!50}
!57 = !{!49, !51, !46}
