cmake_minimum_required(VERSION 3.24)
project(Blitz VERSION 0.1.0 LANGUAGES CXX CUDA)
include(CTest)
find_package(CUDAToolkit REQUIRED)
# Keep generated application builds in the single preset directory. Scratch
# benchmark runtimes belong under benchmarks/.runtime, never under build/.
set(_blitz_source_root "${CMAKE_SOURCE_DIR}")
set(_blitz_canonical_build "${CMAKE_SOURCE_DIR}/build/windows-cuda")
cmake_path(IS_PREFIX _blitz_source_root "${CMAKE_BINARY_DIR}" NORMALIZE _blitz_in_source_tree)
cmake_path(COMPARE "${CMAKE_BINARY_DIR}" EQUAL "${_blitz_canonical_build}" _blitz_is_canonical)
if(_blitz_in_source_tree AND NOT _blitz_is_canonical)
    message(FATAL_ERROR "Use the one Blitz build directory: cmake --preset windows-cuda")
endif()
# A normal build is already runnable. Avoid producing a second copy inside build/.
install(CODE "
    file(TO_CMAKE_PATH \"${CMAKE_SOURCE_DIR}/build\" _blitz_build_root)
    file(TO_CMAKE_PATH \"\${CMAKE_INSTALL_PREFIX}\" _blitz_install_root)
    get_filename_component(_blitz_install_root \"\${_blitz_install_root}\" ABSOLUTE)
    string(TOLOWER \"\${_blitz_build_root}\" _blitz_build_root)
    string(TOLOWER \"\${_blitz_install_root}\" _blitz_install_root)
    cmake_path(IS_PREFIX _blitz_build_root \"\${_blitz_install_root}\" NORMALIZE _blitz_inside_build)
    if(_blitz_inside_build)
        message(FATAL_ERROR \"Do not install another copy inside build/. Run build/windows-cuda/blitz.exe, or choose an install destination outside build/.\")
    endif()
")

set(BLITZ_ONNXRUNTIME_DIR "" CACHE PATH "Path to ONNX Runtime GPU C++ SDK")
if(NOT BLITZ_ONNXRUNTIME_DIR AND DEFINED ENV{LOCALAPPDATA})
    file(GLOB _blitz_ort_candidates "$ENV{LOCALAPPDATA}/Blitz/sdk/onnxruntime/onnxruntime-*")
    list(SORT _blitz_ort_candidates ORDER DESCENDING)
    if(_blitz_ort_candidates)
        list(GET _blitz_ort_candidates 0 _blitz_ort_first)
        if(EXISTS "${_blitz_ort_first}/include/onnxruntime_cxx_api.h")
            set(BLITZ_ONNXRUNTIME_DIR "${_blitz_ort_first}")
            message(STATUS "Found ONNX Runtime C++ SDK: ${BLITZ_ONNXRUNTIME_DIR}")
        endif()
    endif()
endif()

add_subdirectory(src/core)
add_subdirectory(src/inference)
add_subdirectory(src/reconstruction)
add_subdirectory(src/capture)
add_subdirectory(src/scene)
add_subdirectory(src/render)
add_subdirectory(src/cuda)
add_subdirectory(src/effects)

add_library(blitz_engine STATIC
    src/training/schedule.cpp
    src/training/validity.cpp
    src/training/sensitivity.cpp
    src/training/spectrum.cpp
    src/training/spectral_ramp.cpp
    src/training/session.cpp
    src/training/target_cache.cpp
    src/training/depth_target.cpp
    src/training/spawning.cpp
    src/training/adam_pages.cpp
    src/training/gaussian_pages.cpp
    src/reconstruction/seed_initialization.cpp
    src/training/ppisp_training.cpp
)
target_compile_features(blitz_engine PUBLIC cxx_std_17)
target_link_libraries(blitz_engine PUBLIC blitz_capture blitz_scene blitz_render_support blitz_cuda)

add_library(blitz_depth_verify SHARED src/cuda/depth_verify.cu)
target_include_directories(blitz_depth_verify PRIVATE src)
target_compile_features(blitz_depth_verify PRIVATE cuda_std_17)
target_link_libraries(blitz_depth_verify PRIVATE CUDA::cudart_static)

add_library(blitz_colmap_warp SHARED src/capture/colmap_warp.cpp)
target_compile_features(blitz_colmap_warp PRIVATE cxx_std_17)
install(TARGETS blitz_colmap_warp RUNTIME DESTINATION engine LIBRARY DESTINATION engine)

add_library(blitz_ufm_refine SHARED src/reconstruction/geometry/ufm_refine.cu)
target_compile_features(blitz_ufm_refine PRIVATE cuda_std_17)
target_link_libraries(blitz_ufm_refine PRIVATE CUDA::cudart_static)
install(TARGETS blitz_ufm_refine RUNTIME DESTINATION engine LIBRARY DESTINATION engine)

add_library(blitz_knn SHARED src/reconstruction/knn_cuda.cu)
target_compile_features(blitz_knn PRIVATE cuda_std_17)
target_link_libraries(blitz_knn PRIVATE CUDA::cudart_static)
install(TARGETS blitz_knn RUNTIME DESTINATION engine LIBRARY DESTINATION engine)

add_library(blitz_subframe SHARED src/reconstruction/geometry/subframe_6dof.cu
                             src/reconstruction/cross_view.cu src/reconstruction/subframe_colors.cpp)
target_include_directories(blitz_subframe PRIVATE src)
target_compile_features(blitz_subframe PRIVATE cxx_std_17 cuda_std_17)
target_link_libraries(blitz_subframe PRIVATE CUDA::cudart_static blitz_reconstruction_support)
set_target_properties(blitz_depth_verify blitz_colmap_warp blitz_ufm_refine blitz_knn blitz_subframe
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/engine")
install(TARGETS blitz_subframe RUNTIME DESTINATION engine LIBRARY DESTINATION engine)

add_executable(blitz src/cli/main.cpp src/cli/edit_commands.cpp)

file(GLOB BLITZ_ONNX_SKELETONS "${CMAKE_SOURCE_DIR}/src/inference/graphs/*.skel.onnx")
foreach(SKEL_FILE IN LISTS BLITZ_ONNX_SKELETONS)
    get_filename_component(SKEL_NAME "${SKEL_FILE}" NAME)
    configure_file("${SKEL_FILE}" "${CMAKE_BINARY_DIR}/engine/graphs/${SKEL_NAME}" COPYONLY)
    install(FILES "${SKEL_FILE}" DESTINATION engine/graphs)
endforeach()
target_include_directories(blitz PRIVATE src)
set_target_properties(blitz PROPERTIES OUTPUT_NAME blitz-cli RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/engine")
add_dependencies(blitz blitz_colmap_warp blitz_depth_verify blitz_subframe blitz_ufm_refine blitz_knn)
target_link_libraries(blitz PRIVATE blitz_engine blitz_effects blitz_scene blitz_capture blitz_inference blitz_render_support)
set(BLITZ_ENGINE_PYTHON_FILES
    src/capture/remove_background.py
    src/reconstruction/dense.py
    src/reconstruction/cloud_filters.py
    src/reconstruction/dense_archive.py
    src/reconstruction/dense_matchers.py
    src/reconstruction/depth_normals.py
    src/reconstruction/depth_output.py
    src/reconstruction/depth_reconstruction.py
    src/reconstruction/depth_seeds.py
    src/reconstruction/loma_pose.py
    src/reconstruction/camera_metadata.py
    src/reconstruction/subframe.py
    src/reconstruction/subframe_seeds.py
    src/reconstruction/camera_colors.py
    src/reconstruction/pair_graph.py
    src/reconstruction/trajectory_init.py
    src/reconstruction/trajectory_store.py
    src/reconstruction/occupancy_visibility.py
    src/reconstruction/spatial_scales.py
    src/reconstruction/screen_merge.py
    src/reconstruction/knn_correction.py
    src/reconstruction/static_merge.py
    src/reconstruction/stationary_backbone.py
    src/reconstruction/stage_preview.py
    src/reconstruction/ufm_refine.py
    src/reconstruction/ufm_trt.py
    src/reconstruction/roma_trt.py
    src/reconstruction/trt_engine.py
    src/reconstruction/ufm_weights.py
    src/reconstruction/geometry/knn_after.py
    src/reconstruction/geometry/ufm_graph.py
)
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/engine")
foreach(_blitz_python_file IN LISTS BLITZ_ENGINE_PYTHON_FILES)
    get_filename_component(_blitz_python_name "${_blitz_python_file}" NAME)
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/${_blitz_python_file}"
                   "${CMAKE_BINARY_DIR}/engine/${_blitz_python_name}" COPYONLY)
endforeach()
install(TARGETS blitz blitz_depth_verify RUNTIME DESTINATION engine LIBRARY DESTINATION engine)
install(FILES src/core/vendor/pocketfft/LICENSE.md DESTINATION licenses RENAME PocketFFT-BSD-3-Clause.txt)
install(FILES src/cuda/vendor/ppisp/LICENSE DESTINATION licenses RENAME PPISP-Apache-2.0.txt)
install(FILES src/effects/lens_optics/NOTICE.md DESTINATION licenses RENAME Lens-Optics-NOTICE.md)
install(FILES ${BLITZ_ENGINE_PYTHON_FILES} DESTINATION engine)
set(loma_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/reconstruction/vendor/loma")
file(GLOB_RECURSE loma_files CONFIGURE_DEPENDS RELATIVE "${loma_dir}"
    "${loma_dir}/*.py" "${loma_dir}/LICENSE*" "${loma_dir}/SOURCE.txt")
foreach(file IN LISTS loma_files)
    configure_file("${loma_dir}/${file}" "${CMAKE_BINARY_DIR}/engine/loma/${file}" COPYONLY)
endforeach()
install(DIRECTORY "${loma_dir}" DESTINATION engine FILES_MATCHING
    PATTERN "*.py" PATTERN "LICENSE*" PATTERN "SOURCE.txt" PATTERN "__pycache__" EXCLUDE)
install(FILES "${loma_dir}/LICENSE" DESTINATION licenses RENAME LoMa-MIT.txt)
install(FILES "${loma_dir}/LICENSE-LightGlue" DESTINATION licenses RENAME LightGlue-Apache-2.0.txt)
install(FILES LICENSE README.md THIRD_PARTY_NOTICES.md requirements-reconstruction.txt tools/download_models.py docs/MODELS.md DESTINATION .)
if(BLITZ_ONNXRUNTIME_DIR AND EXISTS "${BLITZ_ONNXRUNTIME_DIR}/lib/onnxruntime.dll")
    file(GLOB _blitz_ort_dlls "${BLITZ_ONNXRUNTIME_DIR}/lib/*.dll")
    foreach(_ort_dll IN LISTS _blitz_ort_dlls)
        get_filename_component(_ort_name "${_ort_dll}" NAME)
        configure_file("${_ort_dll}" "${CMAKE_BINARY_DIR}/engine/${_ort_name}" COPYONLY)
        if(BUILD_TESTING)
            file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
            configure_file("${_ort_dll}" "${CMAKE_BINARY_DIR}/tests/${_ort_name}" COPYONLY)
        endif()
    endforeach()
    install(FILES ${_blitz_ort_dlls} DESTINATION engine)
    foreach(_cuda_dll cudart64_12.dll cublas64_12.dll cublasLt64_12.dll)
        if(EXISTS "${CUDAToolkit_BIN_DIR}/${_cuda_dll}")
            configure_file("${CUDAToolkit_BIN_DIR}/${_cuda_dll}" "${CMAKE_BINARY_DIR}/engine/${_cuda_dll}" COPYONLY)
            if(BUILD_TESTING)
                configure_file("${CUDAToolkit_BIN_DIR}/${_cuda_dll}" "${CMAKE_BINARY_DIR}/tests/${_cuda_dll}" COPYONLY)
            endif()
            install(FILES "${CUDAToolkit_BIN_DIR}/${_cuda_dll}" DESTINATION engine)
        endif()
    endforeach()
    if(EXISTS "${BLITZ_ONNXRUNTIME_DIR}/LICENSE")
        install(FILES "${BLITZ_ONNXRUNTIME_DIR}/LICENSE" DESTINATION licenses RENAME ONNXRuntime-MIT.txt)
    endif()
endif()
set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ".")
include(InstallRequiredSystemLibraries)


if(BUILD_TESTING)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
    add_executable(blitz_engine_tests tests/training.cpp)
    target_link_libraries(blitz_engine_tests PRIVATE blitz_engine)
    add_test(NAME training_core COMMAND blitz_engine_tests)
    add_executable(blitz_raster_tests tests/raster.cu)
    target_link_libraries(blitz_raster_tests PRIVATE blitz_cuda)
    add_test(NAME raster_gradients COMMAND blitz_raster_tests)
    add_executable(blitz_mf_media_tests tests/mf_media_test.cpp)
    target_include_directories(blitz_mf_media_tests PRIVATE src)
    target_link_libraries(blitz_mf_media_tests PRIVATE blitz_capture)
    add_test(NAME native_mf_media COMMAND blitz_mf_media_tests)
    add_executable(blitz_ort_tests tests/ort_session_test.cpp)
    target_include_directories(blitz_ort_tests PRIVATE src)
    target_link_libraries(blitz_ort_tests PRIVATE blitz_inference)
    add_test(NAME native_ort_inference COMMAND blitz_ort_tests)
    set_tests_properties(native_ort_inference PROPERTIES SKIP_RETURN_CODE 77)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME repository_privacy
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/repository_privacy.py")
        add_test(NAME defaults_sync
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/defaults_sync.py")
        add_test(NAME checkpoint_recovery
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/checkpoint.py" $<TARGET_FILE:blitz>)
        add_test(NAME automatic_camera_color
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/color_auto.py" $<TARGET_FILE:blitz>)
        set_tests_properties(automatic_camera_color PROPERTIES TIMEOUT 90)
        add_test(NAME gaussian_offload
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/gaussian_offload.py" $<TARGET_FILE:blitz>)
        set_tests_properties(gaussian_offload PROPERTIES TIMEOUT 90)
        add_test(NAME ellipsoid_training
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ellipsoid_training.py" $<TARGET_FILE:blitz>)
        set_tests_properties(ellipsoid_training PROPERTIES TIMEOUT 120)
        set_tests_properties(checkpoint_recovery PROPERTIES TIMEOUT 90)
        add_test(NAME ufm_native_refinement
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ufm_refine.py" $<TARGET_FILE:blitz_ufm_refine>)
        set_tests_properties(ufm_native_refinement PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME ufm_checkpoint_load
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/ufm_weights.py" $<TARGET_FILE:blitz>)
        set_tests_properties(ufm_checkpoint_load PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME saved_cloud_filters
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/cloud_filters.py" $<TARGET_FILE:blitz_subframe>)
        set_tests_properties(saved_cloud_filters PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
        add_test(NAME subframe_triangulation
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/subframe.py" $<TARGET_FILE:blitz_subframe>)
        set_tests_properties(subframe_triangulation PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME depth_seed_import
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/depth_seeds.py" $<TARGET_FILE:blitz>)
        set_tests_properties(depth_seed_import PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME prepared_video_resolution
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/prepare_media.py" $<TARGET_FILE:blitz>)
        set_tests_properties(prepared_video_resolution PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
        add_test(NAME visual_media_sync
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/visual_sync.py" $<TARGET_FILE:blitz>)
        add_test(NAME video_audio
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/video_audio.py" $<TARGET_FILE:blitz>)
        add_test(NAME interactive_scene_render
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/interactive_render.py" $<TARGET_FILE:blitz> $<TARGET_FILE:blitz_render_session_tests>)
        set_tests_properties(interactive_scene_render PROPERTIES TIMEOUT 90)
        set_tests_properties(visual_media_sync PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
        add_test(NAME benchmark_capture_clock
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark_capture_clock.py")
        set_tests_properties(benchmark_capture_clock PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME camera_metadata
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/camera_metadata_test.py" "${CMAKE_CURRENT_SOURCE_DIR}/src/reconstruction")
        set_tests_properties(camera_metadata PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME loma_database
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/loma_database.py" $<TARGET_FILE:blitz>)
        set_tests_properties(loma_database PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME colmap_photo_import
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/import_colmap.py" $<TARGET_FILE:blitz>)
        set_tests_properties(colmap_photo_import PROPERTIES TIMEOUT 90)
        add_test(NAME colmap_cached_warp
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/colmap_warp.py" $<TARGET_FILE:blitz_colmap_warp>)
        set_tests_properties(colmap_cached_warp PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME sparse_seed_preview
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/seed_preview.py" $<TARGET_FILE:blitz>)
        set_tests_properties(sparse_seed_preview PROPERTIES TIMEOUT 90)
        add_test(NAME spatial_partition
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/partition.py" $<TARGET_FILE:blitz>)
        set_tests_properties(spatial_partition PROPERTIES TIMEOUT 90)
        add_test(NAME camera_frame_folders
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/frame_folders.py" $<TARGET_FILE:blitz>)
        set_tests_properties(camera_frame_folders PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
        add_test(NAME effects_edit_pipeline
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/effects_edit.py" $<TARGET_FILE:blitz>)
        set_tests_properties(effects_edit_pipeline PROPERTIES TIMEOUT 180)
        add_executable(blitz_timeline_tests tests/timeline_model.cpp)
        target_include_directories(blitz_timeline_tests PRIVATE src)
        target_link_libraries(blitz_timeline_tests PRIVATE blitz_effects_model)
        add_test(NAME effects_timeline_model COMMAND blitz_timeline_tests)
    endif()
endif()
unset(CMAKE_RUNTIME_OUTPUT_DIRECTORY)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/runners/optimizer_probe.cpp")
    add_executable(blitz_optimizer_probe EXCLUDE_FROM_ALL benchmarks/runners/optimizer_probe.cpp)
    target_link_libraries(blitz_optimizer_probe PRIVATE blitz_engine)
endif()

option(BLITZ_DESKTOP "Build the Dear ImGui desktop application" ${WIN32})
if(BLITZ_DESKTOP)
    add_subdirectory(src/desktop)
    add_dependencies(blitz_desktop blitz)
endif()
