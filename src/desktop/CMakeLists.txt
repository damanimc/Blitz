if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(BlitzDesktop LANGUAGES CXX)
    add_subdirectory(../core core)
    add_subdirectory(../capture capture)
    add_subdirectory(../effects effects)
endif()

enable_language(RC)

set(imgui_dir "${CMAKE_CURRENT_SOURCE_DIR}/vendor/imgui")
set_property(SOURCE resources.rc APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/assets/blitz.ico")
add_executable(blitz_desktop WIN32 main.cpp theme.cpp resources.rc recent_projects.cpp training_output.cpp workspace.cpp workspace_photos.cpp workspace_videos.cpp workspace_sync.cpp workspace_partitions.cpp workspace_path.cpp workspace_edit.cpp ../render/path.cpp mask_editor.cpp frustum_overlay.cpp gpu_point_viewer.cpp ../render/cameras.cpp process.cpp clip_stream.cpp render_session.cpp audio_player.cpp preview.cpp
    "${imgui_dir}/misc/cpp/imgui_stdlib.cpp"
    "${imgui_dir}/imgui.cpp"
    "${imgui_dir}/imgui_draw.cpp"
    "${imgui_dir}/imgui_tables.cpp"
    "${imgui_dir}/imgui_widgets.cpp"
    "${imgui_dir}/backends/imgui_impl_win32.cpp"
    "${imgui_dir}/backends/imgui_impl_dx11.cpp")
target_compile_features(blitz_desktop PRIVATE cxx_std_17)
target_compile_definitions(blitz_desktop PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(blitz_desktop PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/.." "${imgui_dir}" "${imgui_dir}/backends" "${imgui_dir}/misc/cpp")
target_link_libraries(blitz_desktop PRIVATE d3d11 dxgi d3dcompiler dwmapi ole32 shell32 uuid windowscodecs xaudio2 blitz_capture blitz_effects_model)
set_target_properties(blitz_desktop PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set_target_properties(blitz_desktop PROPERTIES OUTPUT_NAME blitz)
install(TARGETS blitz_desktop RUNTIME DESTINATION .)
install(FILES "${imgui_dir}/LICENSE.txt" DESTINATION licenses RENAME Dear-ImGui.txt)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/assets/OFL-Inter.txt" DESTINATION licenses)
if(BUILD_TESTING AND NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
    add_executable(blitz_frustum_tests "${PROJECT_SOURCE_DIR}/tests/frustum_overlay.cpp" frustum_overlay.cpp)
    target_compile_features(blitz_frustum_tests PRIVATE cxx_std_17)
    target_include_directories(blitz_frustum_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    add_test(NAME desktop_scene_frustums COMMAND blitz_frustum_tests)
    add_executable(blitz_audio_player_tests "${PROJECT_SOURCE_DIR}/tests/audio_player.cpp" audio_player.cpp)
    target_compile_features(blitz_audio_player_tests PRIVATE cxx_std_17)
    target_include_directories(blitz_audio_player_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(blitz_audio_player_tests PRIVATE xaudio2 ole32)
    add_test(NAME desktop_audio_player COMMAND blitz_audio_player_tests)
    add_executable(blitz_render_session_tests "${PROJECT_SOURCE_DIR}/tests/render_session.cpp" render_session.cpp)
    target_compile_features(blitz_render_session_tests PRIVATE cxx_std_17)
    target_include_directories(blitz_render_session_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    add_executable(blitz_desktop_point_tests "${PROJECT_SOURCE_DIR}/tests/point_preview.cpp"
        gpu_point_viewer.cpp frustum_overlay.cpp "${PROJECT_SOURCE_DIR}/src/capture/binary_archive.cpp"
        "${imgui_dir}/imgui.cpp" "${imgui_dir}/imgui_draw.cpp"
        "${imgui_dir}/imgui_tables.cpp" "${imgui_dir}/imgui_widgets.cpp")
    target_compile_definitions(blitz_desktop_point_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_features(blitz_desktop_point_tests PRIVATE cxx_std_17)
    target_include_directories(blitz_desktop_point_tests PRIVATE "${PROJECT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}" "${imgui_dir}")
    target_link_libraries(blitz_desktop_point_tests PRIVATE d3d11 d3dcompiler cabinet blitz_render_support)
    add_test(NAME desktop_point_preview COMMAND blitz_desktop_point_tests)
    add_executable(blitz_desktop_dense_tests "${PROJECT_SOURCE_DIR}/tests/desktop_dense.cpp")
    target_compile_features(blitz_desktop_dense_tests PRIVATE cxx_std_17)
    target_include_directories(blitz_desktop_dense_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME desktop_dense_settings COMMAND blitz_desktop_dense_tests)
    add_executable(blitz_desktop_spawning_tests "${PROJECT_SOURCE_DIR}/tests/desktop_spawning.cpp")
    target_compile_features(blitz_desktop_spawning_tests PRIVATE cxx_std_17)
    add_test(NAME desktop_spawning_settings COMMAND blitz_desktop_spawning_tests)
endif()
