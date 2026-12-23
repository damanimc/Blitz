# Shared headers and math types used across all native modules.
add_library(blitz_core INTERFACE)
target_include_directories(blitz_core INTERFACE "${CMAKE_CURRENT_LIST_DIR}/..")
target_compile_features(blitz_core INTERFACE cxx_std_17)
