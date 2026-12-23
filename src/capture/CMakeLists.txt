add_library(blitz_capture STATIC
    colmap.cpp point_cloud.cpp colmap_binary.cpp timeline.cpp media.cpp mf_media.cpp bootstrap.cpp
    native_sam.cpp native_pose.cpp native_dense.cpp
    frame_folders.cpp frame_discovery.cpp frame_sequence.cpp
    dataset.cpp binary_archive.cpp frame_masks.cpp lens_validity.cpp livewire/livewire.cpp
)
target_link_libraries(blitz_capture PUBLIC blitz_core blitz_reconstruction_support blitz_inference ole32 windowscodecs cabinet mfplat mfreadwrite mfuuid propsys winhttp)
