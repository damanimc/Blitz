add_library(blitz_inference STATIC
    ort_session.cpp
    pt_reader.cpp
    onnx_pt_loader.cpp
)
target_compile_features(blitz_inference PUBLIC cxx_std_17)
target_include_directories(blitz_inference PUBLIC "${CMAKE_SOURCE_DIR}/src")

if(BLITZ_ONNXRUNTIME_DIR AND EXISTS "${BLITZ_ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
    target_compile_definitions(blitz_inference PUBLIC BLITZ_HAS_ONNXRUNTIME=1)
    target_include_directories(blitz_inference PUBLIC "${BLITZ_ONNXRUNTIME_DIR}/include")
    target_link_libraries(blitz_inference PUBLIC "${BLITZ_ONNXRUNTIME_DIR}/lib/onnxruntime.lib")
endif()
