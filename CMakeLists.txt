cmake_minimum_required(VERSION 3.18)

project(s_step_sgd LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(s_step_sgd
    s_step_sgd.cpp
    dataset_loader.cpp
    prefetch.cpp
    s_step_sgd.cu
    feature_sampling.cu
)

target_include_directories(s_step_sgd PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

find_package(CUDAToolkit REQUIRED)

target_link_libraries(s_step_sgd PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::curand
    CUDA::cusolver
    CUDA::nvtx3
)

# Compare sampled recurrence quantities with an unsampled full-Gram reference.
add_executable(approximation_error_diagnostic
    tests/approximation_error_diagnostic.cpp
    dataset_loader.cpp
    feature_sampling.cu
    s_step_sgd.cu
)
target_include_directories(approximation_error_diagnostic PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(approximation_error_diagnostic PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::curand
    CUDA::cusolver
)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_fused_gram tests/test_fused_gram.cpp s_step_sgd.cu)
    target_include_directories(test_fused_gram PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_fused_gram PRIVATE CUDA::cudart CUDA::cublas)
    add_test(NAME fused_gram COMMAND test_fused_gram)
    set_tests_properties(fused_gram PROPERTIES SKIP_RETURN_CODE 77)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME training_inputs COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_training_inputs.py $<TARGET_FILE:s_step_sgd>)
        set_tests_properties(training_inputs PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_factored_gram.cu")
    add_executable(test_factored_gram tests/test_factored_gram.cu s_step_sgd.cu)
    target_include_directories(test_factored_gram PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_factored_gram PRIVATE CUDA::cudart CUDA::cublas)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_feature_sampling.cpp")
    add_executable(test_feature_sampling tests/test_feature_sampling.cpp feature_sampling.cu)
    target_include_directories(test_feature_sampling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_feature_sampling PRIVATE CUDA::cudart CUDA::cublas CUDA::curand CUDA::cusolver)
endif()
