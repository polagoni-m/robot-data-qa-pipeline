cmake_minimum_required(VERSION 3.16)
project(rdqa_vfm_detector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

# ONNX Runtime C/C++ API: headers + libonnxruntime.so from the official release package
# (include/ and lib/). Point ONNXRUNTIME_ROOT at it (environment variable or -D).
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime install prefix")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS ${ONNXRUNTIME_ROOT}/include ${ONNXRUNTIME_ROOT}/include/onnxruntime REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib REQUIRED)
get_filename_component(ONNXRUNTIME_LIB_DIR ${ONNXRUNTIME_LIBRARY} DIRECTORY)
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")

add_library(rdqa_vfm_core SHARED src/detector.cpp)
target_include_directories(rdqa_vfm_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_include_directories(rdqa_vfm_core SYSTEM PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(rdqa_vfm_core PUBLIC ${ONNXRUNTIME_LIBRARY} opencv_core opencv_imgproc)
set_target_properties(rdqa_vfm_core PROPERTIES INSTALL_RPATH "${ONNXRUNTIME_LIB_DIR}")

add_executable(detector_node src/detector_node.cpp)
target_link_libraries(detector_node rdqa_vfm_core rclcpp::rclcpp
  ${sensor_msgs_TARGETS} ${vision_msgs_TARGETS})

add_executable(vfm_parity src/parity_tool.cpp)
target_link_libraries(vfm_parity rdqa_vfm_core)

set_target_properties(detector_node vfm_parity PROPERTIES
  INSTALL_RPATH "$ORIGIN/../../lib;${ONNXRUNTIME_LIB_DIR}")

install(TARGETS rdqa_vfm_core LIBRARY DESTINATION lib)
install(TARGETS detector_node vfm_parity RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)
  ament_add_gtest(test_detector test/test_detector.cpp)
  target_link_libraries(test_detector rdqa_vfm_core)
  target_compile_definitions(test_detector PRIVATE
    FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures")
  add_launch_test(test/test_node_launch.py TIMEOUT 120)
endif()

ament_package()
