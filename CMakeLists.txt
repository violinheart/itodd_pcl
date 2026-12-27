cmake_minimum_required(VERSION 3.16)
project(itodd_pcl CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(PCL REQUIRED COMPONENTS common io filters segmentation features registration)
find_package(nlohmann_json REQUIRED)

include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

# ITODD 数据加载模块（可复用）
add_library(itodd_loader src/itodd_loader.cpp)
target_include_directories(itodd_loader PUBLIC include)
target_link_libraries(itodd_loader PUBLIC ${PCL_LIBRARIES} tiff nlohmann_json::nlohmann_json)

# 流水线 demo
add_executable(pipeline_demo src/pipeline_demo.cpp)
target_link_libraries(pipeline_demo PRIVATE itodd_loader)

# 法向平面分割 demo
add_executable(plane_segment src/plane_segment.cpp)
target_link_libraries(plane_segment PRIVATE itodd_loader)

# 顺序 RANSAC 平面抠取 demo
add_executable(ransac_planes src/ransac_planes.cpp)
target_link_libraries(ransac_planes PRIVATE itodd_loader)

# 全分辨率 RANSAC + 深度图掩码输出
add_executable(ransac_mask src/ransac_mask.cpp)
target_link_libraries(ransac_mask PRIVATE itodd_loader)

# ICP 精修 + ADD 评测
add_executable(icp_refine src/icp_refine.cpp)
target_link_libraries(icp_refine PRIVATE itodd_loader)

# ---- 单元测试 (gtest + ctest) ----
# 测试全部用合成 fixture, 不依赖 ITODD 数据集
option(ITODD_BUILD_TESTS "Build unit tests" ON)
if(ITODD_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(test_itodd_loader tests/test_itodd_loader.cpp)
  target_link_libraries(test_itodd_loader PRIVATE itodd_loader
                        GTest::gtest GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(test_itodd_loader)
endif()
