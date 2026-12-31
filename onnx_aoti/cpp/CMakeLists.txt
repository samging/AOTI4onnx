# libaoti_ffi: AOTInductor packages on the LibTorch C++ API, behind the C ABI of include/aoti_ffi.h, and the infer example.
# CMAKE_PREFIX_PATH is the libtorch to link: the torch package that compiles the packages. ../build.sh passes it.
cmake_minimum_required(VERSION 3.18)
project(aoti_ffi LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Torch REQUIRED)

add_library(aoti_ffi SHARED src/aoti_ffi.cpp)
target_include_directories(aoti_ffi PUBLIC include)
target_link_libraries(aoti_ffi PRIVATE ${TORCH_LIBRARIES})
# Only the functions of the header are exported
set_target_properties(aoti_ffi PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_executable(infer examples/infer.cpp)
target_link_libraries(infer PRIVATE aoti_ffi)
