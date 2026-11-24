# katric branch: xxtric's MPI CPU path (xxtric.hpp, class TriangleCounting) as a header-only library for katric's
# competitor adapter. Only that path is built here; the CUDA variants, main.cpp and the Makefiles are upstream's and
# not used (kept unchanged so that rebasing onto upstream stays easy).
cmake_minimum_required(VERSION 3.15)
project(xxtric LANGUAGES CXX)

find_package(MPI REQUIRED)

add_library(xxtric INTERFACE)
add_library(xxtric::xxtric ALIAS xxtric)
target_include_directories(xxtric INTERFACE ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(xxtric INTERFACE MPI::MPI_CXX)
target_compile_features(xxtric INTERFACE cxx_std_20) # as upstream's Makefile
