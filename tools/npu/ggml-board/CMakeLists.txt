# Envoltorio para compilar ggml en la placa con las mismas opciones que el CMakeLists.txt principal.
# Hace falta porque vendor/ggml sólo se configura como proyecto independiente si es la raíz, y entonces exige tests/ y examples/.
cmake_minimum_required(VERSION 3.14)
project(limellm-ggml C CXX)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ARM_ARCH armv8-a CACHE STRING "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../vendor/ggml ggml)
