# Builds the 4 C++ tools used by src/core/cpp_tools.py into src/core/Cpp_Executables/.
#
# Dependencies (vcpkg, x64-windows): cgal 5.6.1, libigl 2.5.0 with the [cgal] feature, eigen3, gmp, mpfr.
#   (hole_filling_example_LCC.cpp needs CGAL >= 5.6: it passes output iterators as named parameters.)
#
# Build (from src/cpp):
#   cmake -B build -DCMAKE_TOOLCHAIN_FILE=C:/dev-GSK/vcpkg/scripts/buildsystems/vcpkg.cmake
#   cmake --build build --config Release
#
# vcpkg's toolchain copies the needed DLLs (gmp, mpfr, ...) next to each .exe.

cmake_minimum_required(VERSION 3.20)
project(ddp_cpp_tools CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Eigen first, in CONFIG mode: it defines the Eigen3::Eigen target libigl links against.
# (Found after CGAL, CGAL's own FindEigen3 module would be used instead and that target would be missing.)
find_package(Eigen3 3.3 CONFIG REQUIRED)
find_package(CGAL REQUIRED)
find_package(libigl CONFIG REQUIRED)
include(CGAL_Eigen3_support)   # defines CGAL::Eigen3_support (jet fitting / hole fairing need Eigen)

# Put all executables (and their DLLs) directly in src/core/Cpp_Executables, for every configuration.
set(EXE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../core/Cpp_Executables)
foreach(cfg "" _RELEASE _DEBUG _RELWITHDEBINFO _MINSIZEREL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY${cfg} ${EXE_DIR})
endforeach()

if(MSVC)
  add_compile_options(/bigobj)   # CGAL templates exceed the default object-file section limit
endif()

# 1. Per-patch meshing: Advancing Front + Scale-Space reconstruction (reads/writes PLY with happly.h)
add_executable(open_surface_reconstruction open_surface_reconstruction.cpp)
target_link_libraries(open_surface_reconstruction PRIVATE CGAL::CGAL CGAL::Eigen3_support)

# 2. Hole filling: triangulate + refine + fair every hole (OFF in, holes-filled.off out)
add_executable(hole_filling_example_LCC hole_filling_example_LCC.cpp)
target_link_libraries(hole_filling_example_LCC PRIVATE CGAL::CGAL CGAL::Eigen3_support)

# 3. Self-intersection test (OFF in; exit code 0 = no self-intersections, 1 = self-intersections)
add_executable(self_intersections_example self_intersections_example.cpp)
target_link_libraries(self_intersections_example PRIVATE CGAL::CGAL)

# 4. Boolean union with libigl's CGAL backend (two OFF in, union_output.off out)
add_executable(611_Union 611_Union.cpp)
target_link_libraries(611_Union PRIVATE igl_copyleft::igl_copyleft_cgal)
