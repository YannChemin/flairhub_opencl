# libflairhubcl: FLAIR-HUB land-cover inference with OpenCL, the flairhubcl
# command and the flairhubcl Python module.
# SPDX-License-Identifier: Unlicense
cmake_minimum_required(VERSION 3.16)
project(flairhubcl VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(SOVERSION 0)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(OpenCL REQUIRED)
find_package(GDAL REQUIRED)
find_package(CURL REQUIRED)
find_package(Threads REQUIRED)
option(FLAIRHUBCL_BUILD_TESTS "Build the C API test program" ON)
option(FLAIRHUBCL_PYTHON "Install the flairhubcl Python module" ON)
set(FLAIRHUBCL_PYTHON_DIR "lib/python3/dist-packages" CACHE STRING
    "Python module folder, relative to the install prefix")

add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
  COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cl
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
  DEPENDS src/kernels.cl cmake/embed_kernels.cmake
  COMMENT "Embedding OpenCL kernels")

add_library(flairhubcl SHARED
  src/api.c src/config.c src/download.c src/json.c src/model.c src/models.c
  src/ocl_backend.c src/progress.c src/safetensors.c src/selftest.c
  src/sha256.c src/util.c src/yamlcfg.c src/zonal.c
  ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
target_include_directories(flairhubcl
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(flairhubcl PRIVATE _GNU_SOURCE FLAIRHUBCL_BUILDING
  FHCL_SELFTEST_DIR="${CMAKE_INSTALL_FULL_DATADIR}/flairhubcl/selftest")
target_compile_options(flairhubcl PRIVATE -Wall -Wextra -Wno-unused-parameter
                       -Wno-sign-compare -Wno-overlength-strings
                       -Wno-format-truncation)
target_link_libraries(flairhubcl PRIVATE OpenCL::OpenCL GDAL::GDAL
                      CURL::libcurl Threads::Threads m)
set_target_properties(flairhubcl PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${SOVERSION}
  C_VISIBILITY_PRESET hidden)

add_executable(flairhubcl-cli cli/flairhubcl.c)
target_link_libraries(flairhubcl-cli PRIVATE flairhubcl)
target_compile_definitions(flairhubcl-cli PRIVATE _GNU_SOURCE)
target_compile_options(flairhubcl-cli PRIVATE -Wall -Wextra
                       -Wno-unused-parameter -Wno-format-truncation)
set_target_properties(flairhubcl-cli PROPERTIES OUTPUT_NAME flairhubcl)

if(FLAIRHUBCL_BUILD_TESTS)
  add_executable(test_api tests/test_api.c)
  target_link_libraries(test_api PRIVATE flairhubcl GDAL::GDAL)
  target_compile_definitions(test_api PRIVATE _GNU_SOURCE)
endif()

configure_file(flairhubcl.pc.in flairhubcl.pc @ONLY)

install(TARGETS flairhubcl EXPORT flairhubclTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS flairhubcl-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(CODE "execute_process(COMMAND ${CMAKE_COMMAND} -E create_symlink
  flairhubcl \"\$ENV{DESTDIR}${CMAKE_INSTALL_FULL_BINDIR}/flairhub_opencl\")")
install(FILES include/flairhubcl.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/flairhubcl.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
install(EXPORT flairhubclTargets NAMESPACE flairhubcl::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/flairhubcl)
configure_package_config_file(cmake/flairhubclConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/flairhubclConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/flairhubcl)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/flairhubclConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/flairhubclConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/flairhubclConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/flairhubcl)
install(FILES doc/flairhubcl.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1
        OPTIONAL)
install(FILES doc/libflairhubcl.3 DESTINATION ${CMAKE_INSTALL_MANDIR}/man3
        OPTIONAL)
install(DIRECTORY tests/golden/ DESTINATION ${CMAKE_INSTALL_DATADIR}/flairhubcl/selftest
        FILES_MATCHING PATTERN "*.safetensors")
if(FLAIRHUBCL_PYTHON)
  install(DIRECTORY python/flairhubcl DESTINATION ${FLAIRHUBCL_PYTHON_DIR}
          FILES_MATCHING PATTERN "*.py")
endif()
