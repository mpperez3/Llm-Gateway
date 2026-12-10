# zstdConfigVersion.cmake — sin esto, find_package(zstd 1.4 CONFIG) responde "version: unknown".
# Equivale a lo que genera write_basic_package_version_file, escrito a mano porque el
# Makefile de zstd no instala configuración de CMake.
set(PACKAGE_VERSION "1.5.6")

if(PACKAGE_VERSION VERSION_LESS PACKAGE_FIND_VERSION)
  set(PACKAGE_VERSION_COMPATIBLE FALSE)
else()
  set(PACKAGE_VERSION_COMPATIBLE TRUE)
  if(PACKAGE_FIND_VERSION STREQUAL PACKAGE_VERSION)
    set(PACKAGE_VERSION_EXACT TRUE)
  endif()
endif()
