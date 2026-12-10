# zstdConfig.cmake — mínimo para encontrar el zstd construido a mano en $HOME/tools.
# El Makefile de zstd no instala configuración de CMake, así que la escribimos aquí:
# declara la versión y el target que el proyecto espera (zstd::libzstd_static).
set(ZSTD_VERSION "1.5.6")
set(zstd_VERSION "1.5.6")
set(ZSTD_PREFIX "${CMAKE_CURRENT_LIST_DIR}/../../..")

if(NOT TARGET zstd::libzstd_static)
  add_library(zstd::libzstd_static STATIC IMPORTED)
  set_target_properties(zstd::libzstd_static PROPERTIES
    IMPORTED_LOCATION "${ZSTD_PREFIX}/lib/libzstd.a"
    INTERFACE_INCLUDE_DIRECTORIES "${ZSTD_PREFIX}/include")
endif()

if(NOT TARGET zstd::libzstd_shared)
  add_library(zstd::libzstd_shared SHARED IMPORTED)
  set_target_properties(zstd::libzstd_shared PROPERTIES
    IMPORTED_LOCATION "${ZSTD_PREFIX}/lib/libzstd.so"
    INTERFACE_INCLUDE_DIRECTORIES "${ZSTD_PREFIX}/include")
endif()
