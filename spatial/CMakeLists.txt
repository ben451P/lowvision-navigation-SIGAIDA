
cmake_minimum_required(VERSION 3.16)

project(SigaidaSpatial LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use the platform SQLite library; the bundled amalgamation is preserved as team source.
find_package(SQLite3 REQUIRED)
if(TARGET SQLite3::SQLite3)
    set(SIGAIDA_SQLITE_TARGET SQLite3::SQLite3)
else()
    set(SIGAIDA_SQLITE_TARGET SQLite::SQLite3)
endif()

add_executable(sigaida
    main.cpp
    spatial.cpp
    database.cpp
)

target_link_libraries(sigaida
    PRIVATE ${SIGAIDA_SQLITE_TARGET}
)

target_compile_options(sigaida PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# Native adapter reuses the team's projection and database implementation.
add_library(spatial_companion SHARED spatial.cpp database.cpp companion_bridge.cpp)
target_link_libraries(spatial_companion PRIVATE ${SIGAIDA_SQLITE_TARGET})
target_compile_options(spatial_companion PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_spatial test_spatial.cpp spatial.cpp)
    add_test(NAME spatial_contract COMMAND test_spatial)
endif()
