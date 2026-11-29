
cmake_minimum_required(VERSION 3.16)

project(SigaidaSpatial LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find SQLite installed through MSYS2
find_package(SQLite3 REQUIRED)

add_executable(sigaida
    main.cpp
    spatial.cpp
    database.cpp
)

target_link_libraries(sigaida
    PRIVATE SQLite::SQLite3
)

target_compile_options(sigaida PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)
