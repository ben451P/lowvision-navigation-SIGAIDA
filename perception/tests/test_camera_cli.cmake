# Argument checks must finish before opening a camera or creating a window.
function(check_cli expected_status expected_message)
    execute_process(COMMAND "${PREVIEW}" ${ARGN}
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
    if(NOT "${status}" STREQUAL "${expected_status}")
        message(FATAL_ERROR "Arguments '${ARGN}': expected ${expected_status}, got ${status}\n${output}${error}")
    endif()
    if(NOT "${output}${error}" MATCHES "${expected_message}")
        message(FATAL_ERROR "Arguments '${ARGN}': missing diagnostic '${expected_message}'\n${output}${error}")
    endif()
endfunction()

check_cli(0 "Usage:" --help)
check_cli(1 "Usage:")
check_cli(1 "Usage:" --unknown)
check_cli(1 "Usage:" --preview 0 extra)
foreach(index IN ITEMS -1 abc 1x 2147483648 "")
    # Quote explicitly so the empty argument reaches the executable.
    execute_process(COMMAND "${PREVIEW}" --preview "${index}"
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
    if(NOT "${status}" STREQUAL "1" OR NOT "${error}" MATCHES "camera index")
        message(FATAL_ERROR "Invalid camera index '${index}': ${status}\n${output}${error}")
    endif()
endforeach()
