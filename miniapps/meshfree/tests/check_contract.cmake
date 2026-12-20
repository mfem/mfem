if (NOT DEFINED EXECUTABLE OR NOT DEFINED CASE OR NOT DEFINED EXPECTED)
  message(FATAL_ERROR "EXECUTABLE, CASE, and EXPECTED are required")
endif()

execute_process(
  COMMAND "${EXECUTABLE}" --contract-case "${CASE}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE error
  TIMEOUT 20)

if (NOT "${result}" STREQUAL "86")
  message(FATAL_ERROR
    "${CASE}: expected a contract abort (86), got ${result}\n${output}${error}")
endif()

set(diagnostic "${output}${error}")
string(FIND "${diagnostic}" "Verification failed:" verification)
string(FIND "${diagnostic}" "${EXPECTED}" expected_message)
if (verification EQUAL -1 OR expected_message EQUAL -1)
  message(FATAL_ERROR
    "${CASE}: expected MFEM_VERIFY diagnostic '${EXPECTED}'\n${diagnostic}")
endif()
