# Keep the work counters independent of the selected raw kernel.
execute_process(COMMAND "${BENCH}" --replay "${PROFILE}" --experts-per-layer 2 --steps 2
                --threads 2 --check --recode none
                --abba "rows_few=1,rows_wide=1,iq2_fast=1;rows_few=0,rows_wide=0,iq2_fast=1"
                RESULT_VARIABLE rc OUTPUT_VARIABLE o ERROR_VARIABLE e)
if(NOT rc EQUAL 0 OR NOT o MATCHES "check: ALL OK" OR
   NOT o MATCHES "jobs arm A: lut=0 iq2_fast=0 iq2_fast2=0 [^\n]*few_dn=[1-9]" OR
   NOT o MATCHES "jobs arm B: lut=0 iq2_fast=[1-9][^\n]*few_dn=0")
  message(FATAL_ERROR "Unexpected down dispatch or failed parity check (${rc}): ${o}${e}")
endif()

# The CI profile uses IQ1_S gate/up and the three IQ2 types for down.
set(bytes_19 50)
set(bytes_16 66)
set(bytes_17 74)
set(bytes_22 82)
if(NOT o MATCHES "([0-9]+) entries, ([0-9]+) tokens, sequence hash")
  message(FATAL_ERROR "Missing profile dimensions")
endif()
math(EXPR blocks "${CMAKE_MATCH_1} * 3 * 5120 * 2304 / 256")
math(EXPR dots "${CMAKE_MATCH_2} * 3 * 5120 * 2304 / 256")
foreach(arm A B)
  set(n 0)
  set(weighted 0)
  string(REGEX MATCHALL "work arm ${arm}: [^\n]+" rows "${o}")
  foreach(row IN LISTS rows)
    if(NOT row MATCHES "type=([0-9]+) kind=0 nt=([0-9]+) blocks=([0-9]+) weight_bytes=([0-9]+)")
      message(FATAL_ERROR "Bad work counter: ${row}")
    endif()
    math(EXPR expected "${CMAKE_MATCH_3} * ${bytes_${CMAKE_MATCH_1}}")
    if(NOT expected EQUAL CMAKE_MATCH_4)
      message(FATAL_ERROR "Bad byte count: ${row}")
    endif()
    math(EXPR n "${n} + ${CMAKE_MATCH_3}")
    math(EXPR weighted "${weighted} + ${CMAKE_MATCH_2} * ${CMAKE_MATCH_3}")
  endforeach()
  if(NOT n EQUAL blocks OR NOT weighted EQUAL dots)
    message(FATAL_ERROR "Bad block totals for arm ${arm}: ${n}/${blocks}, ${weighted}/${dots}")
  endif()
endforeach()
