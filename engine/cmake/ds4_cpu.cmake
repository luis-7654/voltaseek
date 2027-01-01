# DeepSeek host tests and benchmarks (shared by CUDA, HIP and CPU-only builds).
# DS4_LANE_PARITY's CPU rows: each float operation the one written (the device's _rn intrinsics' roundings), so no
# multiply-add is fused behind the source's back (GCC contracts by default where FMA is on: the AVX2 rows' target)
if(MSVC)
  set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

if(NOT WIN32)   # mmap / mbind (NUMA)
  add_executable(ds4_cpu_bench tests/ds4_cpu_bench.cpp)
  target_link_libraries(ds4_cpu_bench PRIVATE maya_kernels_cpu)
  # the CPU lane's EXL3 experts: flow against steps bit for bit, and their time (no GPU, no model)
  add_executable(ds4_cpu_flow_test tests/ds4_cpu_flow_test.cpp)
  target_link_libraries(ds4_cpu_flow_test PRIVATE maya_kernels_cpu)
endif()
# DS4_CPU_SPLIT_COLS: the CPU lane's EXL3 experts with a small call's pieces cut by columns against the uncut
# schedule, bit for bit - K 2 and 2.5, 1-6 entries of 1-8 tokens, one and two parts, several thread counts, steps
# and flow (synthetic weights, no GPU, no model; the EXL3 CPU kernels are x86 only).  It tests the kernels' tier this
# CPU picks (printed); _avx2 holds an AVX-512 CPU on AVX2 (MAYA_FORCE_AVX2=1; without AVX-512 the same run twice).
# Tier 2 (AVX-512 without VNNI) cannot be forced on a VNNI CPU.
if(MAYA_BUILD_TESTS AND MAYA_CPU_X86 AND NOT WIN32)
  add_executable(ds4_cpu_split_test tests/ds4_cpu_split_test.cpp)
  target_link_libraries(ds4_cpu_split_test PRIVATE maya_kernels_cpu)
  enable_testing()
  add_test(NAME ds4_cpu_split_test COMMAND ds4_cpu_split_test)
  add_test(NAME ds4_cpu_split_test_avx2 COMMAND ds4_cpu_split_test)
  set_tests_properties(ds4_cpu_split_test_avx2 PROPERTIES ENVIRONMENT MAYA_FORCE_AVX2=1)
  set_tests_properties(ds4_cpu_split_test ds4_cpu_split_test_avx2 PROPERTIES TIMEOUT 600)
endif()
# the CPU lane's MXFP4 rows: every tier this CPU runs (and ggml-cpu's dot) at the experts' real size (no GPU)
add_executable(ds4_mx_bench tests/ds4_mx_bench.cpp src/ds4/ds4_gguf_cpu.cpp)
target_link_libraries(ds4_mx_bench PRIVATE maya_kernels_cpu)
add_executable(ds4_mx_ssse3_test tests/ds4_mx_ssse3_test.cpp src/ds4/ds4_gguf_cpu.cpp)
target_link_libraries(ds4_mx_ssse3_test PRIVATE maya_kernels_cpu)
add_executable(ds4_mx_fma_test tests/ds4_mx_fma_test.cpp src/ds4/ds4_gguf_cpu.cpp)
target_link_libraries(ds4_mx_fma_test PRIVATE maya_kernels_cpu)
if(NOT MSVC)
  target_compile_options(ds4_mx_fma_test PRIVATE -ffp-contract=off)
endif()
if(MSVC)
  set_source_files_properties(src/ds4/ds4_gguf_cpu.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(src/ds4/ds4_gguf_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
enable_testing()
add_test(NAME ds4_mx_ssse3 COMMAND ds4_mx_ssse3_test)
set_tests_properties(ds4_mx_ssse3 PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
add_test(NAME ds4_mx_ssse3_fast COMMAND ds4_mx_ssse3_test)
set_tests_properties(ds4_mx_ssse3_fast PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77
                     ENVIRONMENT "DS4_MX_SSSE3=1;DS4_MX_FAST_FMA=1")
foreach(_s 0 1)
  set(_tier scalar)
  if(_s EQUAL 1)
    set(_tier ssse3)
  endif()
  foreach(_f 0 1)
    add_test(NAME ds4_mx_fma_s${_s}_f${_f} COMMAND ds4_mx_fma_test)
    set_tests_properties(ds4_mx_fma_s${_s}_f${_f} PROPERTIES TIMEOUT 180
                         ENVIRONMENT "DS4_MX_TIER=${_tier};DS4_MX_SSSE3=${_s};DS4_MX_FAST_FMA=${_f};DS4_MX_FMA_UNGUARDED=0")
    add_test(NAME ds4_mx_fma_unguarded_s${_s}_f${_f} COMMAND ds4_mx_fma_test --dispatch)
    set_tests_properties(ds4_mx_fma_unguarded_s${_s}_f${_f} PROPERTIES TIMEOUT 30
                         ENVIRONMENT "DS4_MX_TIER=${_tier};DS4_MX_SSSE3=${_s};DS4_MX_FAST_FMA=${_f};DS4_MX_FMA_UNGUARDED=1")
  endforeach()
  add_test(NAME ds4_mx_fma_default_s${_s}
           COMMAND ${CMAKE_COMMAND} -E env --unset=DS4_MX_FAST_FMA
                   DS4_MX_TIER=${_tier} DS4_MX_SSSE3=${_s} DS4_MX_FMA_UNGUARDED=0 $<TARGET_FILE:ds4_mx_fma_test>)
  add_test(NAME ds4_mx_fma_unguarded_default_s${_s}
           COMMAND ${CMAKE_COMMAND} -E env --unset=DS4_MX_FAST_FMA
                   DS4_MX_TIER=${_tier} DS4_MX_SSSE3=${_s} DS4_MX_FMA_UNGUARDED=1 $<TARGET_FILE:ds4_mx_fma_test> --dispatch)
  set_tests_properties(ds4_mx_fma_default_s${_s} ds4_mx_fma_unguarded_default_s${_s} PROPERTIES TIMEOUT 180)
endforeach()
# AVX1 must match std::fma even when unguarded FMA is requested for scalar/SSSE3.
add_test(NAME ds4_mx_fma_avx1 COMMAND ds4_mx_fma_test --require-avx1)
set_tests_properties(ds4_mx_fma_avx1 PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77
                     ENVIRONMENT "DS4_MX_TIER=avx1;DS4_MX_SSSE3=0;DS4_MX_FAST_FMA=1;DS4_MX_FMA_UNGUARDED=1")
add_executable(ds4_mx_ro_test tests/ds4_mx_ro_test.cpp)
if(NOT MSVC)
  target_compile_options(ds4_mx_ro_test PRIVATE -ffp-contract=off)
endif()
add_test(NAME ds4_mx_ro COMMAND ds4_mx_ro_test 4000000)
set_tests_properties(ds4_mx_ro PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
# DS4_LANE_PARITY's CPU rows against the CPU lane's ggml rows, one thread (built by name)
add_executable(ds4_par_bench EXCLUDE_FROM_ALL tests/ds4_par_bench.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq_cpu.cpp
                             src/ds4/ds4_lane_parity.cpp)
target_include_directories(ds4_par_bench PRIVATE third_party/ggml)
target_link_libraries(ds4_par_bench PRIVATE maya_kernels_cpu)
# the CPU lane's time an expert by format, as the PCIe lane's calibration times it (no GPU), and the split it plans
add_executable(ds4_lane_bench tests/ds4_lane_bench.cpp src/ds4/ds4_gguf_cpu.cpp src/ds4/ds4_iq_cpu.cpp)
target_include_directories(ds4_lane_bench PRIVATE third_party/ggml)
target_link_libraries(ds4_lane_bench PRIVATE maya_kernels_cpu)
add_executable(ds4_lane_distribution_test tests/ds4_lane_distribution_test.cpp)
add_test(NAME ds4_lane_distribution COMMAND ds4_lane_distribution_test)
# ds4_lane_bench --replay on the committed CI profile (tests/data/ds4_lane_profile_ci.txt): the census's calls replayed
# with tiny pools, the recoded forms and live switches against a raw control bit for bit (--check), an ABBA of the
# live switches (no warm-up, 1 round: the arms must give the same output hashes), and the same seed twice = the same
# sequence (cmake/ds4_lane_replay_det.cmake); the same under MAYA_FORCE_AVX2
set(_ds4_replay_args --replay ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ds4_lane_profile_ci.txt --experts-per-layer 4 --steps 2
    --threads 2 --parts 1 --recode iq1_lut --recode-pct 50)
set(_ds4_replay_arms "iq1_lut=0,iq2_fast=0\\;iq1_lut=1,iq2_fast=1")
# (name, whether the plan picks gate+up roles (any|pos|zero), whether it picks down roles, then --replay args after the common ones)
function(ds4_gain_replay_test name gu dn)
  string(JOIN " " _x ${ARGN})
  if(_x MATCHES "--recode iq1_lut")
    list(APPEND _env MAYA_DS4_IQ1_LUT=1)
  endif()
  add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -DBENCH=$<TARGET_FILE:ds4_lane_bench>
           "-DARGS=--replay ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ds4_lane_profile_ci.txt --experts-per-layer 4 --steps 2 --threads 2 --parts 1 --recode-policy gain --check ${_x}"
           -DGU=${gu} -DDN=${dn} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds4_lane_replay_gain.cmake)
  set_tests_properties(${name} PROPERTIES TIMEOUT 120 ENVIRONMENT "${_env}")
endfunction()
foreach(_avx2 0 1)
  set(_sfx "")
  set(_env "")
  if(_avx2)
    set(_sfx "_avx2")
    set(_env "MAYA_FORCE_AVX2=1;DS4_IQ_AVX2=1;DS4_IQ512=0;DS4_IQ_OWN=1")
  endif()
  add_test(NAME ds4_lane_replay_check${_sfx} COMMAND ds4_lane_bench ${_ds4_replay_args} --check --abba ${_ds4_replay_arms})
  add_test(NAME ds4_lane_replay_abba${_sfx} COMMAND ds4_lane_bench ${_ds4_replay_args} --warmup-s 0 --rounds 1 --abba ${_ds4_replay_arms})
  add_test(NAME ds4_lane_replay_det${_sfx} COMMAND ${CMAKE_COMMAND} -DBENCH=$<TARGET_FILE:ds4_lane_bench>
           "-DARGS=${_ds4_replay_args}" -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds4_lane_replay_det.cmake)
  set_tests_properties(ds4_lane_replay_check${_sfx} ds4_lane_replay_abba${_sfx} ds4_lane_replay_det${_sfx}
                       PROPERTIES TIMEOUT 120 ENVIRONMENT "${_env}")
  # The few/wide row path takes priority even when IQ2_FAST is enabled.
  add_test(NAME ds4_lane_replay_few_first${_sfx}
           COMMAND ${CMAKE_COMMAND} -DBENCH=$<TARGET_FILE:ds4_lane_bench>
           -DPROFILE=${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ds4_lane_profile_ci.txt
           -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds4_lane_replay_work.cmake)
  set_tests_properties(ds4_lane_replay_few_first${_sfx} PROPERTIES TIMEOUT 120 ENVIRONMENT "${_env}")
  # Both B paths must see real jobs, including raw down rows outside the recode budget.
  set_tests_properties(ds4_lane_replay_check${_sfx} ds4_lane_replay_abba${_sfx}
                       PROPERTIES FAIL_REGULAR_EXPRESSION "jobs arm B: lut=0;jobs arm B: lut=[0-9]+ iq2_fast=0")
  # --recode-policy gain (MAYA_DS4_Q4X_PLAN=gain's plan, src/ds4/ds4_recode_plan.hpp) against the raw control, bit for bit
  # (cmake/ds4_lane_replay_gain.cmake): the built-in table; a table where every role pays (gate+up and down copies, the
  # iq1_lut form); one where only the down copies pay (gate+up stays raw)
  set(_gd ${CMAKE_CURRENT_SOURCE_DIR}/tests/data)
  ds4_gain_replay_test(ds4_lane_replay_gain${_sfx} any any --recode iq1x --recode-pct 60)
  ds4_gain_replay_test(ds4_lane_replay_gain_all${_sfx} pos pos --recode iq1_lut --recode-pct 60 --recode-gain ${_gd}/ds4_recode_gain_all.csv)
  ds4_gain_replay_test(ds4_lane_replay_gain_dn${_sfx} zero pos --recode iq1x --recode-pct 100 --recode-gain ${_gd}/ds4_recode_gain_dn.csv)
  # The CI profile has IQ1_S gate/up and IQ2 down. Preload both roles,
  # then have the test table reject every gate/up copy at dispatch.
  add_test(NAME ds4_lane_replay_nt_gate${_sfx} COMMAND ds4_lane_bench
           --replay ${_gd}/ds4_lane_profile_ci.txt --experts-per-layer 2 --steps 2 --threads 2 --check
           --recode q3x_iq1x --recode-pct 100 --recode-policy prof --recode-gain ${_gd}/ds4_recode_gain_dn.csv
           --nt-gate --w15 lane_q3x=2,lane_pack=1)
  set_tests_properties(ds4_lane_replay_nt_gate${_sfx} PROPERTIES TIMEOUT 120 ENVIRONMENT "${_env}"
                       FAIL_REGULAR_EXPRESSION "jobs arm A: .*iq1x=[1-9];jobs arm A: .*q3x=0;MISMATCH"
                       PASS_REGULAR_EXPRESSION "jobs arm A: .*iq1x=0 q3x=[1-9][0-9]* .*raw_iq1_s=[1-9]")
  ds4_gain_replay_test(ds4_lane_replay_q3x_iq1x${_sfx} pos pos --recode q3x_iq1x --recode-pct 75
                       --nt-gate --w15 lane_q3x=2,lane_pack=1)
endforeach()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # A single-socket CI worker can exercise strict placement and the split check.
  add_test(NAME ds4_lane_replay_smt COMMAND ds4_lane_bench ${_ds4_replay_args} --smt --threads 1 --check)
  add_test(NAME ds4_lane_replay_odd_split COMMAND ds4_lane_bench
           --replay ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ds4_lane_profile_ci.txt
           --experts-per-layer 2 --steps 1 --threads 3 --parts 2 --smt --first-touch --check)
  set_tests_properties(ds4_lane_replay_smt PROPERTIES TIMEOUT 120)
  set_tests_properties(ds4_lane_replay_odd_split PROPERTIES TIMEOUT 30
                       PASS_REGULAR_EXPRESSION "need a positive, even split")
endif()
set_tests_properties(ds4_lane_replay_check ds4_lane_replay_check_avx2 PROPERTIES PASS_REGULAR_EXPRESSION "check: ALL OK")
set_tests_properties(ds4_lane_replay_abba ds4_lane_replay_abba_avx2 PROPERTIES PASS_REGULAR_EXPRESSION "B/A ratio")
# the recode plan (MAYA_DS4_Q4X_PLAN=gain, src/ds4/ds4_recode_plan.hpp): scoring, the greedy under the byte budget, the gain table's CSV,
# and a copy of the engine hook's glue; CPU only
add_executable(ds4_recode_plan_test tests/ds4_recode_plan_test.cpp)
add_test(NAME ds4_recode_plan COMMAND ds4_recode_plan_test)
set_tests_properties(ds4_recode_plan PROPERTIES TIMEOUT 60)
# the CPU lane's exact AVX-512 rows without VBMI (src/ds4/ds4_iq512_kern.inc: IQ2_XS, IQ3_XXS, IQ1_M) bit for bit
# against ggml-cpu's dot, one thread, no GPU: forced on (any CPU with AVX-512 F/BW/VL/DQ and BMI2), and this CPU's
# default choice; --bench times the rows
enable_testing()
add_executable(ds4_iq512_rows_test tests/ds4_iq512_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
target_include_directories(ds4_iq512_rows_test PRIVATE third_party/ggml)
target_link_libraries(ds4_iq512_rows_test PRIVATE maya_kernels_cpu)
add_test(NAME ds4_iq512_rows COMMAND ds4_iq512_rows_test)
set_tests_properties(ds4_iq512_rows PROPERTIES ENVIRONMENT DS4_IQ512=1 TIMEOUT 120)
add_test(NAME ds4_iq512_rows_default COMMAND ds4_iq512_rows_test)
set_tests_properties(ds4_iq512_rows_default PROPERTIES TIMEOUT 120)
# the CPU lane's own rows for AVX without AVX2 (Sandy / Ivy Bridge: IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S) bit for bit
# against ggml-cpu's dot, one thread, no GPU: forced on from one token, and this CPU's default choice; --bench
add_executable(ds4_iq_avx1_rows_test tests/ds4_iq_avx1_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
target_include_directories(ds4_iq_avx1_rows_test PRIVATE third_party/ggml)
target_link_libraries(ds4_iq_avx1_rows_test PRIVATE maya_kernels_cpu)
add_test(NAME ds4_iq_avx1_rows COMMAND ds4_iq_avx1_rows_test)
set_tests_properties(ds4_iq_avx1_rows PROPERTIES ENVIRONMENT DS4_IQ_OWN=1 TIMEOUT 300)
add_test(NAME ds4_iq_avx1_rows_default COMMAND ds4_iq_avx1_rows_test)
set_tests_properties(ds4_iq_avx1_rows_default PROPERTIES TIMEOUT 300)
# the i-quant pieces on the host (no GPU): IQ1_M's code table (ds4_iq1_codes.hpp, the persistent device kernels'
# decode) and IQ1_S's codes against ggml's own values bit for bit, IQ4_NL experts on the CPU lane against ggml-cpu's
# dot bit for bit
add_executable(ds4_iq_host_test tests/ds4_iq_host_test.cpp src/ds4/ds4_iq_cpu.cpp)
target_include_directories(ds4_iq_host_test PRIVATE third_party/ggml)
target_link_libraries(ds4_iq_host_test PRIVATE maya_kernels_cpu)
add_test(NAME ds4_iq_host_test COMMAND ds4_iq_host_test)
# DS4_LANE_CENSUS's counters and file (src/ds4/ds4_lane_census.hpp: several threads' counts, the period, the
# records), then tools/ds4_lane_census.py on that file (no GPU, no model)
add_executable(ds4_lane_census_test tests/ds4_lane_census_test.cpp)
find_package(Threads REQUIRED)
target_link_libraries(ds4_lane_census_test PRIVATE Threads::Threads)
add_test(NAME ds4_lane_census_test COMMAND ds4_lane_census_test ${CMAKE_CURRENT_BINARY_DIR}/ds4_lane_census_test.csv)
set_tests_properties(ds4_lane_census_test PROPERTIES FIXTURES_SETUP ds4_lane_census)
find_program(_ds4_python3 python3)
if(_ds4_python3)
  add_test(NAME ds4_lane_census_tool COMMAND ${_ds4_python3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/ds4_lane_census.py
                                             ${CMAKE_CURRENT_BINARY_DIR}/ds4_lane_census_test.csv)
  set_tests_properties(ds4_lane_census_tool PROPERTIES FIXTURES_REQUIRED ds4_lane_census
                       PASS_REGULAR_EXPRESSION "recode cache now: 36 roles")
  # the lane profile export (--export-profile, --synthetic: tools/ds4/test_lane_profile.py) and the committed CI profile
  add_test(NAME ds4_lane_profile_tool COMMAND ${_ds4_python3} ${CMAKE_CURRENT_SOURCE_DIR}/tools/ds4/test_lane_profile.py)
endif()
# IQ1_S's rows with DS4_IQ1_FAST off and on, the MAYA_DS4_IQ1_PF / IQ1X_PF / IQ1_FAST8 variants (forced in process, and
# from the environment in ds4_iq1_fast_pf), iq1x and iq1_lut, against the original AVX2 rows and ggml-cpu's dot bit for bit,
# 1-16 tokens (no GPU; includes ds4_iq_cpu.cpp as ds4_iq1_bench does); --bench --threads N times them
add_executable(ds4_iq1_fast_test tests/ds4_iq1_fast_test.cpp)
target_include_directories(ds4_iq1_fast_test PRIVATE third_party/ggml)
target_link_libraries(ds4_iq1_fast_test PRIVATE maya_kernels_cpu)
foreach(_fast 0 1)
  add_test(NAME ds4_iq1_fast${_fast} COMMAND ds4_iq1_fast_test)
  set_tests_properties(ds4_iq1_fast${_fast} PROPERTIES ENVIRONMENT DS4_IQ1_FAST=${_fast} TIMEOUT 120
                       SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME ds4_iq1_fast_pf COMMAND ds4_iq1_fast_test)
set_tests_properties(ds4_iq1_fast_pf PROPERTIES ENVIRONMENT "MAYA_DS4_IQ1_PF=1;MAYA_DS4_IQ1X_PF=1;MAYA_DS4_IQ1_FAST8=1" TIMEOUT 120
                     SKIP_RETURN_CODE 77)
# the AVX2 IQ2 rows and the recode cache's 4-bit forms (q4x, q4x16 from IQ2_XXS / IQ2_XS / IQ2_S) against ggml-cpu's dot
# bit for bit, 1-16 tokens, with DS4_IQ2_FAST and DS4_Q4X_FAST off and on (no GPU); --bench --threads N times them (weight GB/s)
add_executable(ds4_iq2_rows_test tests/ds4_iq2_rows_test.cpp src/ds4/ds4_iq_cpu.cpp)
target_include_directories(ds4_iq2_rows_test PRIVATE third_party/ggml)
target_link_libraries(ds4_iq2_rows_test PRIVATE maya_kernels_cpu)
foreach(_fast 0 1)
  add_test(NAME ds4_iq2_rows_fast${_fast} COMMAND ds4_iq2_rows_test)
  set_tests_properties(ds4_iq2_rows_fast${_fast} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77
                       ENVIRONMENT "DS4_IQ2_FAST=${_fast};DS4_Q4X_FAST=${_fast};DS4_IQ_OWN=1;DS4_IQ512=0;DS4_IQ_AVX2=1;DS4_Q4XV=0")
endforeach()
add_test(NAME ds4_iq2_rows_selective COMMAND ds4_iq2_rows_test)
set_tests_properties(ds4_iq2_rows_selective PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77
                     ENVIRONMENT "DS4_IQ2_FAST=1;DS4_IQ2_SELECTIVE=1;DS4_IQ_OWN=1;DS4_IQ512=0;DS4_IQ_AVX2=1;DS4_Q4XV=0")
# the second AVX2 down form (DS4_IQ2_FAST2) and DS4_IQ2_SELECT's per-format widths ('|' separates formats: no list quoting)
add_test(NAME ds4_iq2_rows_fast2 COMMAND ds4_iq2_rows_test)
set_tests_properties(ds4_iq2_rows_fast2 PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77
                     ENVIRONMENT "DS4_IQ2_FAST2=1;DS4_IQ_OWN=1;DS4_IQ512=0;DS4_IQ_AVX2=1;DS4_Q4XV=0")
add_test(NAME ds4_iq2_rows_select COMMAND ds4_iq2_rows_test)
set_tests_properties(ds4_iq2_rows_select PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77
                     ENVIRONMENT "DS4_IQ2_FAST=1;DS4_IQ2_FAST2=1;DS4_IQ2_SELECT=xxs:1-4,8|xs:2-4|s:5,7,9,11,13,15;DS4_IQ_OWN=1;DS4_IQ512=0;DS4_IQ_AVX2=1;DS4_Q4XV=0")
add_executable(ds4_reader_cpus_test tests/ds4_reader_cpus_test.cpp)
target_include_directories(ds4_reader_cpus_test PRIVATE src)
add_test(NAME ds4_reader_cpus_test COMMAND ds4_reader_cpus_test)

# Wave 19: persistent draft_preconf conditional graph cache & quiesced q4x LRU + VRAM-reclaim allocator (CPU only).
add_executable(ds4_draft_cache_test tests/ds4_draft_cache_test.cpp)
target_include_directories(ds4_draft_cache_test PRIVATE src/ds4)
add_test(NAME ds4_draft_cache COMMAND ds4_draft_cache_test)
set_tests_properties(ds4_draft_cache PROPERTIES TIMEOUT 60)

add_executable(ds4_q4x_lru_test tests/ds4_q4x_lru_test.cpp)
target_include_directories(ds4_q4x_lru_test PRIVATE src/ds4)
target_link_libraries(ds4_q4x_lru_test PRIVATE Threads::Threads)
add_test(NAME ds4_q4x_lru COMMAND ds4_q4x_lru_test)
set_tests_properties(ds4_q4x_lru PROPERTIES TIMEOUT 60)

add_executable(ds4_vmm_kv_test tests/ds4_vmm_kv_test.cpp)
target_include_directories(ds4_vmm_kv_test PRIVATE src/ds4)
add_test(NAME ds4_vmm_kv COMMAND ds4_vmm_kv_test)
set_tests_properties(ds4_vmm_kv PROPERTIES TIMEOUT 60)

# The production line's host-side checks (Dec 19, 2026; no GPU, no model, header code only, a few seconds in all).
# They use assert(): built without NDEBUG whatever the build type.
#  - ds4_q6k_repack_cpu_test (w3q6k, DS4_Q6K_REPACK): the repacked Q6_K layout and the q6r kernels' arithmetic,
#    emulated lane by lane, against the Q6_K GEMV's FP32 results bit for bit (single roundings: -ffp-contract=off)
#  - ds4_q6_cpu_test: the Q6_K warp GEMV's reference (tests/ds4_q6_ref.hpp) on the TP2 shapes
#  - ds4_moe_skinny_test: the MoE skinny kernels' slot addresses and group loop (src/ds4/ds4_moe_skinny.hpp)
#  - ds4_n8_cpu_test: the Night8 byte signs, odd sub-block counts and the XOR tree (src/ds4/ds4_n8.hpp)
#  - ds4_w5kv_ladder_test (w5kv, DS4_LADDER): the restore ladder's victim / rung choice and a 300K agent simulation
set(_ds4_prod_tests
    "ds4_q6k_repack_cpu_test\;tests/q6k_repack_cpu_test.cpp"
    "ds4_q6_cpu_test\;tests/ds4_q6_cpu.cpp"
    "ds4_moe_skinny_test\;tests/ds4_moe_skinny_test.cpp"
    "ds4_n8_cpu_test\;tests/ds4_n8_cpu.cpp"
    "ds4_w5kv_ladder_test\;tests/w5kv_ladder_test.cpp")
foreach(_pt IN LISTS _ds4_prod_tests)
  list(GET _pt 0 _name)
  list(GET _pt 1 _src)
  add_executable(${_name} ${_src})
  target_include_directories(${_name} PRIVATE src/ds4 tests)
  set_target_properties(${_name} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  if(MSVC)
    target_compile_options(${_name} PRIVATE /UNDEBUG /fp:precise)
  else()
    target_compile_options(${_name} PRIVATE -UNDEBUG -ffp-contract=off)
  endif()
  add_test(NAME ${_name} COMMAND ${_name})
  set_tests_properties(${_name} PROPERTIES TIMEOUT 120)
endforeach()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ds4_packinfo_test.cpp")
  # maya-ds4 --pack-info on packs written for it (healthy, dead, short, a type no kernel takes, a drafter its
  # metadata leaves out, a profile of another size): host code only, no GPU
  enable_testing()
  add_executable(ds4_packinfo_test tests/ds4_packinfo_test.cpp src/ds4/ds4_packinfo.cpp)
  add_test(NAME ds4_packinfo_test COMMAND ds4_packinfo_test)
  set_tests_properties(ds4_packinfo_test PROPERTIES TIMEOUT 60)
endif()

if(MAYA_BUILD_TESTS)
  add_executable(ds4_lane_pipe_test tests/ds4_lane_pipe_test.cpp)
  target_include_directories(ds4_lane_pipe_test PRIVATE src/ds4)
  add_test(NAME ds4_lane_pipe COMMAND ds4_lane_pipe_test)
  add_executable(ds4_response_test tests/ds4_response_test.cpp)
  target_include_directories(ds4_response_test PRIVATE src/ds4)
  add_test(NAME ds4_response COMMAND ds4_response_test)
  add_executable(ds4_lane_bench_test tests/ds4_lane_bench_test.cpp)
  target_include_directories(ds4_lane_bench_test PRIVATE src/ds4)
  add_test(NAME ds4_lane_bench_protocol COMMAND ds4_lane_bench_test)
endif()

# The device kernels' own sources on the CPU (tests/cuda_cpu: a block's threads as fibers), bit for bit against the
# kernels they replace - no GPU, no CUDA toolkit:
#  - ds4_cuda_cpu_test: ds4_iq.cu's (the repacked Q6_K GEMVs, the repacked 1- and 2-bit experts)
#  - ds4_kv_cpu_test: ds4_kernels.cu's marked parts (finish, compressor, sparse attention out of the KV ring, the two
#    members' all-reduces) and the checks the engine makes on its GPUs before it uses them
if(MAYA_BUILD_TESTS AND MAYA_CPU_X86 AND UNIX AND NOT APPLE AND _ds4_python3)
  set(_ds4_dev ${CMAKE_CURRENT_SOURCE_DIR}/src/ds4)
  set(_ds4_dev_inc ${CMAKE_CURRENT_BINARY_DIR}/ds4_kernels_cpu.inc)
  set(_ds4_dev_tool ${CMAKE_CURRENT_SOURCE_DIR}/tools/ds4/cpu_test_parts.py)
  add_custom_command(OUTPUT ${_ds4_dev_inc}
    COMMAND ${_ds4_python3} ${_ds4_dev_tool} ${_ds4_dev}/ds4_kernels.cu ${_ds4_dev_inc}
    DEPENDS ${_ds4_dev}/ds4_kernels.cu ${_ds4_dev_tool} VERBATIM)
  file(GLOB _ds4_dev_parts CONFIGURE_DEPENDS ${_ds4_dev}/*.cuh ${_ds4_dev}/*.hpp)
  add_executable(ds4_cuda_cpu_test tests/ds4_cuda_cpu_test.cpp)
  add_executable(ds4_kv_cpu_test tests/ds4_kv_cpu_test.cpp ${_ds4_dev_inc})
  set_source_files_properties(tests/ds4_cuda_cpu_test.cpp PROPERTIES OBJECT_DEPENDS "${_ds4_dev}/ds4_iq.cu;${_ds4_dev_parts}")
  foreach(_t ds4_cuda_cpu_test ds4_kv_cpu_test)
    target_include_directories(${_t} BEFORE PRIVATE tests/cuda_cpu)
    target_include_directories(${_t} PRIVATE src/ds4 include third_party/ggml ${CMAKE_CURRENT_BINARY_DIR})
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    # (each rounding as written; the kernels read vectors through pointers of other types; nvcc's pragmas)
    target_compile_options(${_t} PRIVATE -O2 -UNDEBUG -ffp-contract=off -fno-strict-aliasing -w)
    target_link_libraries(${_t} PRIVATE Threads::Threads)
  endforeach()
  foreach(_p q6 iq1 iq2 iq2xs iq2s set1 set2 dec1 dec2 dec2xs dec2s
             check1 check1-1024 check1-1280 check2 check2-1024 check2-1280
             check2xs check2xs-1024 check2xs-1280 check2s check2s-1024 check2s-1280)
    add_test(NAME ds4_cuda_cpu_${_p} COMMAND ds4_cuda_cpu_test ${_p})
    set_tests_properties(ds4_cuda_cpu_${_p} PROPERTIES TIMEOUT 600)
  endforeach()
  foreach(_p fp8 index finish comp ring ar2 route v7 q8k check check-v2-1 check-v2-2 check-v2-3 check-v2-4 check-v2-5)
    add_test(NAME ds4_kv_cpu_${_p} COMMAND ds4_kv_cpu_test ${_p})
    set_tests_properties(ds4_kv_cpu_${_p} PROPERTIES TIMEOUT 600)
  endforeach()
endif()
