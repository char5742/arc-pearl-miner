# An exit code alone would allow a fallback path to pass this test.
execute_process(COMMAND "${MINER}" --devices 0 --mock --verify --no-igcl
    --m 8 --n 8 --mock-diff 34 --max-nonce 3
    RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 90)
set(log "${out}\n${err}")
message("${log}")
if(NOT rc EQUAL 0 OR log MATCHES "FAIL|MISMATCH")
    message(FATAL_ERROR "Xe2 mock or CPU comparison failed (${rc})")
endif()
foreach(marker IN ITEMS "Arc(TM) B570" "word-major fold: active" "from Xe2 strip8"
        "packed A noise check (8192x4096, 32-row panels, tile 16x32): identical"
        "packed B check (4096x8192): identical"
        "[fold audit] tr=0 tc=0 tiles=262144 mismatch=0"
        "tiles=262144 mismatch=0 unwritten=0 xfer_bad=0 hash_bad=0"
        "[pearl] verify OK" "[mock] PASS")
    string(FIND "${log}" "${marker}" offset)
    if(offset EQUAL -1)
        message(FATAL_ERROR "Missing Xe2 verification result: ${marker}")
    endif()
endforeach()
