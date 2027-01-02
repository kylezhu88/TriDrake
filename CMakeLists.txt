cmake_minimum_required(VERSION 3.25)
project(tridrake LANGUAGES CXX)

# llama.cpp at the commit in third_party/README.md: its sources (headers) and a build of it (import libraries)
set(TRIDRAKE_LLAMA_SOURCE "" CACHE PATH "llama.cpp source folder")
set(TRIDRAKE_LLAMA_BUILD "" CACHE PATH "llama.cpp build folder with import libraries")
set(TRIDRAKE_LLAMA_CONFIG "Release" CACHE STRING "configuration of that build")
foreach(v TRIDRAKE_LLAMA_SOURCE TRIDRAKE_LLAMA_BUILD)
    if(NOT IS_DIRECTORY "${${v}}")
        message(FATAL_ERROR "${v} is not a folder. Set it in CMakeUserPresets.json, see docs/BUILDING.md")
    endif()
endforeach()
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    message(FATAL_ERROR "TriDrake is built with clang-cl")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
set(CMAKE_CXX_FLAGS_RELEASE "/O2")

set(L "${TRIDRAKE_LLAMA_BUILD}")
set(C "${TRIDRAKE_LLAMA_CONFIG}")
add_library(tridrake_core STATIC
    src/base/cores.cpp src/base/file_pieces.cpp src/base/leave.cpp
    src/model/weights.cpp src/model/formats.cpp src/model/ngram.cpp src/model/pictures.cpp
    src/cpu/engine.cpp src/cpu/streams.cpp src/cpu/deltanet.cpp src/cpu/attention.cpp src/cpu/experts.cpp src/cpu/expert_batch.cpp src/cpu/ngram.cpp
    src/draft/drafter.cpp src/draft/copies.cpp
    src/accel/session.cpp src/accel/room.cpp src/accel/lend.cpp src/accel/weights.cpp src/accel/state.cpp src/accel/graph.cpp src/accel/reader.cpp src/accel/part.cpp
    src/accel/graph_reader.cpp
    src/npu/device.cpp src/npu/borrow.cpp src/npu/picks.cpp src/npu/graph.cpp src/npu/part.cpp src/npu/split_part.cpp src/npu/llama_reader.cpp src/npu/llama_handover.cpp
    src/gpu/device.cpp src/gpu/attn.cpp src/gpu/part.cpp src/gpu/cl.cpp src/gpu/compiled.cpp src/gpu/programs.cpp src/gpu/steps.cpp src/gpu/drafts.cpp src/gpu/writer.cpp
    src/picture/image.cpp src/picture/encoder.cpp src/picture/eyes.cpp
    src/run/place.cpp src/run/shelf.cpp src/run/prompt_reader.cpp src/run/generate.cpp src/run/host.cpp
    src/run/tokenizer.cpp src/run/sampler.cpp src/run/guide.cpp src/run/saved.cpp src/run/verdict.cpp)
target_include_directories(tridrake_core PUBLIC src)
# the GPU programs for writing become a text in the program
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gpu/writer.cl)
file(READ src/gpu/writer.cl WRITER_TEXT)
file(CONFIGURE OUTPUT made/gpu/writer_cl.h CONTENT "static const char WRITER_CL[] = R\"cl(@WRITER_TEXT@)cl\";\n" @ONLY)
target_include_directories(tridrake_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/made")
target_include_directories(tridrake_core SYSTEM PUBLIC "${TRIDRAKE_LLAMA_SOURCE}/include" "${TRIDRAKE_LLAMA_SOURCE}/ggml/include")
# for llama_get_memory_breakdown
set_source_files_properties(src/npu/llama_reader.cpp PROPERTIES INCLUDE_DIRECTORIES "${TRIDRAKE_LLAMA_SOURCE}/src")
target_compile_options(tridrake_core PUBLIC /EHsc -march=armv8.7-a+fp16+fp16fml+bf16+i8mm+dotprod
    /W4 -Wno-deprecated-declarations -Wno-unused-parameter)
target_link_libraries(tridrake_core PUBLIC
    "${L}/ggml/src/${C}/ggml-cpu.lib" "${L}/ggml/src/${C}/ggml-base.lib" "${L}/ggml/src/${C}/ggml.lib" "${L}/src/${C}/llama.lib"
    delayimp advapi32 ole32 windowscodecs dxgi pdh)
# only the NPU part needs these two, so they are loaded when it is first used
target_link_options(tridrake_core PUBLIC /DELAYLOAD:llama.dll /DELAYLOAD:ggml.dll)

# the local server; cpp-httplib and nlohmann/json come with llama.cpp's sources
add_library(tridrake_http STATIC "${TRIDRAKE_LLAMA_SOURCE}/vendor/cpp-httplib/httplib.cpp")
target_compile_options(tridrake_http PRIVATE /EHsc -w)
target_include_directories(tridrake_http SYSTEM PUBLIC "${TRIDRAKE_LLAMA_SOURCE}/vendor/cpp-httplib" "${TRIDRAKE_LLAMA_SOURCE}/vendor")
target_link_libraries(tridrake_http PUBLIC ws2_32 crypt32)
# llama.cpp's converter from JSON schema to grammar
set(COMMON "${TRIDRAKE_LLAMA_SOURCE}/common")
add_library(tridrake_schema STATIC src/serve/schema.cpp "${COMMON}/json-schema-to-grammar.cpp" "${COMMON}/json-schema.cpp"
    "${COMMON}/json.cpp" "${COMMON}/trie.cpp" "${COMMON}/unicode.cpp")
target_compile_options(tridrake_schema PRIVATE /EHsc -w)
target_include_directories(tridrake_schema SYSTEM PRIVATE "${COMMON}" "${TRIDRAKE_LLAMA_SOURCE}/include"
    "${TRIDRAKE_LLAMA_SOURCE}/ggml/include" "${TRIDRAKE_LLAMA_SOURCE}/vendor")
add_library(tridrake_serve STATIC
    src/serve/prompt.cpp src/serve/answer.cpp src/serve/openai.cpp src/serve/responses.cpp src/serve/pictures.cpp src/serve/anthropic.cpp src/serve/server.cpp src/serve/serve.cpp
    src/serve/page.cpp src/serve/addresses.cpp src/run/settings.cpp src/run/update.cpp)
# the files of the chat page become texts in the program
set(PAGE_TEXTS "")
foreach(f index.html page.css page.js markdown.js documents.js dragons.svg)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/serve/page/${f})
    file(READ src/serve/page/${f} PAGE_TEXT)
    string(TOUPPER ${f} PAGE_NAME)
    string(REPLACE "." "_" PAGE_NAME ${PAGE_NAME})
    string(APPEND PAGE_TEXTS "static const char ${PAGE_NAME}[] = R\"page(${PAGE_TEXT})page\";\n")
endforeach()
file(CONFIGURE OUTPUT made/serve/page_files.h CONTENT "@PAGE_TEXTS@" @ONLY)
# so does PDF.js, with which the page reads PDF files, and its tables for Chinese, Japanese and Korean ones
set(TRIDRAKE_PDFJS "${CMAKE_CURRENT_SOURCE_DIR}/data/pdfjs" CACHE PATH "PDF.js, from scripts/get-pdfjs.ps1")
file(GLOB PDFJS_FILES CONFIGURE_DEPENDS "${TRIDRAKE_PDFJS}/legacy/build/*.mjs" "${TRIDRAKE_PDFJS}/cmaps/*.bcmap")
list(LENGTH PDFJS_FILES PDFJS_COUNT)
if(PDFJS_COUNT LESS 100)
    message(FATAL_ERROR "PDF.js is not in ${TRIDRAKE_PDFJS}. Run scripts/get-pdfjs.ps1, see docs/BUILDING.md")
endif()
set(PDFJS_BYTES "")
set(PDFJS_TABLE "")
set(k 0)
foreach(f ${PDFJS_FILES})
    get_filename_component(PDFJS_NAME "${f}" NAME)
    string(APPEND PDFJS_BYTES "static const char PDFJS_${k}[] = {\n#embed \"${f}\"\n};\n")
    string(APPEND PDFJS_TABLE "    {\"/pdfjs/${PDFJS_NAME}\", {PDFJS_${k}, sizeof PDFJS_${k}}},\n")
    math(EXPR k "${k} + 1")
endforeach()
file(CONFIGURE OUTPUT made/serve/pdfjs_files.h
    CONTENT "@PDFJS_BYTES@static const struct { const char* path; std::string_view bytes; } PDFJS[] = {\n@PDFJS_TABLE@};\n" @ONLY)
set_source_files_properties(src/serve/page.cpp PROPERTIES COMPILE_OPTIONS "-Wno-c23-extensions" OBJECT_DEPENDS "${PDFJS_FILES}")
target_include_directories(tridrake_serve PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/made")
target_link_libraries(tridrake_serve PUBLIC tridrake_core tridrake_http tridrake_schema iphlpapi winhttp bcrypt)

set(TRIDRAKE_VERSION "0.3.2" CACHE STRING "shown by --check, and in the name of the package")
add_executable(tridrake apps/tridrake/main.cpp apps/tridrake/front.cpp apps/tridrake/check.cpp apps/tridrake/offer.cpp)
target_link_libraries(tridrake PRIVATE tridrake_serve)
target_compile_definitions(tridrake PRIVATE TRIDRAKE_VERSION="${TRIDRAKE_VERSION}")

add_executable(tridrake-lab
    apps/lab/main.cpp apps/lab/common.cpp apps/lab/engine_checks.cpp apps/lab/draft_checks.cpp apps/lab/long_context.cpp
    apps/lab/npu_checks.cpp apps/lab/repeat_checks.cpp apps/lab/recovery_checks.cpp apps/lab/npu_read.cpp apps/lab/grow_checks.cpp apps/lab/writer_checks.cpp apps/lab/layer_checks.cpp apps/lab/picture_checks.cpp)
target_include_directories(tridrake-lab PRIVATE apps/lab)
target_link_libraries(tridrake-lab PRIVATE tridrake_core)

# reference values from llama.cpp itself, for the lab's checks
foreach(tool refdump draftref tok)
    add_executable(ref-${tool} apps/reference/${tool}.cpp)
    target_link_libraries(ref-${tool} PRIVATE tridrake_core)
    target_compile_options(ref-${tool} PRIVATE -w)
    target_link_options(ref-${tool} PRIVATE /INCREMENTAL:NO)
endforeach()

# The same for pictures, with llama.cpp's image library. Not part of the usual build: cmake --build --preset local --target ref-image
set(MTMD "${TRIDRAKE_LLAMA_SOURCE}/tools/mtmd")
file(GLOB MTMD_FILES "${MTMD}/mtmd*.cpp" "${MTMD}/models/*.cpp")
list(FILTER MTMD_FILES EXCLUDE REGEX "mtmd-(cli|helper-gen|helper-video-ffmpeg)[.]cpp$")
add_executable(ref-image EXCLUDE_FROM_ALL apps/reference/image.cpp ${MTMD_FILES} "${TRIDRAKE_LLAMA_SOURCE}/vendor/hash/hash.cpp")
target_include_directories(ref-image SYSTEM PRIVATE "${MTMD}" "${TRIDRAKE_LLAMA_SOURCE}/vendor" "${TRIDRAKE_LLAMA_SOURCE}/src")
target_compile_definitions(ref-image PRIVATE _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
target_compile_options(ref-image PRIVATE -w)
target_link_libraries(ref-image PRIVATE tridrake_core)

enable_testing()
add_executable(tridrake-tests tests/unit/main.cpp tests/unit/math_test.cpp tests/unit/formats_test.cpp tests/unit/weights_test.cpp tests/unit/cache_test.cpp tests/unit/sampler_test.cpp tests/unit/reader_test.cpp tests/unit/picks_test.cpp tests/unit/base_test.cpp tests/unit/leave_test.cpp tests/unit/programs_test.cpp tests/unit/startup_test.cpp tests/unit/eyes_test.cpp tests/unit/saved_test.cpp tests/unit/shelf_test.cpp tests/unit/pictures_test.cpp tests/unit/image_test.cpp tests/unit/serve_test.cpp tests/unit/server_test.cpp tests/unit/lend_test.cpp tests/unit/room_test.cpp tests/unit/copies_test.cpp tests/unit/compiled_test.cpp tests/unit/settings_test.cpp tests/unit/check_test.cpp tests/unit/update_test.cpp)
target_link_libraries(tridrake-tests PRIVATE tridrake_serve)
add_test(NAME unit COMMAND tridrake-tests)
