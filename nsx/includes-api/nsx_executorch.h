#pragma once

#include <cstddef>
#include <cstdint>

namespace nsx::executorch {

struct Buffer {
  void* data;
  std::size_t size;
};

enum class Stage : std::uint8_t {
  kOk = 0,
  kInvalidArgument,
  kLoadProgram,
  kInspectMethod,
  kMemoryPlan,
  kLoadMethod,
  kInput,
  kExecute,
  kOutput,
};

struct RunResult {
  Stage stage;
  std::uint32_t executorch_error;
  std::size_t input_count;
  std::size_t output_count;
  std::size_t planned_bytes_required;

  constexpr bool ok() const { return stage == Stage::kOk; }
};

// Loads the first method in a baked .pte, copies tensor inputs into its
// memory-planned arena, executes once, and copies tensor outputs out. The
// runtime performs no heap allocation: every arena and I/O buffer is owned by
// the caller and must remain valid for the duration of this call.
RunResult run_once(
    const void* program_data,
    std::size_t program_size,
    Buffer method_arena,
    Buffer planned_arena,
    Buffer temporary_arena,
    const Buffer* inputs,
    std::size_t input_count,
    Buffer* outputs,
    std::size_t output_count);

const char* stage_name(Stage stage);

}  // namespace nsx::executorch
