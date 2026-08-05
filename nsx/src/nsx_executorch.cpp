#include "nsx_executorch.h"

#include <cstring>

#include "am_mcu_apollo.h"
#include "nsx_core.h"
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/platform.h>
#include <executorch/runtime/platform/runtime.h>

namespace {

using executorch::runtime::Error;

std::uint32_t error_code(Error error) {
  return static_cast<std::uint32_t>(error);
}

nsx::executorch::RunResult fail(
    nsx::executorch::Stage stage,
    Error error = Error::Ok,
    std::size_t input_count = 0,
    std::size_t output_count = 0,
    std::size_t planned_bytes_required = 0) {
  return {stage, error_code(error), input_count, output_count,
          planned_bytes_required};
}

}  // namespace

extern "C" void et_pal_init(void) {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

extern "C" void et_pal_abort(void) {
  __disable_irq();
  while (true) {
    __BKPT(0);
  }
}

extern "C" et_timestamp_t et_pal_current_ticks(void) {
  return DWT->CYCCNT;
}

extern "C" et_tick_ratio_t et_pal_ticks_to_ns_multiplier(void) {
  extern std::uint32_t SystemCoreClock;
  return {1000000000ULL, SystemCoreClock == 0 ? 1ULL : SystemCoreClock};
}

extern "C" void et_pal_emit_log_message(
    et_timestamp_t,
    et_pal_log_level_t,
    const char*,
    const char*,
    std::size_t,
    const char*,
    std::size_t) {}

extern "C" void* et_pal_allocate(std::size_t) { return nullptr; }
extern "C" void et_pal_free(void*) {}

namespace nsx::executorch {

RunResult run_once(
    const void* program_data,
    std::size_t program_size,
    Buffer method_arena,
    Buffer planned_arena,
    Buffer temporary_arena,
    const Buffer* inputs,
    std::size_t input_count,
    Buffer* outputs,
    std::size_t output_count) {
  using ::executorch::extension::BufferDataLoader;
  using ::executorch::runtime::HierarchicalAllocator;
  using ::executorch::runtime::MemoryAllocator;
  using ::executorch::runtime::MemoryManager;
  using ::executorch::runtime::Method;
  using ::executorch::runtime::Program;
  using ::executorch::runtime::Span;

  if (program_data == nullptr || program_size == 0 || method_arena.data == nullptr ||
      method_arena.size == 0 || planned_arena.data == nullptr ||
      temporary_arena.data == nullptr || (input_count != 0 && inputs == nullptr) ||
      (output_count != 0 && outputs == nullptr)) {
    return fail(Stage::kInvalidArgument);
  }

  ::executorch::runtime::runtime_init();
  BufferDataLoader loader(program_data, program_size);
  auto program_result = Program::load(&loader);
  if (!program_result.ok()) {
    return fail(Stage::kLoadProgram, program_result.error());
  }
  Program program = std::move(*program_result);

  auto method_name_result = program.get_method_name(0);
  if (!method_name_result.ok()) {
    return fail(Stage::kInspectMethod, method_name_result.error());
  }
  auto meta_result = program.method_meta(*method_name_result);
  if (!meta_result.ok()) {
    return fail(Stage::kInspectMethod, meta_result.error());
  }
  const auto meta = *meta_result;
  if (meta.num_memory_planned_buffers() != 1) {
    return fail(Stage::kMemoryPlan, Error::NotSupported);
  }
  auto planned_size_result = meta.memory_planned_buffer_size(0);
  if (!planned_size_result.ok()) {
    return fail(Stage::kMemoryPlan, planned_size_result.error());
  }
  const std::size_t planned_bytes =
      static_cast<std::size_t>(*planned_size_result);
  if (planned_arena.size < planned_bytes) {
    return fail(Stage::kMemoryPlan, Error::MemoryAllocationFailed, 0, 0,
                planned_bytes);
  }

  MemoryAllocator method_allocator(method_arena.size,
                                   static_cast<std::uint8_t*>(method_arena.data));
  MemoryAllocator temporary_allocator(
      temporary_arena.size, static_cast<std::uint8_t*>(temporary_arena.data));
  Span<std::uint8_t> planned_span(
      static_cast<std::uint8_t*>(planned_arena.data), planned_arena.size);
  Span<std::uint8_t> planned_spans[] = {planned_span};
  HierarchicalAllocator planned_memory(
      Span<Span<std::uint8_t>>(planned_spans, 1));
  MemoryManager memory_manager(
      &method_allocator, &planned_memory, &temporary_allocator);

  auto method_result = program.load_method(*method_name_result, &memory_manager);
  if (!method_result.ok()) {
    return fail(Stage::kLoadMethod, method_result.error(), 0, 0, planned_bytes);
  }
  Method method = std::move(*method_result);
  if (method.inputs_size() != input_count || method.outputs_size() != output_count) {
    return fail(Stage::kInvalidArgument, Error::InvalidArgument,
                method.inputs_size(), method.outputs_size(), planned_bytes);
  }

  for (std::size_t index = 0; index < input_count; ++index) {
    auto& value = method.mutable_input(index);
    if (!value.isTensor()) {
      return fail(Stage::kInput, Error::InvalidType, input_count, output_count,
                  planned_bytes);
    }
    auto tensor = value.toTensor();
    if (inputs[index].data == nullptr || inputs[index].size < tensor.nbytes() ||
        tensor.mutable_data_ptr() == nullptr) {
      return fail(Stage::kInput, Error::InvalidArgument, input_count,
                  output_count, planned_bytes);
    }
    std::memcpy(tensor.mutable_data_ptr(), inputs[index].data, tensor.nbytes());
  }

  const Error execute_error = method.execute();
  if (execute_error != Error::Ok) {
    return fail(Stage::kExecute, execute_error, input_count, output_count,
                planned_bytes);
  }

  for (std::size_t index = 0; index < output_count; ++index) {
    const auto& value = method.get_output(index);
    if (!value.isTensor()) {
      return fail(Stage::kOutput, Error::InvalidType, input_count, output_count,
                  planned_bytes);
    }
    const auto tensor = value.toTensor();
    if (outputs[index].data == nullptr || outputs[index].size < tensor.nbytes()) {
      outputs[index].size = tensor.nbytes();
      return fail(Stage::kOutput, Error::InvalidArgument, input_count,
                  output_count, planned_bytes);
    }
    std::memcpy(outputs[index].data, tensor.const_data_ptr(), tensor.nbytes());
    outputs[index].size = tensor.nbytes();
  }
  return {Stage::kOk, error_code(Error::Ok), input_count, output_count,
          planned_bytes};
}

const char* stage_name(Stage stage) {
  switch (stage) {
    case Stage::kOk: return "ok";
    case Stage::kInvalidArgument: return "invalid_argument";
    case Stage::kLoadProgram: return "load_program";
    case Stage::kInspectMethod: return "inspect_method";
    case Stage::kMemoryPlan: return "memory_plan";
    case Stage::kLoadMethod: return "load_method";
    case Stage::kInput: return "input";
    case Stage::kExecute: return "execute";
    case Stage::kOutput: return "output";
  }
  return "unknown";
}

}  // namespace nsx::executorch
