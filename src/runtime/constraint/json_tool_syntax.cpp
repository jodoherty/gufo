#include <stdexcept>
#include <string>
#include <string_view>

#include "src/runtime/constraint/json_constraint.hpp"

namespace gufo::sampling {

std::string JsonConstraint::TaggedArguments::Close(std::string_view key) const {
  return value_close_prefix.empty()
             ? value_close
             : value_close_prefix + std::string(key) + value_close_suffix;
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    ToolFormat format, std::string_view end) {
  return BuildTools(nullptr, {}, false, false,
                    format == ToolFormat::kJson ? nullptr : &Syntax(format),
                    /*forbid_calls=*/true, end);
}

std::shared_ptr<const JsonConstraint> JsonConstraint::WithoutTools(
    const ToolSyntax& syntax, std::string_view end) {
  if (syntax.open.empty())
    throw std::invalid_argument(
        "JSON Schema: a tool syntax needs an open literal");
  return BuildTools(nullptr, {}, false, false, &syntax, /*forbid_calls=*/true,
                    end);
}

const JsonConstraint::ToolSyntax& JsonConstraint::Syntax(ToolFormat format) {
  // Native envelope approach: llama.cpp common/parsers/qwen3-coder.cpp at
  // 6a2743f028f78bfb88a7189607b49bde30df3769.
  static const ToolSyntax qwen{
      .open = "<tool_call>",
      .name_prefix = "\n<function=",
      .name_suffix = ">\n",
      .close = "</function>\n</tool_call>",
      .tagged =
          TaggedArguments{
              .parameter_open = "<parameter=",
              .raw_value_open = ">\n",
              .typed_value_open = ">\n",
              .value_close = "\n</parameter>\n",
          },
      .reasoning_header = true,
  };
  if (format == ToolFormat::kQwen)
    return qwen;
  throw std::invalid_argument("the JSON tool format has no native syntax");
}

}  // namespace gufo::sampling
