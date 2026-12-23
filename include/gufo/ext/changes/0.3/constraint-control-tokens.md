# Constraint vocabulary control-token masking

Additive: `sampling::ConstraintVocabulary::Piece`
(`src/runtime/constraint/json_constraint.hpp`) adds defaulted field
`bool control{false}` so runners can mark special/control tokens (such as
`</think>`, `<tool_call>`, `</tool_call>`). `ConstraintVocabulary` excludes
control tokens from JSON and tool-argument data positions while admitting them
at structural framing and reasoning positions (`WithReasoning`, `WithTools`,
`WithoutTools`).

`sampling::detail::kControl` and `sampling::detail::kSymbolMask`
(`src/runtime/constraint/json_constraint_limits.hpp`) define the control bit
and the mask used to index grammar symbols.

`sampling::JsonSchemaLexeme` (`src/runtime/constraint/json_schema_lexeme.hpp`)
adds virtual `AdvanceControl` (defaulting to `Advance`) so reasoning and
prose-to-tool transitions only fire on control tokens when the vocabulary
supplies them, preventing literal BPE `</think>` or `<tool_call>` mentions
from desynchronizing the grammar from strict control-token response parsing.

Migration: none required. Existing `ConstraintVocabulary::Piece{text, stop}`
initializers default `control` to `false`, and existing `JsonSchemaLexeme`
subclasses inherit the default `AdvanceControl`.
