# Constraint vocabulary control-token masking

Additive: `sampling::ConstraintVocabulary::Piece`
(`src/runtime/constraint/json_constraint.hpp`) adds defaulted field
`bool control{false}` so runners can mark special/control tokens (such as
`</think>`, `<tool_call>`, `</tool_call>`). `ConstraintVocabulary` excludes
control tokens from JSON and tool-argument data positions while admitting them
at structural framing and reasoning positions (`WithReasoning`, `WithTools`,
`WithoutTools`).

Migration: none required. Existing `ConstraintVocabulary::Piece{text, stop}`
initializers default `control` to `false`.
