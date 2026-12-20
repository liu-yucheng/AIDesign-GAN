---
name: lycs-text-styles
version: 0.1.1
---

# Natural Language Styles

These styles apply to all natural language writing.

## Language

- English: ASD-STE100 non-strict mode with academic US English fallback.
- Use the US English dialect by default for ASD-STE100.
  If ASD-STE100 requires a UK dialect word, convert it to the corresponding US dialect word and use that word.
- Chinese: Simplified Technical Chinese non-strict mode.

## Markup Source Files

- Follow the markup rules in `code-styles.md` for every markup language source file.
- End each complete sentence with one line break.
- Use a line break within a long sentence to improve readability.
- End each complete paragraph with two line breaks.

## Rendered Texts

- Render the text with regular linebreak patterns.
- End each complete sentence with one space after the terminal punctuation.
- End each complete paragraph with one paragraph break.
- If a markup rule contradicts a rendered text rule, enforce the rendered text style.

## Formal Writing

- Target human readers and AI agent readers.
- Assume a human reader reads the text under intense time pressure.
- Assume an AI agent reader inspects and checks every detail automatically.
- Prefer an open-source and free serif font.

## Informal Writing

- Use the most concise language possible.
- Prefer a bullet-point list over a complete natural language paragraph.
- Prefer an emoji-prefixed short term over a long textual term.
- Use emoji-prefixed, colorized, bold, italicized, monospaced, underscored, and strike-through text
  to emphasize important content and to improve visual expression.
- Prefer an open-source and free sans font.
