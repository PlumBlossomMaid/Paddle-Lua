# ORIGIN — vendored luacheck parser/lexer

These files are vendored from the **luacheck** project (lunarmodules), used by
Paddle's `script` mode (P18) as the Lua AST parser. luacheck is a linter that
only reads Lua, so it ships a parser but no printer — the AST→Lua printer for
`script` mode is written by us, not vendored.

## Source

| | |
|---|---|
| Repository | https://github.com/lunarmodules/luacheck |
| License | MIT (see `LICENSE`; © 2014–2018 Peter Melnichenko, 2018+ contributors) |
| Vendored at commit | `2f764bdcabe8b7c19deadf0e9bb2adc19df1a4c5` (2026-07-31) |
| Upstream dir | `src/luacheck/` |
| Fetched | 2026-11-29 |

## Files

| File | Bytes | Upstream path |
|---|---|---|
| `parser.lua` | 31136 | `src/luacheck/parser.lua` |
| `lexer.lua` | 19818 | `src/luacheck/lexer.lua` |
| `utils.lua` | 8318 | `src/luacheck/utils.lua` |
| `decoder.lua` | 5532 | `src/luacheck/decoder.lua` |
| `unicode.lua` | 1293 | `src/luacheck/unicode.lua` |
| `unicode_printability_boundaries.lua` | 7727 | `src/luacheck/unicode_printability_boundaries.lua` |

⚠️ The design doc (`plan/modules/18-script.md` §2.1) listed only the first three
files (~59 KB). That file list was written against an older luacheck where
`parser.parse` took a bare string. In the vendored commit, `parser.parse(src)`
expects a source object with `get_length`/`get_substring`/`get_codepoint`/
`get_printable_substring`/`find`, which is built by
`luacheck.decoder.decode(bytes)`. `decoder.lua` → `unicode.lua` →
`unicode_printability_boundaries.lua` are pulled in transitively. All three are
luacheck internals (no external dependency), so vendoring them does not widen
the C11 / D34 surface.

## Dependency closure (all internal, no external rock)

```
parser  -> lexer, utils
lexer   -> utils                 (hand-written byte lexer, no lpeg)
decoder -> unicode, utils
unicode -> unicode_printability_boundaries
```

`parser.parse` takes a decoded source (`luacheck.decoder.decode(bytes)`), not a
string. luacheck itself runs on Lua 5.1 – 5.4 and LuaJIT, so all six files load
on LuaJIT 5.1 (C3-compatible).

## Modifications

**None.** The files are byte-identical to the upstream commit (sizes recorded
above match the fetch). Do not edit these files — changes to luacheck belong
upstream or via a re-vendor with an updated commit. A re-vendor must update
this file (new commit + new sizes) and re-verify the round-trip printer.
