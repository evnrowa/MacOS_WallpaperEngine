# Third-party source inventory

These directories contain external libraries. They are not relicensed by the
root Apache License 2.0.

| Directory | Version/revision | License file |
| --- | --- | --- |
| `lz4` | 1.10.0 library subset | `lz4/LICENSE.BSD-2-Clause` |
| `glm` | 0.9.9.8 | `glm/copying.txt` |
| `nlohmann_json` | 3.11.3 | `nlohmann_json/LICENSE.MIT` |
| `stb` | `f0569113c93ad095470c54bf34a17b36646bbbb5` | `stb/LICENSE` |
| `glslang` | `9fba00b655d79ef2fe6f05b459571bd3b1f119ea` | `glslang/LICENSE.txt` |
| `spirv-cross` | `ad4d02220b01c1800e5a4e6671d6d8ca8ab07783` | `spirv-cross/LICENSE` |

The glslang and SPIRV-Cross snapshots originated from the external-library
submodules used by the development build. Their repository metadata was not
copied; the exact revisions above are the provenance identifiers.

The glslang-generated parser contains the standard GNU Bison skeleton notice:
GPL-3.0-or-later with the Bison special exception. The exception expressly
permits the generated parser to be included in a larger work distributed under
terms of the larger work's choice. The complete text is retained in
`glslang/LICENSE.txt`; it does not apply GPL terms to project-authored code.
