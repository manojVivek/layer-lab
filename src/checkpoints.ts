// Unsloth Qwen4-35B-A3B, Dec 2026. Bytes from GGUF tensor offsets and
// safetensors data_offsets. Download includes file headers and bundled extras.
// GGUF https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main
// MLX https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/tree/main
export const backbone = 35_037_607_040
export const tableParams = 20_480_458_752
export const draftParams = 858_624_768
export const routedParams = 40 * 256 * 3 * 2048 * 512

function gguf(
  name: string,
  download: number,
  routed: number,
  embed: number,
  head: number,
  table: number,
  draft: number,
) {
  return {
    name,
    download,
    routed,
    embed,
    head,
    table,
    draft,
    rest: 2_020_020_736,
    vision: 0,
    url: 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/' + name,
  }
}
export const checkpoints = [
  {
    name: 'MLX 4-bit',
    download: 35_463_045_802,
    routed: 19_461_570_560,
    embed: 540_344_320,
    head: 540_344_320,
    rest: 1_942_519_040,
    table: 11_520_258_328,
    draft: 543_714_944,
    vision: 893_142_496,
    url: 'https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/tree/main',
  },
  gguf('UD-Q3_K_XL', 30_881_001_760, 16_139_681_792, 286_064_640, 417_177_600, 11_520_258_048, 486_792_192),
  gguf('UD-Q4_K_M', 35_184_587_040, 20_149_436_416, 349_634_560, 540_344_320, 11_520_258_048, 593_886_208),
  gguf('UD-Q4_K_XL', 36_239_364_384, 21_390_950_400, 286_064_640, 417_177_600, 11_520_258_048, 593_886_208),
  gguf('UD-Q5_K_XL', 43_198_980_896, 24_142_413_824, 417_177_600, 540_344_320, 15_360_344_064, 707_673_600),
  gguf('UD-Q6_K_XL', 52_211_487_008, 26_424_115_200, 540_344_320, 540_344_320, 21_760_487_424, 915_168_256),
]
export const downloadSize = (bytes: number) => (bytes / 1e9).toFixed(1) + ' GB'
