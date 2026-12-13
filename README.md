# LayerLab

[Open LayerLab](https://layer-lab.manojvivek.dev) to explore how language models process tokens and use GPU memory.

- [Try the attention example](https://layer-lab.manojvivek.dev/#attention). Swap “river” for “savings” or block the clue to see what changes in the representation of “bank.”
- [Follow a token](https://layer-lab.manojvivek.dev/#flow) from its embedding through the transformer layers to the next prediction.
- [Race two setups](https://layer-lab.manojvivek.dev/#race) on the same prompt. Follow token arrivals on a shared clock or match output positions to compare elapsed time. The race uses warm inference estimates and approximates individual layer timing within each pass.
- [Compare architectures](https://layer-lab.manojvivek.dev/#explore/attention) and apply supported settings to the simulator.

The simulator runs in your browser. It uses precomputed Qwen3 token IDs, a small illustrative network, and scripted sample scores. Memory and timing estimates depend on the selected configuration and are not hardware benchmarks.

## Compare Qwen4 downloads

[Open MLX 4-bit on a 64 GB M4 Max](https://layer-lab.manojvivek.dev/?variant=MLX+4-bit&hardware=M4+Max). Select **Compare**, change **Variant** or **Hardware**, then click a row in **Weights** to follow a group of parameters through compression and memory placement. The n-gram table can stay in memory or on SSD. MTP loads a separate draft layer.

The named presets use a December 2026 snapshot of [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) and [MLX](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/tree/main) file metadata. LayerLab sums the packed sizes of routed experts, other core tensors, the n-gram table and the draft layer. Individual layers and experts use group averages for offloading and transfers. Download sizes include file headers and bundled extras such as the MLX vision encoder. The simulator loads text weights only.

The [M4 Max preset](https://support.apple.com/en-us/121553) uses the 40-core GPU configuration. It counts a single shared memory pool, with no PCIe weight upload. The capacity estimate omits memory used by macOS and other apps, disk page caching and SSD lookup latency. Hardware and format selectors can be combined for hypothetical memory comparisons. Check your inference engine for format support.

## Local development

Use Node.js 24 and npm. Run `npm ci` and then `npm run dev`. Run `npm test` for the simulation tests and `npm run build` to type-check and build the static site in `dist/`.

Made by [Manoj Vivek](https://manojvivek.dev).
