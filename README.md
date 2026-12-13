# LayerLab

[Open LayerLab](https://layer-lab.manojvivek.dev) to explore how language models process tokens and use GPU memory.

- [Try the attention example](https://layer-lab.manojvivek.dev/#attention). Swap “river” for “savings” or block the clue to see what changes in the representation of “bank.”
- [Follow a token](https://layer-lab.manojvivek.dev/#flow) from its embedding through the transformer layers to the next prediction.
- [Compare architectures](https://layer-lab.manojvivek.dev/#explore/attention) and apply supported settings to the simulator.

The simulator runs in your browser. It uses precomputed Qwen3 token IDs, a small illustrative network, and scripted sample scores. Memory and timing estimates depend on the selected configuration and are not hardware benchmarks.

## Local development

Use Node.js 24 and npm. Run `npm ci` and then `npm run dev`. Run `npm test` for the simulation tests and `npm run build` to type-check and build the static site in `dist/`.

Made by [Manoj Vivek](https://manojvivek.dev).
