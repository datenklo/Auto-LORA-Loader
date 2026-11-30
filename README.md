# Auto LoRA Loader

A minimal ComfyUI custom node that loads LoRAs **by itself**: it reads the
positive prompt, finds LoRA trigger words inside it, and applies the matching
LoRAs - filtered to the base model actually loaded in the workflow.

Trigger words and base models come from the metadata that
[ComfyUI-LoRA-Manager](https://github.com/willmiao/ComfyUI-Lora-Manager)
maintains. This plugin **reads LoRA Manager's files, it does not import its
code** - so it stays working across LoRA Manager updates.

## How it works

1. **Prompt** - the node locates the positive conditioning chain that consumes
   its output and reads the prompt text from the graph. No wiring needed
   (an explicit `prompt` input can override this).
2. **Trigger words** - for every `.safetensors` LoRA under `models/loras`,
   trigger words are resolved in this order:
   | Source | File | Key |
   |---|---|---|
   | LoRA Manager sidecar (primary) | `<model>.metadata.json` | `civitai.trainedWords` |
   | CivitAI helper | `<model>.civitai.info` | `trainedWords` |
   | Safetensors header | inside the file | `trained_words`, `ss_datasets.class_tokens`, rarest `ss_tag_frequency` tags |
3. **Base model** - the node walks the `model` input upstream to the
   checkpoint/diffusion loader, resolves its base model (same metadata
   sources, key `base_model` / `baseModel` / `modelspec.architecture`), and
   only loads LoRAs of a compatible family. SDXL, Pony and Illustrious form
   one family. If the base model of a LoRA is unknown it is tried anyway and
   skipped with a log warning when loading fails.
4. LoRAs are ranked by number of matched trigger words, capped by `max_loras`,
   and loaded through ComfyUI's own `Load LoRA` implementation.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/datenklo/Auto-LORA-Loader.git
```

Restart ComfyUI. No Python dependencies beyond ComfyUI itself.

## Usage

Insert **Auto LoRA Loader** between your checkpoint loader and the sampler:

```
Load Checkpoint ──model──► Auto LoRA Loader ──model──► KSampler
        │                        ▲  (reads the positive prompt from the graph)
        └──clip──► CLIPTextEncode┘
```

- `strength` - model & CLIP strength applied to every auto-loaded LoRA.
- `max_loras` - safety cap for how many LoRAs may be applied.
- `prompt` - optional; if set, this text is scanned instead of the graph's
  positive prompt.
- Outputs `loaded_loras` (`<lora:name:strength>` syntax, readable by other
  nodes) and `trigger_words` (the words that actually matched) make each run
  auditable.

## Requirements & limits

- ComfyUI-LoRA-Manager is **recommended, not required**: LoRAs without
  sidecars fall back to `.civitai.info` / safetensors header metadata.
- Sidecars must sit next to the model file (LoRA Manager's default), not in a
  centralized metadata directory.
- Trigger matching is case-insensitive; single words match on word
  boundaries, multi-word triggers match as phrases.
- Checkpoints in `.ckpt` form have no readable header; their base model is
  inferred from the filename.

## Test

No test framework needed - the fake ComfyUI environment is simulated inline:

```
python tests/test_auto_lora.py
```

## License

MIT - see [LICENSE](LICENSE).
