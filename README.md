# Auto LoRA Loader

A minimal ComfyUI plugin that scans your **positive prompt** for LoRA trigger
words and **automatically fills the Lora Manager nodes** in the queued
workflow with the matching LoRAs — filtered by base model and ranked by
CivitAI popularity. The plugin never loads LoRAs itself; the
[ComfyUI-LoRA-Manager](https://github.com/willmiao/ComfyUI-Lora-Manager)
nodes keep doing that, so their strengths, stacks and trigger-word features
stay intact.

## What it does

1. When a prompt is queued (`POST /prompt` — UI, API or workflow JSON), an
   aiohttp middleware inspects the queued graph.
2. For every LoRA node that **applies** LoRAs (see below), it follows the
   conditioning chain backwards to collect the positive prompt text and walks
   the model chain to identify the base model.
3. It scans every LoRA in `comfyui/models/loras/` for trigger words (see
   *Metadata sources*) and keeps only LoRAs compatible with the base model
   family (Pony/Illustrious count as SDXL, etc.).
4. **Best per trigger word:** if several LoRAs share a trigger word, only the
   most popular one is used — scored from the CivitAI counters stored in the
   Manager's metadata (`favCount` + `downloadCount` + `imgCount`). This
   mirrors what the Manager's search suggests when you type: the top hit for
   the word wins. LoRAs without stats are still used when they are the only
   match.
5. The node's `loras` list widget is filled with
   `[{name, strength, clipStrength, active, ...}]`, or its `lora_syntax`
   input with `<lora:name:strength>` strings — exactly the formats the
   Manager nodes parse. A small frontend extension mirrors the applied fills
   back into the widgets after the run starts, so the graph visibly shows
   what was used.

### The `AutoLoRA Trigger Words` node

Optional, and the only node this plugin registers. Wire its `model` input to
a Manager loader (in-line between loader and sampler, or as a side branch —
`model`/`clip` pass through untouched, it also outputs the active words as a
string).

- At every queue, the middleware writes the trigger words it matched into
  the node's clickable word list: `word → winning LoRA`, one row each.
- Click a row to switch the word off; on the next queue that word's LoRA is
  left out of the loader fill. Off words stay listed (grey, struck) while
  they still match, so you can switch them back on. Words that stop matching
  disappear.
- If a word's LoRA is switched off but another matching LoRA exists for a
  different word, that other LoRA still loads — the exclusion is per word,
  not per LoRA. Switch everything off and the loader genuinely gets an empty
  list; that is taken as intent, not as "no match".

### Which nodes are filled

Target nodes are detected **by capability, not by type name**: the node's
class must return `MODEL` and declare a `loras` or `lora_syntax` input.

- Filled: `Lora Loader (LoraManager)` (`loras` list),
  `LoRA Text Loader (LoraManager)` (`lora_syntax`), and any future class with
  the same shape.
- Skipped on purpose: stackers, cyclers and pools (`LORA_STACK` /
  `POOL_CONFIG` outputs) — filling those would apply LoRAs twice through the
  loader they feed.

### Guard rails

- A `lora_syntax` input that is **linked** to another node is never
  overwritten — wiring wins over auto-fill.
- Your tuned strengths survive: entries with the same name keep their
  previous `strength`/`clipStrength` across repeated queues.
- No trigger match → the node's existing configuration is left untouched.
- The middleware never breaks queueing: on any internal error the prompt
  passes through unmodified (a warning is logged).

## Metadata sources

Trigger words and base models are read from the artifacts ComfyUI-LoRA-Manager
maintains — no Manager code is imported, so this survives Manager updates:

| Source | File | Keys |
|---|---|---|
| Manager sidecar | `<model>.safetensors.metadata.json` | `civitai.trainedWords`, `base_model`, `civitai.model.stats` |
| CivitAI download info | `<model>.civitai.info` | `trainedWords`, `baseModel`, counters |
| safetensors header | inside the model file | `trained_words`, `ss_datasets.class_tokens`, rarest `ss_tag_frequency` word, `modelspec.architecture` |

Base model names are normalised to architecture families
(`sdxl`/`pony`/`illustrious` → SDXL, `flux1` → Flux, `sd_1.5` → SD 1.5, ...).
A LoRA with an unknown or missing base model is treated as compatible.

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/datenklo/Auto-LORA-Loader.git
# restart ComfyUI
```

Requires ComfyUI-LoRA-Manager to be installed (its nodes are the ones being
filled). Watch the console for `[AutoLoRA] auto-fill middleware installed`
and `[AutoLoRA] filled node <id> (<class>) with [...]` on every queue.

## Test

The test simulates the ComfyUI environment inline (temp LoRA library with
sidecars, stub `folder_paths`/`nodes`, API-format graph) — no ComfyUI install
needed:

```
python tests/test_auto_lora.py
```

## Limitations

- The middleware hooks `POST /prompt` through ComfyUI's internal aiohttp app
  (`server.PromptServer`). That is not a public API; if an update moves it,
  the plugin logs a warning and stays inert rather than breaking anything.
- Popularity scores are only as fresh as the Manager's cached metadata —
  refresh entries in the Manager to update CivitAI counters.
- Not yet verified against a live ComfyUI + Lora Manager instance; the
  inline test covers the graph logic only.

## License

MIT
