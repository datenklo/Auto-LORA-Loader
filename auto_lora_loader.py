"""Auto LoRA Loader - a minimal ComfyUI custom node.

Scans the positive prompt for LoRA trigger words and loads every LoRA whose
trigger words appear in it. Trigger words and base model are taken from the
metadata maintained by ComfyUI-LoRA-Manager: the sidecar
``<model>.metadata.json`` (keys ``civitai.trainedWords`` and ``base_model``).
Fallbacks for unmanaged LoRAs: ``<model>.civitai.info``, then the safetensors
header (``trained_words``, ``ss_datasets.class_tokens``, rarest
``ss_tag_frequency`` word, ``modelspec.architecture``/``ss_base_model_version``).

No LoRA Manager code is imported - only its on-disk artifacts are read, so
the plugin keeps working across LoRA Manager versions.
"""

import json
import logging
import os
import re
import struct

LOG = logging.getLogger("AutoLoRA")

LORA_EXTS = (".safetensors", ".ckpt", ".pt", ".bin")
SIDECAR_SUFFIX = ".metadata.json"
CIVITAI_INFO_SUFFIX = ".civitai.info"

# Base model names (LoRA Manager / CivitAI / safetensors header) mapped to
# architecture families. Pony and Illustrious are SDXL-architecture derived
# and share SDXL LoRAs, so they form one family with SDXL.
_BASE_FAMILIES = (
    ("flux", "flux"),
    ("illustrious", "sdxl"),
    ("pony", "sdxl"),
    ("xl", "sdxl"),
    ("sdturbo", "sd3"),
    ("sd3", "sd3"),
    ("sd 3", "sd3"),
    ("3.5", "sd3"),
    ("hunyuan", "hunyuan"),
    ("civitai video", "hunyuan"),
    ("wan", "wan"),
    ("hidream", "hidream"),
    ("chroma", "chroma"),
    ("qwen image", "qwen-image"),
    ("sd2", "sd2"),
    ("sd 2", "sd2"),
    ("v2", "sd2"),
    ("sd1", "sd15"),
    ("sd 1", "sd15"),
    ("1.5", "sd15"),
    ("v1", "sd15"),
)


def _base_family(raw):
    """Map a base model string to a compatibility family, or None if unknown."""
    if not raw:
        return None
    s = str(raw).lower()
    for key, family in _BASE_FAMILIES:
        if key in s:
            return family
    return s.strip() or None


# ---------------------------------------------------------------- metadata

def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _read_safetensors_header(path):
    """Read the ``__metadata__`` block of a safetensors file (stdlib only)."""
    try:
        with open(path, "rb") as fh:
            size = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(size))
        meta = header.get("__metadata__")
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _lora_metadata(path):
    """Merge trigger words + base model from sidecar, civitai.info, header."""
    sidecar = _read_json(os.path.splitext(path)[0] + SIDECAR_SUFFIX)
    info = _read_json(os.path.splitext(path)[0] + CIVITAI_INFO_SUFFIX)
    header = _read_safetensors_header(path)
    version = info.get("version") if isinstance(info.get("version"), dict) else {}

    words = (
        (sidecar.get("civitai") or {}).get("trainedWords")
        or info.get("trainedWords")
        or version.get("trainedWords")
    )
    base = (
        sidecar.get("base_model")
        or info.get("baseModel")
        or version.get("baseModel")
        or header.get("ss_base_model_version")
        or header.get("modelspec.architecture")
    )

    if not words:
        words = _words_from_header(header)
    return [str(w) for w in words if str(w).strip()], base


def _words_from_header(header):
    """Best-effort trigger words from kohya-style trainer metadata."""
    words = []
    trained = header.get("trained_words")
    if trained:
        words.extend(t.strip() for t in str(trained).split(","))
    try:
        for entry in json.loads(header.get("ss_datasets", "[]")):
            for subset in entry.get("subsets") or []:
                tokens = subset.get("class_tokens")
                if tokens:
                    words.extend(t.strip() for t in str(tokens).split(","))
    except Exception:
        pass
    try:
        for dataset in json.loads(header.get("ss_tag_frequency", "{}")).values():
            if not isinstance(dataset, dict):
                continue
            # The rarest tag of a dataset is usually the activation word.
            rarest = sorted(dataset.items(), key=lambda kv: kv[1])[:3]
            words.extend(str(word) for word, _count in rarest)
    except Exception:
        pass
    return list(dict.fromkeys(words))


# ---------------------------------------------------------------- matching

def _matches(prompt_lower, trigger):
    phrase = " ".join(" ".join(str(trigger).lower().split(",")).split())
    if len(phrase) < 2:
        return False
    if " " in phrase:
        return phrase in " " + " ".join(prompt_lower.split()) + " "
    return re.search(r"(?<!\w)%s(?!\w)" % re.escape(phrase), prompt_lower) is not None


# ---------------------------------------------------------------- graph

def _link(value):
    """Return (source_node_id, slot) for an API-format link, else None."""
    if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int):
        return str(value[0]), value[1]
    return None


def _find_prompt_text(graph, node_id):
    """Follow the conditioning chain consuming our outputs; collect its text."""
    if not graph or node_id is None:
        return ""
    texts, seen = [], set()

    def walk(nid, depth):
        nid = str(nid)
        if nid in seen or depth > 8 or nid not in graph:
            return
        seen.add(nid)
        inputs = graph[nid].get("inputs") or {}
        for name, value in inputs.items():
            low = name.lower()
            src = _link(value)
            if src and ("condition" in low or low in ("positive", "cond", "conds")):
                walk(src[0], depth + 1)
            elif src and low in ("text", "value", "string", "prompt", "tokens"):
                walk(src[0], depth + 1)
            elif isinstance(value, str) and low in ("text", "value", "string", "prompt"):
                texts.append(value)

    consumers = set()
    for nid, node in graph.items():
        for name, value in (node.get("inputs") or {}).items():
            src = _link(value)
            if src and src[0] == str(node_id):
                consumers.add(nid)
                break
    for nid in consumers:
        inputs = graph[nid].get("inputs") or {}
        for name, value in inputs.items():
            low = name.lower()
            src = _link(value)
            if src and ("condition" in low or low in ("positive", "cond", "conds")):
                walk(src[0], 1)
    return ", ".join(t for t in texts if t.strip())


def _find_source_model(graph, node_id):
    """Walk the model chain upstream and return the loaded model filename."""
    if not graph or node_id is None:
        return None
    node = graph.get(str(node_id)) or {}
    value = (node.get("inputs") or {}).get("model")
    while True:
        src = _link(value)
        if not src:
            return None
        node = graph.get(src[0]) or {}
        inputs = node.get("inputs") or {}
        for key in ("ckpt_name", "unet_name", "model_name", "name", "ckpt"):
            candidate = inputs.get(key)
            if isinstance(candidate, str) and candidate.lower().endswith(LORA_EXTS):
                return candidate
        value = inputs.get("model")


# ---------------------------------------------------------------- node

class AutoLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
            },
            "optional": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Override: text to scan for trigger words. "
                        "Leave empty to read the positive prompt from the graph.",
                    },
                ),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "max_loras": ("INT", {"default": 6, "min": 1, "max": 20}),
            },
            "hidden": {"graph": "PROMPT", "node_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "loaded_loras", "trigger_words")
    FUNCTION = "apply_loras"
    CATEGORY = "loaders"
    DESCRIPTION = "Load LoRAs automatically whose trigger words appear in the positive prompt."

    def apply_loras(self, model, clip, prompt="", strength=1.0, max_loras=6,
                    graph=None, node_id=None):
        import folder_paths
        import nodes

        text = (prompt or "").strip() or _find_prompt_text(graph or {}, node_id)
        if not text:
            LOG.warning("[AutoLoRA] No prompt text found - no LoRAs loaded.")
            return (model, clip, "", "")

        family = None
        source = _find_source_model(graph or {}, node_id)
        if source:
            base = None
            for key in ("checkpoints", "diffusion_models", "unet", "loras"):
                try:
                    path = folder_paths.get_full_path(key, source)
                except Exception:
                    path = None
                if path:
                    _words, base = _lora_metadata(path)
                    break
            family = _base_family(base or source)

        candidates = []
        seen = set()
        for root in folder_paths.get_folder_paths("loras"):
            for dirpath, _dirs, files in os.walk(root):
                for name in files:
                    if not name.lower().endswith(LORA_EXTS):
                        continue
                    full = os.path.join(dirpath, name)
                    rel = os.path.relpath(full, root).replace(os.sep, "/")
                    if rel in seen:
                        continue
                    seen.add(rel)
                    words, base = _lora_metadata(full)
                    if not words:
                        continue
                    hits = [w for w in words if _matches(text.lower(), w)]
                    if not hits:
                        continue
                    fam = _base_family(base)
                    if family and fam and fam != family:
                        continue
                    candidates.append((len(hits), rel, fam, hits))

        candidates.sort(key=lambda c: (-c[0], c[1]))
        candidates = candidates[:max_loras]

        loader = nodes.LoraLoader()
        loaded, used = [], []
        for _hits_count, rel, _fam, hits in candidates:
            try:
                model, clip = loader.load_lora(model, clip, rel, strength, strength)
                loaded.append("<lora:%s:%s>" % (os.path.splitext(rel)[0], strength))
                used.extend(hits)
            except Exception as exc:
                LOG.warning("[AutoLoRA] skipped '%s' (incompatible?): %s", rel, exc)

        LOG.info("[AutoLoRA] base=%s loaded=%s", family or "unknown", loaded or "[]")
        return (
            model,
            clip,
            " ".join(loaded),
            ", ".join(dict.fromkeys(w for w in used)),
        )


NODE_CLASS_MAPPINGS = {"AutoLoRA": AutoLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"AutoLoRA": "Auto LoRA Loader"}
