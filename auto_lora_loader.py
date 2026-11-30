"""Auto LoRA Loader - a minimal ComfyUI plugin.

Scans the positive prompt for LoRA trigger words and automatically FILLS the
LoRA widgets of Lora Manager nodes in the queued workflow. The plugin does not
load LoRAs itself - the Manager nodes do that, keeping their strengths, stack
and trigger-word features intact:

  - "Lora Loader (LoraManager)" gets its ``loras`` widget list filled.
    (Verified in the Manager source: that node reads the list widget; its
    text widget is a search box and is discarded at runtime.)
  - Nodes with a ``lora_syntax`` input (e.g. "LoRA Text Loader (LoraManager)")
    get the syntax string ``<lora:name:strength> ...`` when the input is not
    already linked.

Target nodes are detected by capability, not by hard-coded type names: a node
is filled when its class declares a ``loras`` or ``lora_syntax`` input AND its
outputs contain MODEL. Stackers, cyclers and pools (LORA_STACK / POOL_CONFIG
outputs) are deliberately skipped - filling those would apply LoRAs twice.

Selection: when several LoRAs share a trigger word, only the most popular one
is filled per word - popularity is scored from the CivitAI stats the Manager
stores (favCount + downloadCount + imgCount from the sidecar ``civitai``
block or ``<model>.civitai.info``). LoRAs without stats lose against LoRAs
with stats but are still used when they are the only match for a word.

Mechanism: an aiohttp middleware on POST /prompt rewrites the queued graph
before execution; a small frontend extension mirrors the result into the
widgets so the graph visibly shows what was applied.

Trigger words and base models come from the metadata maintained by
ComfyUI-LoRA-Manager: the sidecar ``<model>.metadata.json`` (keys
``civitai.trainedWords`` and ``base_model``). Fallbacks for unmanaged LoRAs:
``<model>.civitai.info``, then the safetensors header (``trained_words``,
``ss_datasets.class_tokens``, rarest ``ss_tag_frequency`` word,
``modelspec.architecture``/``ss_base_model_version``).

No LoRA Manager code is imported - only its on-disk artifacts are read, so
the plugin keeps working across LoRA Manager versions.
"""

import json
import logging
import os
import re
import struct
from collections import OrderedDict

import folder_paths
import nodes as comfy_nodes

LOG = logging.getLogger("AutoLoRA")

LORA_EXTS = (".safetensors", ".ckpt", ".pt", ".bin")
SIDECAR_SUFFIX = ".metadata.json"
CIVITAI_INFO_SUFFIX = ".civitai.info"

#: number of recent prompt_ids for which applied fills are remembered (UI mirror)
_STATE_MAX = 8

#: CivitAI stat keys used for the popularity score
_POP_KEYS = ("favCount", "downloadCount", "imgCount", "ratingCount")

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
    """Trigger words, base model and popularity stats from sidecar/info/header.

    Returns (words, base_model_raw, civitai_payloads) where civitai_payloads
    is a list of dicts to scan for CivitAI counters (sidecar ``civitai``
    block and the ``.civitai.info`` file).
    """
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
    payloads = [p for p in (sidecar.get("civitai"), info) if isinstance(p, dict)]
    return [str(w) for w in words if str(w).strip()], base, payloads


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


def _popularity(payloads):
    """Sum of CivitAI counters found in the metadata payloads (0 if none)."""
    seen = {}
    for payload in payloads:
        model = payload.get("model") if isinstance(payload.get("model"), dict) else {}
        model_stats = model.get("stats") if isinstance(model.get("stats"), dict) else {}
        for source in (payload, payload.get("stats"), model, model_stats):
            if not isinstance(source, dict):
                continue
            for key in _POP_KEYS:
                value = source.get(key)
                if isinstance(value, (int, float)):
                    seen[key] = max(seen.get(key, 0), value)
    return sum(seen.values())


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
    """Return (source_node_id, slot) for an API-format link, else None.

    A widget value that happens to be a list (e.g. the Manager's ``loras``
    list of dicts) is NOT a link: only [id-or-name, int-slot] counts.
    """
    if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[1], int):
        return str(value[0]), value[1]
    return None


def _find_prompt_text(graph, node_id):
    """Follow the conditioning chain consuming this node's outputs; collect text."""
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
    pending = [str(node_id)]
    visited = {str(node_id)}
    while pending:  # transitive: filter nodes may sit between loader and sampler
        cur = pending.pop()
        for nid, node in graph.items():
            if nid in visited:
                continue
            for value in (node.get("inputs") or {}).values():
                src = _link(value)
                if src and src[0] == cur:
                    visited.add(nid)
                    consumers.add(nid)
                    pending.append(nid)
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


# ---------------------------------------------------------------- library

def _widget_name(rel_path):
    """Name form the Manager resolves: relative path, '/' separators, no ext."""
    return os.path.splitext((rel_path or "").replace(os.sep, "/"))[0]


def _iter_loras():
    """Yield (rel_path, trigger_words, family, popularity) per LoRA with words."""
    seen = set()
    for root in folder_paths.get_folder_paths("loras"):
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if not name.lower().endswith(LORA_EXTS):
                    continue
                full = os.path.join(dirpath, name)
                key = os.path.normcase(os.path.abspath(full))
                if key in seen:
                    continue
                seen.add(key)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                words, base, payloads = _lora_metadata(full)
                if not words:
                    continue
                yield rel, words, _base_family(base), _popularity(payloads)


def _match_words(graph, node_id):
    """(best_for_word, scores) for one loader node.

    best_for_word maps each trigger word found in the prompt to the most
    popular LoRA covering it (score, rel_path) - mirroring how CivitAI
    presents the top hit for a search. scores maps rel -> popularity.
    Empty dicts when no prompt text is reachable.
    """
    text = (_find_prompt_text(graph, node_id) or "").lower()
    if not text:
        return {}, {}
    source = _find_source_model(graph, node_id)
    family = None
    if source:
        base = None
        for key in ("checkpoints", "diffusion_models", "unet", "loras"):
            try:
                path = folder_paths.get_full_path(key, source)
            except Exception:
                path = None
            if path:
                _words, base, _payloads = _lora_metadata(path)
                break
        family = _base_family(base or source)

    best_for_word = {}  # trigger word -> (score, rel)
    scores = {}         # rel -> popularity
    for rel, words, fam, score in _iter_loras():
        if family and fam and fam != family:
            continue
        hits = [w for w in words if _matches(text, w)]
        if not hits:
            continue
        scores[rel] = score
        for word in hits:
            prev = best_for_word.get(word)
            if prev is None or (score, -len(rel)) > (prev[0], -len(prev[1])):
                best_for_word[word] = (score, rel)
    return best_for_word, scores


def _entries_from_words(best_for_word, scores):
    """[(widget_name, hits, score)] sorted by hit count, popularity, name."""
    per_rel_hits = {}
    for word, (score, rel) in best_for_word.items():
        per_rel_hits[rel] = per_rel_hits.get(rel, 0) + 1
    out = [(_widget_name(rel), hits, scores.get(rel, 0))
           for rel, hits in per_rel_hits.items()]
    out.sort(key=lambda m: (-m[1], -m[2], m[0]))
    return out


# ---------------------------------------------------------------- filling

def _fills_for_class(class_type):
    """Return (has_loras, has_syntax) for classes that APPLY LoRAs, else None.

    Capability-based detection: the class must return MODEL. Stackers,
    cyclers and pools are skipped on purpose - filling them would apply
    the same LoRAs twice through the loader they feed.
    """
    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(class_type)
    if cls is None:
        return None
    if "MODEL" not in (getattr(cls, "RETURN_TYPES", None) or ()):
        return None
    try:
        spec = cls.INPUT_TYPES()
    except Exception:
        return None
    required = spec.get("required", {}) or {}
    optional = spec.get("optional", {}) or {}
    has_loras = "loras" in required or "loras" in optional
    has_syntax = "lora_syntax" in required or "lora_syntax" in optional
    if not (has_loras or has_syntax):
        return None
    return has_loras, has_syntax


FILTER_CLASS = "AutoLoRA Trigger Words"


def _filter_nodes_for(graph, loader_id):
    """Node ids of trigger-word filter nodes whose model input is this loader."""
    out = []
    for nid, node in graph.items():
        if node.get("class_type") != FILTER_CLASS:
            continue
        src = _link((node.get("inputs") or {}).get("model"))
        if src and src[0] == str(loader_id):
            out.append(nid)
    return out


def _word_view(best_for_word, scores, fids, graph):
    """Widget list for the filter nodes; keeps the user's on/off state.

    A word that is switched off stays in the list (marked off) as long as it
    still matches, so the user can switch it back on. Words that stopped
    matching disappear from the list.
    """
    old_on = {}
    for fid in fids:
        for item in (graph[fid].get("inputs") or {}).get("words") or []:
            if isinstance(item, dict) and item.get("word"):
                key = str(item["word"])
                old_on[key] = old_on.get(key, True) and bool(item.get("on", True))
    view = [{"word": w, "lora": _widget_name(rel), "on": old_on.get(w, True)}
            for w, (_score, rel) in best_for_word.items()]
    view.sort(key=lambda d: (d["lora"], d["word"]))
    return view, old_on


def fill_lora_manager_nodes(graph):
    """Fill Manager loader nodes in a queued prompt graph, in place.

    Returns {node_id: applied_value} for nodes that were written - loader
    nodes carry their LoRA entry list, trigger-word filter nodes their word
    list. Rules:
      - the list is replaced only when triggers matched - without matches a
        user-configured list survives;
      - strengths of same-name entries from the previous list are preserved,
        so tuned strengths survive repeated queues;
      - linked inputs are never touched - wiring wins over auto-fill;
      - words switched off in a "AutoLoRA Trigger Words" node attached to the
        loader are dropped from the fill (all off -> empty list, by intent).
    """
    fills = {}
    for nid, node in graph.items():
        accept = _fills_for_class(node.get("class_type", ""))
        if not accept:
            continue
        has_loras, has_syntax = accept
        inputs = node.setdefault("inputs", {})
        need_loras = has_loras and _link(inputs.get("loras")) is None
        need_syntax = has_syntax and _link(inputs.get("lora_syntax")) is None
        if not (need_loras or need_syntax):
            continue

        best_for_word, scores = _match_words(graph, nid)
        if not best_for_word:
            continue

        fids = _filter_nodes_for(graph, nid)
        if fids:
            view, old_on = _word_view(best_for_word, scores, fids, graph)
            active = {w: v for w, v in best_for_word.items()
                      if old_on.get(w, True)}
        else:
            view, active = [], best_for_word
        matches = _entries_from_words(active, scores)

        old_strengths = {}
        old = inputs.get("loras")
        if isinstance(old, list):
            for entry in old:
                if isinstance(entry, dict) and entry.get("name"):
                    key = _widget_name(entry["name"])
                    strength = entry.get("strength", 1.0)
                    old_strengths[key] = (strength, entry.get("clipStrength", strength))

        names = [name for name, _hits, _score in matches]
        entries = []
        for name in names:
            strength, clip_strength = old_strengths.get(name, (1.0, 1.0))
            entries.append({
                "name": name,
                "strength": strength,
                "clipStrength": clip_strength,
                "active": True,
                "locked": False,
                "expanded": False,
                "lbw": None,
            })
        if need_loras:
            inputs["loras"] = entries
        if need_syntax:
            inputs["lora_syntax"] = " ".join(
                "<lora:%s:%s>" % (n, old_strengths.get(n, (1.0, 1.0))[0]) for n in names)
        fills[nid] = entries
        dropped = sorted(item["word"] for item in view if not item["on"])
        LOG.info("[AutoLoRA] filled node %s (%s) with %s%s", nid,
                 node.get("class_type", "?"), names,
                 " (dropped: %s)" % ", ".join(dropped) if dropped else "")
        for fid in fids:
            graph[fid].setdefault("inputs", {})["words"] = view
            fills[fid] = view
    return fills


# ---------------------------------------------------------------- node

class AutoLoRAFilter:
    """Shows the trigger words the auto-fill detected for a LoRA loader.

    Wire its model input to the loader it belongs to (optionally in-line
    between loader and sampler - model/clip pass through untouched). The
    words widget is filled at queue time by the middleware; click a word in
    the widget to switch it off, and its LoRA is dropped from the next fill.
    """

    CATEGORY = "Auto LoRA Loader"
    DESCRIPTION = ("Lists the trigger words the auto-fill matched for the "
                   "LoRA loader its model input comes from. Click a word to "
                   "toggle it off - its LoRA is left out of the next queue.")
    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("model", "clip", "trigger_words")
    FUNCTION = "passthrough"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)},
                "optional": {"clip": ("CLIP",),
                             "words": ("AUTOLORA_WORDS", {"default": []})}}

    def passthrough(self, model, clip=None, words=None):
        if isinstance(words, str):  # tolerate a JSON-stringified widget
            try:
                words = json.loads(words)
            except Exception:
                words = []
        active = [str(item["word"]) for item in (words or [])
                  if isinstance(item, dict) and item.get("word")
                  and item.get("on", True)]
        return (model, clip, ", ".join(active))


# ---------------------------------------------------------------- server

_last_fills = OrderedDict()  # prompt_id -> fills, newest last


def _remember(prompt_id, fills):
    if not prompt_id:
        return
    _last_fills[prompt_id] = fills
    while len(_last_fills) > _STATE_MAX:
        _last_fills.popitem(last=False)


async def auto_fill_middleware(request, handler):
    """Rewrite POST /prompt so Manager loader nodes arrive pre-filled."""
    try:
        if request.method == "POST" and request.path.rstrip("/").endswith("/prompt"):
            body = await request.json()
            graph = body.get("prompt") if isinstance(body, dict) else None
            if isinstance(graph, dict):
                fills = fill_lora_manager_nodes(graph)
                if fills:
                    _remember(str(body.get("prompt_id") or ""), fills)
                    request._read_bytes = json.dumps(body).encode("utf-8")
    except Exception as exc:  # never break queueing over auto-fill
        LOG.warning("[AutoLoRA] auto-fill skipped: %s", exc)
    return await handler(request)


_web = None


async def _state_handler(request):
    fills = _last_fills.get(request.query.get("prompt_id", ""), {})
    return _web.json_response({"fills": fills})


def _install():
    """Register middleware + UI-mirror endpoint on the ComfyUI server.

    main.py imports custom nodes (line ~611) before starting the web server
    (setup ~line 657), so the app exists but has not started yet - adding a
    middleware at this point is still allowed.
    """
    global _web
    try:
        from server import PromptServer
        from aiohttp import web
    except Exception:
        return  # not running inside ComfyUI (unit test)
    _web = web
    app = getattr(PromptServer.instance, "app", None)
    if app is None:
        LOG.warning("[AutoLoRA] server app not available, auto-fill disabled")
        return
    try:
        # aiohttp only treats the function as a (request, handler) middleware
        # when it carries the web.middleware marker - undecorated it is called
        # as an old-style factory with (app, handler) and breaks every request.
        app.middlewares.append(web.middleware(auto_fill_middleware))
        for prefix in ("/auto_lora", "/api/auto_lora"):
            app.router.add_get(prefix + "/state", _state_handler)
        LOG.info("[AutoLoRA] auto-fill middleware installed")
    except Exception as exc:
        LOG.warning("[AutoLoRA] could not install middleware: %s", exc)


_install()
