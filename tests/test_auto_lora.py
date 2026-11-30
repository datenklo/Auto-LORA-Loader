"""Self-contained smoke test for the auto-fill middleware logic.

Simulates the ComfyUI environment inline: a temp LoRA library with Lora
Manager sidecars, stub folder_paths/nodes modules and an API-format graph
with Manager-like loader classes. Run: python tests/test_auto_lora.py
"""

import json
import os
import struct
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- fixtures

def make_library(root):
    loras = os.path.join(root, "loras")
    os.makedirs(os.path.join(loras, "styles"))

    def touch(path):
        with open(path, "wb") as fh:
            fh.write(b"\x00")

    # sidecar-managed LoRA, SDXL family, no popularity stats
    a = os.path.join(loras, "styles", "style_a.safetensors")
    touch(a)
    with open(os.path.splitext(a)[0] + ".metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"base_model": "SDXL 1.0",
                   "civitai": {"trainedWords": ["astral", "cinematic", "old money"]}}, fh)

    # same trigger words, same family, big CivitAI stats -> must win every word
    b = os.path.join(loras, "styles", "style_b.safetensors")
    touch(b)
    with open(os.path.splitext(b)[0] + ".metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"base_model": "Illustrious",
                   "civitai": {"trainedWords": ["astral", "cinematic", "old money"],
                               "model": {"stats": {"favCount": 9000,
                                                   "downloadCount": 40000,
                                                   "imgCount": 1200}}}}, fh)

    # wrong family (Flux) - must never be considered for an SDXL chain
    f = os.path.join(loras, "mismatch_flux.safetensors")
    touch(f)
    with open(os.path.splitext(f)[0] + ".metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"base_model": "Flux.1 D", "civitai": {"trainedWords": ["astral"]}}, fh)

    # header-only LoRA: real safetensors header, trained_words=lunaria
    u = os.path.join(loras, "unknown_hdr.safetensors")
    header = json.dumps({"__metadata__": {"trained_words": "lunaria"}}).encode("utf-8")
    with open(u, "wb") as fh:
        fh.write(struct.pack("<Q", len(header)))
        fh.write(header)

    ckpts = os.path.join(root, "checkpoints")
    os.makedirs(ckpts, exist_ok=True)
    touch(os.path.join(ckpts, "illustriousXL.safetensors"))
    return loras, ckpts


# ---------------------------------------------------------------- stubs

def install_stubs(loras, ckpts):
    fp = types.ModuleType("folder_paths")
    fp.get_folder_paths = lambda key: [loras] if key == "loras" else [ckpts]

    def get_full_path(key, name):
        base = loras if key == "loras" else ckpts
        path = os.path.join(base, name.replace("/", os.sep))
        return path if os.path.isfile(path) else None

    fp.get_full_path = get_full_path
    fp.get_main_path = lambda: loras
    sys.modules["folder_paths"] = fp

    class FakeLoaderLM:            # stands in for "Lora Loader (LoraManager)"
        RETURN_TYPES = ("MODEL", "CLIP", "STRING", "STRING")
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",)},
                    "optional": {"clip": ("CLIP",),
                                 "loras": ("LORAS", {"default": []})}}

    class FakeTextLoaderLM:        # stands in for "LoRA Text Loader (LoraManager)"
        RETURN_TYPES = ("MODEL", "CLIP", "STRING", "STRING")
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"model": ("MODEL",), "lora_syntax": ("STRING",)}}

    class FakeStackerLM:           # must NOT be auto-filled (LORA_STACK output)
        RETURN_TYPES = ("LORA_STACK", "STRING", "STRING")
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"loras": ("LORAS", {})}}

    nd = types.ModuleType("nodes")
    nd.NODE_CLASS_MAPPINGS = {
        "Lora Loader (LoraManager)": FakeLoaderLM,
        "LoRA Text Loader (LoraManager)": FakeTextLoaderLM,
        "Lora Stacker (LoraManager)": FakeStackerLM,
    }
    sys.modules["nodes"] = nd


# ---------------------------------------------------------------- graph

def make_graph():
    return {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "illustriousXL.safetensors"}},
        "5": {"class_type": "CLIPTextEncode",
              "inputs": {"text": "masterpiece, Astral style, cinematic look, "
                                 "old money outfit, fluxstyle, lunaria",
                         "clip": ["1", 1]}},
        "9": {"class_type": "Lora Loader (LoraManager)",
              "inputs": {"model": ["1", 0], "clip": ["1", 1],
                         "loras": [{"name": "styles/style_b", "strength": 0.42,
                                    "clipStrength": 0.35, "active": True},
                                   {"name": "styles/style_a", "strength": 0.9,
                                    "clipStrength": 0.9, "active": True}]}},
        "11": {"class_type": "LoRA Text Loader (LoraManager)",
               "inputs": {"model": ["9", 0], "lora_syntax": ""}},
        "12": {"class_type": "Lora Stacker (LoraManager)", "inputs": {"loras": []}},
        "10": {"class_type": "KSampler",
               "inputs": {"model": ["9", 0], "clip": ["9", 1],
                          "positive": ["5", 0], "negative": ["5", 0], "seed": 1}},
        "13": {"class_type": "KSampler",
               "inputs": {"model": ["11", 0], "clip": ["11", 1],
                          "positive": ["5", 0], "negative": ["5", 0], "seed": 2}},
    }


# ---------------------------------------------------------------- run

def main():
    tmp = tempfile.mkdtemp(prefix="autolora_")
    loras, ckpts = make_library(tmp)
    install_stubs(loras, ckpts)
    sys.path.insert(0, REPO)

    import auto_lora_loader as m

    graph = make_graph()
    fills = m.fill_lora_manager_nodes(graph)

    # both loader nodes filled, stacker untouched
    assert set(fills) == {"9", "11"}, fills
    assert graph["12"]["inputs"]["loras"] == []

    e9 = graph["9"]["inputs"]["loras"]
    names = [e["name"] for e in e9]
    # popularity decides: style_b wins astral/cinematic/old money for style_a;
    # unknown_hdr owns lunaria; mismatch_flux filtered by family.
    assert names == ["styles/style_b", "unknown_hdr"], names
    # tuned strengths from the previous list survive
    assert e9[0]["strength"] == 0.42 and e9[0]["clipStrength"] == 0.35, e9[0]
    assert e9[1]["strength"] == 1.0, e9[1]

    assert graph["11"]["inputs"]["lora_syntax"] == \
        "<lora:styles/style_b:1.0> <lora:unknown_hdr:1.0>", graph["11"]["inputs"]

    # idempotent: a second queue keeps the same list and strengths
    m.fill_lora_manager_nodes(graph)
    assert [e["name"] for e in graph["9"]["inputs"]["loras"]] == names
    assert graph["9"]["inputs"]["loras"][0]["strength"] == 0.42

    # linked inputs are never overwritten
    graph2 = make_graph()
    graph2["9"]["inputs"]["loras"] = ["77", 0]
    before = graph2["9"]["inputs"]["loras"]
    m.fill_lora_manager_nodes(graph2)
    assert graph2["9"]["inputs"]["loras"] == before

    # no conditioning consumer -> no prompt text -> nothing filled
    graph3 = make_graph()
    del graph3["10"]
    del graph3["13"]
    fills3 = m.fill_lora_manager_nodes(graph3)
    assert fills3 == {}, fills3
    assert graph3["9"]["inputs"]["loras"][0]["name"] == "styles/style_b"

    # prompt-less library sanity: helper-level popularity parsing
    _w, _b, payloads = m._lora_metadata(os.path.join(loras, "styles", "style_b.safetensors"))
    assert m._popularity(payloads) == 9000 + 40000 + 1200
    assert m._popularity([{}]) == 0

    # filter node: attached to the loader, words already switched off in a
    # previous queue -> those words' LoRAs are dropped from the fill
    g6 = make_graph()
    g6["10"]["inputs"]["model"] = ["14", 0]      # filter sits in the data path
    g6["10"]["inputs"]["clip"] = ["14", 1]
    g6["14"] = {"class_type": "AutoLoRA Trigger Words", "inputs": {
        "model": ["9", 0],
        "words": [
            {"word": "astral", "lora": "styles/style_b", "on": False},
            {"word": "cinematic", "lora": "styles/style_b", "on": False},
            {"word": "old money", "lora": "styles/style_b", "on": False},
            {"word": "lunaria", "lora": "unknown_hdr", "on": True},
        ]}}
    fills6 = m.fill_lora_manager_nodes(g6)
    assert [e["name"] for e in fills6["9"]] == ["unknown_hdr"], fills6["9"]
    assert g6["14"]["inputs"]["words"] == [
        {"word": "astral", "lora": "styles/style_b", "on": False},
        {"word": "cinematic", "lora": "styles/style_b", "on": False},
        {"word": "old money", "lora": "styles/style_b", "on": False},
        {"word": "lunaria", "lora": "unknown_hdr", "on": True},
    ], g6["14"]["inputs"]["words"]
    assert fills6["14"] == g6["14"]["inputs"]["words"]

    # partial toggling: only astral off -> style_b stays (via cinematic/old money),
    # the view lists all matched words with astral marked off
    g7 = make_graph()
    g7["14"] = {"class_type": "AutoLoRA Trigger Words", "inputs": {
        "model": ["9", 0],
        "words": [{"word": "astral", "lora": "styles/style_a", "on": False}]}}
    fills7 = m.fill_lora_manager_nodes(g7)
    assert [e["name"] for e in fills7["9"]] == ["styles/style_b", "unknown_hdr"]
    view7 = {w["word"]: w for w in fills7["14"]}
    assert set(view7) == {"astral", "cinematic", "old money", "lunaria"}
    assert view7["astral"]["on"] is False
    assert view7["cinematic"]["on"] is True
    # the reported lora is the current winner, not the stale one from the widget
    assert view7["astral"]["lora"] == "styles/style_b", view7["astral"]

    # filter not linked to the loader -> ignored entirely
    g8 = make_graph()
    g8["14"] = {"class_type": "AutoLoRA Trigger Words", "inputs": {"words": [
        {"word": "astral", "lora": "x", "on": False},
        {"word": "cinematic", "lora": "x", "on": False},
        {"word": "old money", "lora": "x", "on": False}]}}
    fills8 = m.fill_lora_manager_nodes(g8)
    assert [e["name"] for e in fills8["9"]] == ["styles/style_b", "unknown_hdr"]
    assert "14" not in fills8

    # node itself: model/clip pass through, active words joined for output
    model_obj, clip_obj = object(), object()
    out = m.AutoLoRAFilter().passthrough(model_obj, clip_obj,
                                         [{"word": "a", "on": True},
                                          {"word": "b", "on": False},
                                          {"word": "c"}])
    assert out == (model_obj, clip_obj, "a, c"), out
    out_str = m.AutoLoRAFilter().passthrough(model_obj,
                                             words='[{"word": "z", "on": true}]')
    assert out_str[2] == "z"

    # package surface: __init__ must actually export the node (a later empty
    # NODE_CLASS_MAPPINGS assignment silently killed the registration once)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "autolora_pkg", os.path.join(REPO, "__init__.py"),
        submodule_search_locations=[REPO])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["autolora_pkg"] = pkg
    spec.loader.exec_module(pkg)
    assert "AutoLoRA Trigger Words" in pkg.NODE_CLASS_MAPPINGS
    # identity would fail: the package re-imports auto_lora_loader under its
    # own name, so compare the class surface instead of the object
    cls = pkg.NODE_CLASS_MAPPINGS["AutoLoRA Trigger Words"]
    assert cls.__name__ == "AutoLoRAFilter" and cls.FUNCTION == "passthrough"
    assert "AutoLoRA Trigger Words" in pkg.NODE_DISPLAY_NAME_MAPPINGS

    print("ALL ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
