import json, os, struct, sys, tempfile, types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

tmp = tempfile.mkdtemp(prefix="autolora_test_")
loras = os.path.join(tmp, "loras")
checkpoints = os.path.join(tmp, "checkpoints")
os.makedirs(os.path.join(loras, "styles"))
os.makedirs(checkpoints)

def touch(p):
    with open(p, "wb") as f:
        f.write(b"\x00" * 16)

def sidecar(model_path, data):
    with open(os.path.splitext(model_path)[0] + ".metadata.json", "w", encoding="utf-8") as f:
        json.dump(data, f)

def st_file(path, meta):
    header = json.dumps({"__metadata__": meta}).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)

# 1) manager-managed SDXL lora, two hits -> must load
a = os.path.join(loras, "styles", "style_a.safetensors"); touch(a)
sidecar(a, {"base_model": "SDXL 1.0", "civitai": {"trainedWords": ["astral", "cinematic", "old money"]}})

# 2) flux lora whose trigger IS in the prompt -> must be filtered by base model
m = os.path.join(loras, "mismatch_flux.safetensors"); touch(m)
sidecar(m, {"base_model": "Flux.1 D", "civitai": {"trainedWords": ["fluxstyle"]}})

# 3) unmanaged lora, header-only, unknown base -> must load (try pass), rarest tag trigger
u = os.path.join(loras, "unknown_hdr.safetensors")
st_file(u, {"ss_tag_frequency": json.dumps({"img": {"sky": 100, "lunaria": 2}})})

# 4) no trigger hit -> must not load
n = os.path.join(loras, "nohit.safetensors"); touch(n)
sidecar(n, {"base_model": "SDXL 1.0", "civitai": {"trainedWords": ["unrelated"]}})

# checkpoint with manager sidecar
ck = os.path.join(checkpoints, "illustriousXL.safetensors"); touch(ck)
sidecar(ck, {"base_model": "Illustrious"})

# --- fake comfy modules ---
fp = types.ModuleType("folder_paths")
fp.get_folder_paths = lambda key: [loras] if key == "loras" else [checkpoints]
def _full(key, name):
    base = loras if key == "loras" else checkpoints
    p = os.path.join(base, name)
    return p if os.path.exists(p) else None
fp.get_full_path = _full
sys.modules["folder_paths"] = fp

calls = []
nd = types.ModuleType("nodes")
class FakeLoraLoader:
    def load_lora(self, model, clip, lora_name, sm, sc):
        calls.append(lora_name)
        if "mismatch" in lora_name:
            raise RuntimeError("shape mismatch")
        return model, clip
nd.LoraLoader = FakeLoraLoader
sys.modules["nodes"] = nd

import logging; logging.basicConfig(level=logging.INFO)
import auto_lora_loader as mod

graph = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "illustriousXL.safetensors"}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "masterpiece, Astral style, cinematic look, old money outfit, fluxstyle, lunaria", "clip": ["1", 1]}},
    "9": {"class_type": "AutoLoRA", "inputs": {"model": ["1", 0], "clip": ["1", 1]}},
    "10": {"class_type": "KSampler", "inputs": {"model": ["9", 0], "clip": ["9", 1], "positive": ["5", 0], "negative": ["5", 0]}},
}

# graph helpers
t = mod._find_prompt_text(graph, "9")
assert "Astral" in t, t
ck_name = mod._find_source_model(graph, "9")
assert ck_name == "illustriousXL.safetensors", ck_name

model, clip, loaded, trig = mod.AutoLoRA().apply_loras("M", "C", graph=graph, node_id="9")
print("LOADED:", loaded)
print("TRIGGERS:", trig)
assert "styles/style_a" in loaded, loaded
assert "unknown_hdr" in loaded, loaded
assert "mismatch_flux" not in loaded and "nohit" not in loaded, loaded
assert "astral" in trig.lower() and "cinematic" in trig.lower() and "old money" in trig.lower()
assert sorted(calls) == sorted(["styles/style_a.safetensors", "unknown_hdr.safetensors"]), calls

# prompt override path
model, clip, loaded2, trig2 = mod.AutoLoRA().apply_loras("M", "C", prompt="purely fluxstyle things", graph=graph, node_id="9")
# flux lora matches the trigger but is filtered by base model -> nothing loads
assert loaded2 == "", loaded2
print("OVERRIDE:", loaded2)

# no graph, no prompt -> passthrough
model, clip, loaded3, _ = mod.AutoLoRA().apply_loras("M", "C")
assert loaded3 == ""
print("ALL ASSERTIONS PASSED")
