"""Auto LoRA Loader package.

Importing this package installs the queue-time middleware in the ComfyUI
server (see auto_lora_loader._install). No nodes are registered - the plugin
only fills the widgets of existing Lora Manager nodes.
"""

from . import auto_lora_loader as _auto_lora_loader  # noqa: F401  (installs middleware)

# Frontend extension that mirrors applied fills into the node widgets.
WEB_DIRECTORY = "./web"

# No nodes; empty mappings keep the ComfyUI loader quiet about the package.
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["WEB_DIRECTORY", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
