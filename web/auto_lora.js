// Auto LoRA Loader - UI mirror only.
//
// The actual auto-fill happens server-side (middleware on POST /prompt),
// so queued workflows and API calls behave identically. This extension
// just mirrors the applied fills back into the Lora Manager widgets after
// a queue starts, so the graph visibly shows which LoRAs were used.

import { app, api } from "../../scripts/api.js";

app.registerExtension({
  name: "AutoLoRA.FillMirror",

  setup() {
    api.addEventListener("execution_start", async (event) => {
      const detail = event?.detail || {};
      const promptId = detail.prompt_id || detail.output?.prompt_id;
      if (!promptId) return;
      try {
        const res = await fetch(`/api/auto_lora/state?prompt_id=${encodeURIComponent(promptId)}`);
        if (!res.ok) return;
        const { fills } = await res.json();
        if (!fills) return;
        for (const [id, entries] of Object.entries(fills)) {
          const node = app.graph?.getNodeById?.(Number(id));
          if (!node) continue;
          const widget = (node.widgets || []).find((w) => w.name === "loras");
          if (widget) {
            widget.value = entries;
            node.setDirtyCanvas(true, true);
          }
        }
      } catch (err) {
        // mirror only - never break the graph
      }
    });
  },
});
