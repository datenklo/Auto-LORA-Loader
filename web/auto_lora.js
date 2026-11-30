// Auto LoRA Loader - widget + UI mirror.
//
// The actual auto-fill happens server-side (middleware on POST /prompt),
// so queued workflows and API calls behave identically. This extension:
//   1. renders the clickable trigger-word list of the "AutoLoRA Trigger
//      Words" node (click a word to toggle it off; the middleware drops
//      that word's LoRA from the next queue), and
//   2. mirrors applied fills back into the node widgets after a queue
//      starts, so the graph visibly shows what was used.

// Resolve the frontend singletons. Newer frontends (>= ~1.5x, verified on
// 1.59.15) serve /scripts/*.js as EMPTY shim files: importing { app, api }
// from them throws "does not provide an export named 'app'" and the whole
// extension silently dies. They do bind the modules on window.comfyAPI, so
// prefer that, fall back to the legacy import for older frontends.
async function resolveFrontend() {
  const g = window.comfyAPI;
  if (g?.app?.app && g?.api?.api) return { app: g.app.app, api: g.api.api };
  try {
    const a = await import("../../scripts/app.js");
    const p = await import("../../scripts/api.js");
    if (a.app && p.api) return { app: a.app, api: p.api };
  } catch (err) {
    // empty shim modules import cleanly but export nothing; older ones throw
  }
  return null;
}

const ROW = 18;
const PAD = 6;

function shortName(name) {
  const base = String(name || "").split(/[\\/]/).pop();
  return base.replace(/\.(safetensors|ckpt)$/i, "");
}

function fitText(ctx, text, maxWidth) {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let t = text;
  while (t.length > 1 && ctx.measureText(t + "…").width > maxWidth) t = t.slice(0, -1);
  return t + "…";
}

// Top-level await works in modules but trips CJS-style linters; an async
// IIFE is legal everywhere the frontend might load this file.
(async () => {
const resolved = await resolveFrontend();
if (!resolved) {
  console.warn("[AutoLoRA] frontend app/api unreachable — extension disabled");
  return;
}
const { app, api } = resolved;
window.__autoLoraLoaded = "ok";
app.registerExtension({
  name: "AutoLoRA.FillMirror",

  getCustomWidgets: {
    AUTOLORA_WORDS: (node, inputName, inputData) => {
      const widget = node.addCustomWidget({
        name: inputName,
        type: "autolora_words",
        value: Array.isArray(inputData?.default) ? inputData.default : [],
        last_y: 0,
        serialize: true,

        computeSize: function (width) {
          const rows = this.value || [];
          return [width || node.size[0], rows.length ? rows.length * ROW + PAD * 2 : ROW + PAD * 2];
        },

        draw: function (ctx, fgColor, y, width) {
          this.last_y = y;
          const rows = this.value || [];
          ctx.save();
          // node-local coordinates: the canvas is already translated to node.pos
          ctx.beginPath();
          ctx.rect(0, y, width, this.computeSize(width)[1]);
          ctx.clip();
          ctx.textBaseline = "middle";
          if (!rows.length) {
            ctx.fillStyle = "#888";
            ctx.fillText("(keine Triggerwords — einmal queuen)", 8, y + PAD + ROW / 2);
          }
          rows.forEach((row, i) => {
            const on = row.on !== false;
            const cy = y + PAD + i * ROW + ROW / 2;
            ctx.fillStyle = on ? "#7fbf7f" : "#555";
            ctx.beginPath();
            ctx.arc(12, cy, 4.5, 0, Math.PI * 2);
            ctx.fill();
            if (!on) {
              ctx.strokeStyle = "#999";
              ctx.beginPath();
              ctx.moveTo(7, cy);
              ctx.lineTo(17, cy);
              ctx.stroke();
            }
            ctx.fillStyle = on ? fgColor : "#888";
            const label = `${row.word}  →  ${shortName(row.lora)}`;
            ctx.fillText(fitText(ctx, label, width - 28), 22, cy);
          });
          ctx.restore();
          return this.computeSize(width)[1];
        },

        // LiteGraph calls widget.mouse(event, [x, y], node) with y in
        // node-local coordinates — the same space draw() receives as `y`.
        mouse: function (e, pos, n) {
          if (e.type !== "pointerdown" && e.type !== "mousedown") return false;
          const rows = this.value || [];
          const idx = Math.floor((pos[1] - this.last_y - PAD) / ROW);
          if (idx < 0 || idx >= rows.length) return false;
          rows[idx].on = rows[idx].on === false;
          n.setDirtyCanvas(true, true);
          n.graph?.setChanged?.();
          return true;
        },
      });
      node.onResize?.(node.size);
      return { widget };
    },
  },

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
        for (const [id, value] of Object.entries(fills)) {
          const graph = app.rootGraphOrUndefined || app.graph;
          const node = graph?.getNodeById?.(Number(id));
          if (!node) continue;
          const isFilter = (node.comfyClass || node.type) === "AutoLoRA Trigger Words";
          const widget = (node.widgets || []).find((w) => w.name === (isFilter ? "words" : "loras"));
          if (widget) {
            widget.value = value;
            node.setDirtyCanvas(true, true);
          }
        }
      } catch (err) {
        // mirror only — never break the graph
      }
    });
  },
});
})();
