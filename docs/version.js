// Where the model files are, and the model name in the page header.

export const DEFAULT_MODEL = "https://huggingface.co/fj-blanco/cladeformer/resolve/main/web/";
export const BASE = new URLSearchParams(location.search).get("model") || DEFAULT_MODEL;

export async function showVersion() {
  const res = await fetch(BASE + "manifest.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(`manifest.json: HTTP ${res.status}`);
  const manifest = await res.json();
  document.querySelector("#version").textContent = manifest.name;
  return manifest;
}

if (!document.querySelector("script[src='app.js']")) showVersion().catch(() => {});
