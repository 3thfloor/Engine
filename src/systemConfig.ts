// 3th Floor AI SDK - Hardware detection and safe load settings
// Author: Justin Bench, 3th Floor AI
//
// A standalone utility module. The Engine does not import this and does not
// know it exists: the Engine stays explicit and unopinionated, and the caller
// decides. Applications that need to run on unknown hardware (AODE) ask this
// module what to use, then pass the answer to engine.load() themselves.
//
//   import { Engine, detectSystem } from "@3thfloor/engine";
//
//   const profile = await detectSystem();
//   const engine = new Engine();
//   await engine.load("assistant", modelPath, {
//     ctx: profile.recommendedCtx,
//     gpuLayers: profile.recommendedGpuLayers,
//   });
//
// A student on a 4GB Chromebook and a developer on a 24GB GPU box should both
// get settings that work, without anyone learning KV cache math.
//
// Detection uses the Node `os` module. If a node-llama-cpp Llama instance is
// handed in, we use its VRAM and RAM readings too, which are more accurate
// than anything `os` can tell us.

import os from "node:os";
import type { Llama } from "node-llama-cpp";

export type Tier = "constrained" | "mid" | "gpu";

export interface SystemProfile {
  tier: Tier;
  ramGb: number;
  vramGb: number;
  freeRamGb: number;
  /** True when CPU and GPU share one memory pool (Apple Silicon, most SoCs). */
  unified: boolean;
  /** "metal" | "cuda" | "vulkan", or null when there is no usable GPU. */
  gpuType: string | null;
  platform: string;
  /** Pass as engine.load(..., { ctx }). */
  recommendedCtx: number;
  /** Pass as engine.load(..., { gpuLayers }). "max" offloads everything. */
  recommendedGpuLayers: number | "max";
}

// Tier boundaries, in GB of system RAM.
const CONSTRAINED_MAX_RAM_GB = 6;

// A discrete GPU needs at least this much VRAM before we trust it with a whole
// model. Below this it is usually integrated graphics borrowing system RAM.
const GPU_TIER_MIN_VRAM_GB = 6;

// Apple Silicon shares one pool. Metal offload is still worth it, but only
// once there is enough RAM to hold a real model.
const UNIFIED_GPU_TIER_MIN_RAM_GB = 16;

const BYTES_PER_GB = 1024 ** 3;

let cached: SystemProfile | null = null;

/**
 * Inspect the machine and return a profile. Cached after the first call.
 *
 * Pass the engine's Llama instance when you have one: it gives real VRAM
 * numbers instead of a guess.
 */
export async function detectSystem(llama?: Llama, refresh = false): Promise<SystemProfile> {
  if (cached && !refresh) return cached;

  const platformName = `${os.platform()} ${os.arch()}`;
  let ramGb = os.totalmem() / BYTES_PER_GB;
  let freeRamGb = os.freemem() / BYTES_PER_GB;
  let vramGb = 0;
  let unified = false;
  let gpuType: string | null = null;

  if (llama) {
    try {
      const gpu = llama.gpu; // "metal" | "cuda" | "vulkan" | false
      gpuType = gpu === false ? null : gpu;

      const vram = await llama.getVramState();
      vramGb = vram.total / BYTES_PER_GB;
      // unifiedSize > 0 means that VRAM is carved out of system RAM, so it is
      // not extra headroom. Do not count it twice.
      unified = vram.unifiedSize > 0;

      const ram = await llama.getRamState();
      if (ram && typeof ram.total === "number" && ram.total > 0) {
        ramGb = ram.total / BYTES_PER_GB;
        if (typeof ram.free === "number") freeRamGb = ram.free / BYTES_PER_GB;
      }
    } catch {
      // Bindings not ready or no GPU backend. The os numbers stand.
    }
  } else if (os.platform() === "darwin" && os.arch() === "arm64") {
    // Apple Silicon without a Llama instance to ask. Metal can address roughly
    // 70% of the shared pool by default.
    unified = true;
    gpuType = "metal";
    vramGb = ramGb * 0.7;
  }

  const base = {
    tier: classify(ramGb, vramGb, unified),
    ramGb,
    vramGb,
    freeRamGb,
    unified,
    gpuType,
    platform: platformName,
    recommendedCtx: 0,
    recommendedGpuLayers: 0 as number | "max",
  };
  base.recommendedCtx = recommendCtx(base);
  base.recommendedGpuLayers = recommendGpuLayers(base);

  cached = base;
  return cached;
}

/** Forget the cached detection. Mostly useful in tests. */
export function resetSystemCache(): void {
  cached = null;
}

function classify(ramGb: number, vramGb: number, unified: boolean): Tier {
  if (unified) {
    // Shared pool. The GPU only helps once there is RAM to spare.
    if (ramGb >= UNIFIED_GPU_TIER_MIN_RAM_GB) return "gpu";
    return ramGb < CONSTRAINED_MAX_RAM_GB ? "constrained" : "mid";
  }
  if (vramGb >= GPU_TIER_MIN_VRAM_GB) return "gpu";
  if (ramGb < CONSTRAINED_MAX_RAM_GB) return "constrained";
  return "mid";
}

/**
 * A context window that will not take the machine down.
 * These are floors, not ceilings. An explicit ctx from the caller always wins.
 */
export function recommendCtx(profile: SystemProfile): number {
  if (profile.tier === "constrained") {
    // Under 3GB there is not enough room for weights plus KV plus the OS.
    return profile.ramGb < 3 ? 1024 : 2048;
  }
  if (profile.tier === "mid") return 4096;

  // GPU tier: scale with the card.
  if (profile.vramGb >= 24) return 16384;
  if (profile.vramGb >= 12) return 8192;
  return 4096;
}

/**
 * node-llama-cpp takes "max" for full offload, 0 for pure CPU, or a layer
 * count for partial offload. It has no -1.
 */
export function recommendGpuLayers(profile: SystemProfile): number | "max" {
  if (profile.tier === "gpu") return "max";
  // Metal on a small Mac: the pool is shared either way, so offload anyway.
  if (profile.unified) return "max";
  // The awkward middle: a small laptop GPU that can hold some layers.
  if (profile.vramGb >= 2) return 20;
  return 0;
}

/** One human-readable line. This is what gets logged. */
export function describeProfile(profile: SystemProfile): string {
  let gpu: string;
  if (profile.gpuType && profile.unified) {
    gpu = `${profile.gpuType} unified memory`;
  } else if (profile.gpuType) {
    gpu = `${profile.gpuType}, ${profile.vramGb.toFixed(1)}GB VRAM`;
  } else {
    gpu = "no GPU";
  }
  return `${profile.ramGb.toFixed(1)}GB RAM, ${gpu}, ${profile.platform} (tier=${profile.tier})`;
}

/**
 * Post-load sanity check on the KV cache, using what node-llama-cpp exposes.
 *
 * MHA models (TinyLlama 1.1B, early Llama) give every attention head its own
 * K/V tables. GQA models (Qwen3, Gemma 3, Llama 3+) share them and use 4-8x
 * less memory at the same ctx. The model is already loaded by the time this
 * runs, so it returns advice, not enforcement: a suggested ctx, or null when
 * the current one is fine or the numbers are not available.
 */
export function checkKvBudget(
  kvCacheBytes: number | undefined,
  ctx: number,
  profile: SystemProfile
): { kvCacheMb: number; suggestedCtx: number } | null {
  if (!kvCacheBytes || kvCacheBytes <= 0) return null;

  const budgetMb =
    profile.tier === "constrained" ? 400 : profile.tier === "mid" ? 1024 : 4096;
  const kvCacheMb = kvCacheBytes / (1024 ** 2);
  if (kvCacheMb <= budgetMb) return null;

  const suggestedCtx = Math.max(512, Math.floor((ctx * budgetMb) / kvCacheMb / 512) * 512);
  return { kvCacheMb: Math.round(kvCacheMb * 10) / 10, suggestedCtx };
}
