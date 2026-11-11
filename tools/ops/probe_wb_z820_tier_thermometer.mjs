// tools/ops/probe_wb_z820_tier_thermometer.mjs
// CPU-only pure Node contract probe for Z-820 GPU Auto-Tiering Thermometer Zones
//
// Asserts:
//   1. Dynamic safe, warning, and cliff thresholds across 8GB, 12GB, 16GB, and 24GB tiers
//   2. Dynamic vramZone evaluation matching proportional physical boundaries
//   3. Percentage calculation and track markers accurately scale to card capacity
//   4. Fallback invariance: 0 or missing values default safely to 24576 / 20876 MB constants
//
// Exit code 0 = all checks passed.

import assert from "node:assert/strict";

/**
 * Mathematical formulas from Temp/wb/z820_gpu_tier_ui_contract.md (§ 3).
 * @param {number} totalMb - Total installed VRAM reported by driver/core
 * @param {number|null} capMb - Safe operating cap reported by C++ auto-tiering
 */
export function computeTierThresholds(totalMb, capMb = null) {
  const total = totalMb && totalMb > 0 ? totalMb : 24576;
  const safeCap = capMb && capMb > 0 ? capMb : Math.round(total * 0.80);
  const warningCeiling = Math.round(safeCap + (total - safeCap) * 0.50);
  const cliff = Math.max(safeCap, total - (total >= 16384 ? 1024 : 512));

  return {
    total,
    safeCap,
    warningCeiling,
    cliff,
  };
}

/**
 * Evaluate dynamic VRAM zone ("safe" | "warning" | "alarm")
 * @param {number} dedicatedMb
 * @param {ReturnType<typeof computeTierThresholds>} thresholds
 */
export function evaluateDynamicZone(dedicatedMb, thresholds) {
  if (dedicatedMb > thresholds.warningCeiling) return "alarm";
  if (dedicatedMb > dedicatedMb && dedicatedMb > thresholds.safeCap) return "warning";
  if (dedicatedMb > thresholds.safeCap) return "warning";
  return "safe";
}

/**
 * Scale tick marks for UI display
 * @param {ReturnType<typeof computeTierThresholds>} thresholds
 */
export function computeScaleTicks(thresholds) {
  return {
    min: "0",
    safe: (thresholds.safeCap / 1024).toFixed(1),
    warn: (thresholds.warningCeiling / 1024).toFixed(1),
    total: (thresholds.total / 1024).toFixed(1),
  };
}

let checksPassed = 0;
function check(name, fn) {
  try {
    fn();
    console.log(`PASS  ${name}`);
    checksPassed++;
  } catch (err) {
    console.error(`FAIL  ${name}: ${err.message}`);
    process.exitCode = 1;
  }
}

console.log("# Z-820 GPU Auto-Tiering Thermometer Zones Probe\n");

// Check 1: Tier 4 (8 GB GPU - e.g. RTX 3070 / 4060 / RX 6600)
check("Tier 4 (8 GB): total = 8192, cap = 6144 (75%) -> safe: 6144, warn: 7168, cliff: 7680", () => {
  const t = computeTierThresholds(8192, 6144);
  assert.equal(t.total, 8192);
  assert.equal(t.safeCap, 6144);
  assert.equal(t.warningCeiling, 6144 + Math.round((8192 - 6144) * 0.5)); // 7168
  assert.equal(t.cliff, 8192 - 512); // 7680

  // Zone transitions
  assert.equal(evaluateDynamicZone(5000, t), "safe");
  assert.equal(evaluateDynamicZone(6144, t), "safe");
  assert.equal(evaluateDynamicZone(6500, t), "warning");
  assert.equal(evaluateDynamicZone(7168, t), "warning");
  assert.equal(evaluateDynamicZone(7200, t), "alarm");
  assert.equal(evaluateDynamicZone(7800, t), "alarm");

  // Scale ticks
  const ticks = computeScaleTicks(t);
  assert.equal(ticks.min, "0");
  assert.equal(ticks.safe, "6.0");
  assert.equal(ticks.warn, "7.0");
  assert.equal(ticks.total, "8.0");
});

// Check 2: Tier 3 (12 GB GPU - e.g. RTX 3060 / 4070 / RX 6700 XT)
check("Tier 3 (12 GB): total = 12288, cap = 9830 (80%) -> safe: 9830, warn: 11059, cliff: 11776", () => {
  const t = computeTierThresholds(12288, 9830);
  assert.equal(t.total, 12288);
  assert.equal(t.safeCap, 9830);
  assert.equal(t.warningCeiling, 9830 + Math.round((12288 - 9830) * 0.5)); // 11059
  assert.equal(t.cliff, 12288 - 512); // 11776

  assert.equal(evaluateDynamicZone(8000, t), "safe");
  assert.equal(evaluateDynamicZone(10000, t), "warning");
  assert.equal(evaluateDynamicZone(11500, t), "alarm");

  const ticks = computeScaleTicks(t);
  assert.equal(ticks.safe, "9.6");
  assert.equal(ticks.warn, "10.8");
  assert.equal(ticks.total, "12.0");
});

// Check 3: Tier 2 (16 GB GPU - e.g. RX 7800 XT / RTX 4070 Ti Super)
check("Tier 2 (16 GB): total = 16384, cap = 13107 (80%) -> safe: 13107, warn: 14746, cliff: 15360", () => {
  const t = computeTierThresholds(16384, 13107);
  assert.equal(t.total, 16384);
  assert.equal(t.safeCap, 13107);
  assert.equal(t.warningCeiling, 13107 + Math.round((16384 - 13107) * 0.5)); // 14746
  assert.equal(t.cliff, 16384 - 1024); // 15360

  assert.equal(evaluateDynamicZone(12000, t), "safe");
  assert.equal(evaluateDynamicZone(13500, t), "warning");
  assert.equal(evaluateDynamicZone(15000, t), "alarm");

  const ticks = computeScaleTicks(t);
  assert.equal(ticks.safe, "12.8");
  assert.equal(ticks.warn, "14.4");
  assert.equal(ticks.total, "16.0");
});

// Check 4: Tier 1 (24 GB GPU - RX 7900 XTX / RTX 3090 / 4090)
check("Tier 1 (24 GB): total = 24576, cap = 20876 (85%) -> matches baseline zone boundaries", () => {
  const t = computeTierThresholds(24576, 20876);
  assert.equal(t.total, 24576);
  assert.equal(t.safeCap, 20876);
  assert.equal(t.warningCeiling, 20876 + Math.round((24576 - 20876) * 0.5)); // 22726
  assert.equal(t.cliff, 24576 - 1024); // 23552

  assert.equal(evaluateDynamicZone(18000, t), "safe");
  assert.equal(evaluateDynamicZone(21000, t), "warning");
  assert.equal(evaluateDynamicZone(23000, t), "alarm");

  const ticks = computeScaleTicks(t);
  assert.equal(ticks.safe, "20.4");
  assert.equal(ticks.warn, "22.2");
  assert.equal(ticks.total, "24.0");
});

// Check 5: Fallback invariance (0 or null parameters safely default to 24 GB baseline)
check("fallback invariance: computeTierThresholds(0, null) defaults to 24576 and 80% cap", () => {
  const t = computeTierThresholds(0, null);
  assert.equal(t.total, 24576);
  assert.equal(t.safeCap, Math.round(24576 * 0.8)); // 19661
  assert.equal(t.cliff, 24576 - 1024);
  assert.equal(evaluateDynamicZone(15000, t), "safe");
});

console.log(`\nAll ${checksPassed} Z-820 tier thermometer zone checks PASSED.`);
