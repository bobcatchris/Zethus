// tools/ops/probe_wb_z384_sliding_window_contract.mjs
// CPU-only pure Node arithmetic & contract probe for Z-384 (Parity Gap 5 of 5)
//
// Asserts:
//   1. Window count K = ceil((F - W) / (W - O)) + 1
//   2. Overlap index alignment (window i tail matches window i+1 head)
//   3. Single-pass invariance (frames <= window_size yields 1 window, 0 overlap)
//   4. Stride arithmetic sum of new frames across all windows equals total frames
//
// Exit code 0 = all checks passed.

import assert from "node:assert/strict";

/**
 * Pure arithmetic partitioning for sliding temporal window generation.
 * @param {number} totalFrames - Total target video frames (F)
 * @param {number} windowSize - Sub-window frame length (W)
 * @param {number} overlap - Overlapping boundary frames (O)
 */
export function computeSlidingWindows(totalFrames, windowSize = 121, overlap = 25) {
  if (totalFrames <= 0 || windowSize <= 0) {
    throw new Error("totalFrames and windowSize must be positive");
  }
  if (overlap < 0 || overlap >= windowSize) {
    throw new Error("overlap must be in range [0, windowSize)");
  }

  // Single-pass invariance
  if (totalFrames <= windowSize) {
    return {
      windowCount: 1,
      windowSize: totalFrames,
      overlap: 0,
      stride: totalFrames,
      windows: [
        {
          index: 0,
          startFrame: 0,
          endFrame: totalFrames,
          newFrames: totalFrames,
          overlapFrames: 0,
        },
      ],
    };
  }

  const stride = windowSize - overlap;
  const windowCount = Math.ceil((totalFrames - windowSize) / stride) + 1;
  const windows = [];

  let currentStart = 0;
  for (let i = 0; i < windowCount; i++) {
    const isFirst = i === 0;
    const isLast = i === windowCount - 1;
    const currentEnd = Math.min(currentStart + windowSize, totalFrames);
    const actualWindowLen = currentEnd - currentStart;
    const overlapFrames = isFirst ? 0 : overlap;
    const newFrames = isFirst ? actualWindowLen : actualWindowLen - overlapFrames;

    windows.push({
      index: i,
      startFrame: currentStart,
      endFrame: currentEnd,
      windowLength: actualWindowLen,
      newFrames,
      overlapFrames,
    });

    if (isLast) break;
    currentStart += stride;
  }

  return {
    windowCount,
    windowSize,
    overlap,
    stride,
    windows,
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

console.log("# Z-384 Sliding Window Contract & Arithmetic Probe\n");

// Check 1: Single-pass invariance
check("single-pass: frames <= windowSize gives windowCount = 1, overlap = 0", () => {
  const r81 = computeSlidingWindows(81, 121, 25);
  assert.equal(r81.windowCount, 1);
  assert.equal(r81.windows[0].overlapFrames, 0);
  assert.equal(r81.windows[0].newFrames, 81);

  const r121 = computeSlidingWindows(121, 121, 25);
  assert.equal(r121.windowCount, 1);
  assert.equal(r121.windows[0].overlapFrames, 0);
  assert.equal(r121.windows[0].newFrames, 121);
});

// Check 2: Exact formula K = ceil((F - W) / (W - O)) + 1
check("formula: 721 frames with W=121, O=25 gives K = ceil((721-121)/96) + 1 = 8 windows", () => {
  const r721 = computeSlidingWindows(721, 121, 25);
  assert.equal(r721.stride, 96);
  assert.equal(r721.windowCount, 8);
  assert.equal(r721.windows.length, 8);
});

check("formula: 241 frames with W=121, O=25 gives K = ceil((241-121)/96) + 1 = 3 windows", () => {
  const r241 = computeSlidingWindows(241, 121, 25);
  assert.equal(r241.stride, 96);
  assert.equal(r241.windowCount, 3);
  assert.equal(r241.windows.length, 3);
});

check("formula: 481 frames with W=121, O=25 gives K = ceil((481-121)/96) + 1 = 5 windows", () => {
  const r481 = computeSlidingWindows(481, 121, 25);
  assert.equal(r481.stride, 96);
  assert.equal(r481.windowCount, 5);
  assert.equal(r481.windows.length, 5);
});

// Check 3: Overlap index alignment
check("alignment: window i tail [start + stride .. end] matches window i+1 head [start .. start + overlap]", () => {
  const res = computeSlidingWindows(721, 121, 25);
  for (let i = 0; i < res.windows.length - 1; i++) {
    const wCurr = res.windows[i];
    const wNext = res.windows[i + 1];

    // Overlap begins at wNext.startFrame and ends at wCurr.endFrame
    const overlapStart = wNext.startFrame;
    const overlapEnd = wCurr.endFrame;
    const overlapLen = overlapEnd - overlapStart;

    assert.equal(overlapLen, 25, `Window ${i} and ${i+1} overlap length must be 25`);
    assert.equal(wNext.startFrame, wCurr.startFrame + res.stride, `Window ${i+1} must start at current + stride`);
  }
});

// Check 4: Conservation of total generated frames
check("conservation: sum of new non-overlapping frames across all windows equals total target frames", () => {
  const targets = [81, 121, 145, 241, 361, 481, 721];
  for (const total of targets) {
    const res = computeSlidingWindows(total, 121, 25);
    const sumNew = res.windows.reduce((acc, w) => acc + w.newFrames, 0);
    assert.equal(sumNew, total, `Sum of new frames for total ${total} must equal ${total}, got ${sumNew}`);
  }
});

// Check 5: Stride and overlap validation boundaries
check("guards: invalid inputs throw descriptive errors", () => {
  assert.throws(() => computeSlidingWindows(0, 121, 25), /totalFrames and windowSize must be positive/);
  assert.throws(() => computeSlidingWindows(100, 0, 25), /totalFrames and windowSize must be positive/);
  assert.throws(() => computeSlidingWindows(100, 100, 100), /overlap must be in range/);
  assert.throws(() => computeSlidingWindows(100, 100, -5), /overlap must be in range/);
});

console.log(`\nAll ${checksPassed} Z-384 sliding window contract checks PASSED.`);
