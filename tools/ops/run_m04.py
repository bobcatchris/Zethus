import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ops.sweep_probes_2_to_8 import test_mutant

old_chunk = """        if (read.kind !== "ok") {
          set({
            status: "error","""

new_chunk = """        if (read.kind !== "ok") {
          set({
            status: "loading","""

status, detail = test_mutant("frontend/src/store/useModelStore.ts", [(old_chunk, new_chunk)], ["node", "tools/ops/probe_catalogue_degraded.mjs"])
print(f"[{status}] M04: {detail}")
