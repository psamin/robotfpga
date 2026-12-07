"""The integrator's end-to-end lockstep check (fpga/hls/e2e_seq.py) on a scratch copy of the sources with
patches/hp_reads.patch applied, the -12392 list built with FLD_HPR set (contract_plan OPT["hpr"]), and the C model
(seq_shim.dll from the patched float_seq.h) running the hp_reads units. After every command the C model's image is
compared with the golden executor's, byte for byte; then the chunk against ref_chunk_raw.

    sh e2e_hpr.sh        (builds build/scratch, the DLL, runs this; results/e2e_hpr.json)
    python e2e_hpr.py <scratch root> <e2e_seq.py args...>
"""

from __future__ import annotations

import pathlib
import runpy
import sys

root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "fpga" / "kernels" / "sequencer"))
sys.path.insert(0, str(root / "fpga" / "kernels"))
import contract_plan  # noqa: E402  (the patched copy: OPT["hpr"] exists)

assert "hpr" in contract_plan.OPT, "the scratch copy is not patched"
contract_plan.OPT["hpr"] = True
script = root / "fpga" / "hls" / "e2e_seq.py"
sys.argv = [str(script)] + sys.argv[2:]
runpy.run_path(str(script), run_name="__main__")
