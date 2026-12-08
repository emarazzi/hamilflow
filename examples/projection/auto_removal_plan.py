"""Make the stage-1 (Schur) removal plan of already converted data, to inspect before projecting.

For data that went through FHI-aims and the AIMS -> DeepH conversion already
(e.g. ``deeph_full/`` and ``aims_output/`` of ``dft_workflows/aims_to_projected_deeph.py``):

  1. picks the fewest, smallest structures that together contain every element
     (or the ones listed in REPRESENTATIVES);
  2. proposes the plan from their free-atom levels (``aims.out``) and basis
     (``basis-indices.out``): fully occupied shells deeper than TIER below each
     free atom's highest occupied level;
  3. checks it on their Hamiltonian (``hamiltonian0.h5`` = H0 if converted,
     else the SCF ``hamiltonian.h5``) and drops shells whose band error exceeds
     TOLERANCE_MEV;
  4. writes ``removal_plan_schur.json`` and ``auto_removal_plan_report.json``
     to OUTPUT_DIR and prints a summary.

Then project with the written plan, e.g. ``two_step_projection.py`` with
``SCHUR_REMOVAL_PLAN = OUTPUT_DIR / "removal_plan_schur.json"``. The same can be
done inside a flow: ``AutoRemovalPlanConfig(aims_run_dirs=AIMS_RUNS_ROOT, ...)``
as the removal plan of ``GenerateProjectedDeephInputs`` (see the README).

Small dense eigenproblems of the representatives: run it on a compute node for
large cells. Run with:  python auto_removal_plan.py
"""

import json
import logging
import sys
from pathlib import Path

from hamilflow.projection.auto_plan import auto_removal_plan, select_representatives

# --- User settings -----------------------------------------------------------
WORKDIR = Path("/path/to/your/work/folder")
DEEPH_INPUTS_ROOT = WORKDIR / "deeph_full"  # one converted folder per structure
AIMS_RUNS_ROOT = WORKDIR / "aims_output"  # the FHI-aims run of each structure, same names
OUTPUT_DIR = WORKDIR / "auto_removal_plan"
TIER = "core"  # "core" (64 eV), "semicore" (25 eV) or a cutoff in eV
TOLERANCE_MEV = 10.0
REPRESENTATIVES = None  # or e.g. ["SiC", "MoS2"]
# -----------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])

# Structures that have both a conversion and an FHI-aims run
names = sorted(p.name for p in DEEPH_INPUTS_ROOT.iterdir() if (p / "info.json").is_file()
               and (AIMS_RUNS_ROOT / p.name).is_dir())
infos = {n: json.loads((DEEPH_INPUTS_ROOT / n / "info.json").read_text()) for n in names}
representatives = select_representatives(
    {n: info["elements_orbital_map"] for n, info in infos.items()},
    {n: info["orbits_quantity"] for n, info in infos.items()},
    override=REPRESENTATIVES,
)

result = auto_removal_plan(
    [{"name": n, "aims_dir": AIMS_RUNS_ROOT / n, "deeph_dir": DEEPH_INPUTS_ROOT / n} for n in representatives],
    tier=TIER,
    tolerance_meV=TOLERANCE_MEV,
    output_dir=OUTPUT_DIR,
)

report = result.report
print(f"representatives: {[(r['name'], r['hamiltonian']) for r in report['representatives']]}")
print(f"proposed: {report['proposed']}")
for i, it in enumerate(report["iterations"], start=1):
    errors = ", ".join(f"{n} {e:.2f} meV" for n, e in it["max_abs_error_meV"].items())
    dropped = it.get("dropped")
    print(f"iteration {i}: {errors}" + (f" -> drop {dropped['element']} {dropped['level']}" if dropped else ""))
print(f"final: {report['final']}")
print(f"plan written to {result.plan_path}, report to {result.report_path}")
