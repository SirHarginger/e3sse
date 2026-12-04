"""Model phases run in the frozen model runtimes, which lack project-only packages.

Model phases of production stages execute under each frozen model's own interpreter
(``model_runtimes``), not the project environment the synthetic tests use.  Those
runtimes guarantee only the standard library, the model packages and their
dependencies (ase, numpy, scipy, torch); PyYAML, pandas, seaborn, pymatgen and aiida are
project-environment packages.  Importing a model-phase runner, and resolving its hop
files, must therefore not need any of them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from e3sse.production.orchestrator import DEFAULT_ADAPTERS
from e3sse.production.runners import RUNNER_MODULES

REPOSITORY = Path(__file__).resolve().parents[1]
PROJECT_ONLY = ("yaml", "pandas", "seaborn", "pymatgen", "aiida")

PROBE = """
import importlib, importlib.abc, json, sys
from pathlib import Path

class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {blocked!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}} (absent from frozen model runtimes)")
        return None

sys.meta_path.insert(0, Refuse())
for module in {modules!r}:
    importlib.import_module(module)
importlib.import_module("e3sse.production.runners.context")
from e3sse.production.runners.hop_files import nebdft2k_files
print(json.dumps(nebdft2k_files(Path(sys.argv[1]))))
"""


def _model_phase_modules() -> list[str]:
    config = json.loads((REPOSITORY / "configs" / "production_execution.json").read_text())
    stages = [s["name"] for s in config["stages"]
              if getattr(DEFAULT_ADAPTERS.get(s.get("adapter")), "models", None)]
    return sorted({RUNNER_MODULES[name] for name in stages if RUNNER_MODULES.get(name)})


def test_model_phase_runners_import_without_project_only_packages(tmp_path):
    modules = _model_phase_modules()
    assert {"e3sse.production.runners.transfer", "e3sse.production.runners.ml_neb_units",
            "e3sse.production.runners.study4"} <= set(modules)
    (tmp_path / "nebDFT2k").mkdir()
    result = subprocess.run(
        [sys.executable, "-s", "-c", PROBE.format(blocked=PROJECT_ONLY, modules=modules),
         str(tmp_path)],
        env={"PYTHONPATH": str(REPOSITORY / "src"), "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert json.loads(result.stdout) == {}
