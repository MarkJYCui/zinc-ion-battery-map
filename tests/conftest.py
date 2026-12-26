"""
Global pytest fixtures ensuring strict workspace & environment isolation across all tests:
1. Mocks `dotenv.load_dotenv` and clears `GEMINI_API_KEY` from `os.environ` so local `.env`
   files never leak live credentials or cause flaky network behavior in offline tests.
2. Redirects any default workspace writes targeting `./reports/` or `./campaign_results/`
   into each test's isolated `tmp_path` so the repository stays clean after every pytest run.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Optional, Union

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
_FORBIDDEN_DIRS = (
    (WORKSPACE_ROOT / "reports").resolve(),
    (WORKSPACE_ROOT / "campaign_results").resolve(),
)


def _is_inside_workspace_output_dir(path_val: Union[str, Path, None]) -> Optional[str]:
    """Return 'reports' or 'campaign_results' if path_val targets a workspace output dir."""
    if path_val is None:
        return None
    try:
        resolved = Path(path_val).resolve()
    except Exception:
        return None
    for forbidden in _FORBIDDEN_DIRS:
        if resolved == forbidden or forbidden in resolved.parents:
            return forbidden.name
    return None


@pytest.fixture(autouse=True)
def isolate_workspace_outputs_and_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Autouse isolation guardrail for every test in the repository:
    - Disables `dotenv.load_dotenv()` and removes `GEMINI_API_KEY` from env by default
      (individual tests may still call `monkeypatch.setenv("GEMINI_API_KEY", ...)` after setup).
    - Redirects any default or accidental writes to workspace `./reports/` or
      `./campaign_results/` into `tmp_path`.
    """
    import dotenv
    import analysis.analyzer_cli as analyzer_cli
    from analysis.visualization.plot_engine import ElectrochemicalPlotEngine
    from map_orchestrator import MAPOrchestrator

    # 1. Prevent local `.env` from leaking real credentials into offline tests
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    isolated_reports = tmp_path / "isolated_reports"
    isolated_campaigns = tmp_path / "isolated_campaign_results"

    def _redirect_if_workspace_output(path_val: Any, default_bucket: str) -> Any:
        if path_val is None:
            return path_val
        bucket = _is_inside_workspace_output_dir(path_val)
        if bucket == "reports":
            rel = Path(path_val).resolve().relative_to(_FORBIDDEN_DIRS[0])
            return isolated_reports / rel if str(rel) != "." else isolated_reports
        if bucket == "campaign_results":
            rel = Path(path_val).resolve().relative_to(_FORBIDDEN_DIRS[1])
            return isolated_campaigns / rel if str(rel) != "." else isolated_campaigns
        return path_val

    # 2. Wrap MAPOrchestrator.__init__
    orig_orch_init = MAPOrchestrator.__init__

    def _isolated_orch_init(self, output_dir="./campaign_results", *args, **kwargs):
        safe_dir = _redirect_if_workspace_output(output_dir, "campaign_results")
        return orig_orch_init(self, output_dir=safe_dir, *args, **kwargs)

    monkeypatch.setattr(MAPOrchestrator, "__init__", _isolated_orch_init)

    # 3. Wrap ElectrochemicalPlotEngine.__init__
    orig_plot_init = ElectrochemicalPlotEngine.__init__

    def _isolated_plot_init(self, output_dir="./reports", *args, **kwargs):
        safe_dir = _redirect_if_workspace_output(output_dir, "reports")
        return orig_plot_init(self, output_dir=safe_dir, *args, **kwargs)

    monkeypatch.setattr(ElectrochemicalPlotEngine, "__init__", _isolated_plot_init)

    # 4. Wrap analysis.analyzer_cli.run_analysis
    orig_run_analysis = analyzer_cli.run_analysis
    run_analysis_sig = inspect.signature(orig_run_analysis)

    def _isolated_run_analysis(*args, **kwargs):
        bound = run_analysis_sig.bind_partial(*args, **kwargs)
        if "output_dir" in bound.arguments and bound.arguments["output_dir"] is not None:
            bound.arguments["output_dir"] = _redirect_if_workspace_output(
                bound.arguments["output_dir"], "reports"
            )
        else:
            bound.arguments["output_dir"] = isolated_reports
        for path_kw in ("output_json", "output_html"):
            if path_kw in bound.arguments and bound.arguments[path_kw] is not None:
                bound.arguments[path_kw] = _redirect_if_workspace_output(
                    bound.arguments[path_kw], "reports"
                )
        return orig_run_analysis(*bound.args, **bound.kwargs)

    monkeypatch.setattr(analyzer_cli, "run_analysis", _isolated_run_analysis)


@pytest.fixture(autouse=True)
def isolate_pubchem_runtime_cache(tmp_path: Path):
    """Ensure every test uses an isolated temp runtime PubChem cache and never touches git or host caches."""
    from discovery.pubchem_client import reset_pubchem_cache

    reset_pubchem_cache(tmp_path / "pubchem_runtime_cache.json")
    try:
        yield
    finally:
        reset_pubchem_cache(None)
