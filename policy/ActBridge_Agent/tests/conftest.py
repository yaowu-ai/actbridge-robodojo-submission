"""Run the adapter's model.py and deploy.py without an XPolicyLab checkout: the two XPolicyLab names they import
are stubbed (ModelTemplate, and validate_action_chunk reduced to its non-empty-chunk check)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parents[1]


def _stub_xpolicylab() -> None:
    if "XPolicyLab" in sys.modules:
        return
    root = types.ModuleType("XPolicyLab")
    root.__path__ = []
    template = types.ModuleType("XPolicyLab.model_template")

    class ModelTemplate:
        def __init__(self):
            self.model = None

    template.ModelTemplate = ModelTemplate
    utils = types.ModuleType("XPolicyLab.utils")
    utils.__path__ = []
    chunks = types.ModuleType("XPolicyLab.utils.action_chunks")

    def validate_action_chunk(actions, env=None):
        if not isinstance(actions, (list, tuple)) or not actions:
            raise ValueError("Expected a non-empty action chunk")

    chunks.validate_action_chunk = validate_action_chunk
    sys.modules.update({"XPolicyLab": root, "XPolicyLab.model_template": template, "XPolicyLab.utils": utils,
                        "XPolicyLab.utils.action_chunks": chunks})


_stub_xpolicylab()
sys.path.insert(0, str(POLICY_DIR.parent))  # so `ActBridge_Agent.model` / `.deploy` import as in XPolicyLab
