"""Protect V5's public artifact checks and runtime boundaries."""

import ast
import json
from pathlib import Path
import unittest

from tools.publishing.v5_artifacts import check_checkout


ROOT = Path(__file__).resolve().parents[2]


class ReleaseContract(unittest.TestCase):
    def test_published_and_research_manifests(self):
        public, research = [
            json.loads((ROOT / f"release/v5-{name}.json").read_text())
            for name in ("public", "manifest")
        ]
        self.assertEqual(public["runtime_source"], research["runtime_source"])
        check_checkout(public)
        self.assertEqual(public["assets"].keys(), research["assets"].keys())
        self.assertEqual(len(public["assets"]), 7)
        self.assertEqual(
            [
                key
                for key, record in public["assets"].items()
                if record != research["assets"][key]
            ],
            ["data/staged/v4/download/plate_v4/weights/best.pt"],
        )
        baseline = json.loads((ROOT / "docs/v5-baseline.json").read_text())
        for key, value in public["recovery"].items():
            self.assertEqual(value, baseline[key])

    def test_runtime_independent_of_research_modules(self):
        forbidden = {
            "training",
            "evaluation",
            "experiments",
            "datasets",
            "tools",
            "scripts",
            "tests",
        }
        for path in (ROOT / "src/trafficvision").rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                self.assertFalse(
                    forbidden.intersection(name.split(".")[0] for name in names), path
                )
