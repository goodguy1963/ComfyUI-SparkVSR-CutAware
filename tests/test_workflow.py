from __future__ import annotations

import json
import unittest
from pathlib import Path


class WorkflowTests(unittest.TestCase):
    def test_example_workflow_has_valid_links_and_required_nodes(self) -> None:
        workflow_path = Path(__file__).resolve().parents[1] / "example_workflows" / "cut_aware_external_reference.json"
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        nodes = {node["id"]: node for node in workflow["nodes"]}
        link_ids = {link[0] for link in workflow["links"]}

        self.assertTrue({"VHS_LoadVideo", "SparkVSRCutAwarePlanner", "ImageScaleBy", "SparkVSRCutAwareRunner", "VHS_VideoCombine"}.issubset({node["type"] for node in nodes.values()}))
        self.assertEqual(len(link_ids), len(workflow["links"]))
        for link_id, source_id, _source_slot, target_id, _target_slot, _type in workflow["links"]:
            self.assertIn(source_id, nodes)
            self.assertIn(target_id, nodes)
            self.assertIn(link_id, link_ids)


if __name__ == "__main__":
    unittest.main()
