import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent.core.events import RuntimeEvent
from agent.workflows.routing_review_nodes import finalize_node
from api.chat_stream import _runtime_event_to_legacy_events
from common.config import settings
from tools.document_search import search_document_chunks
from tools.workspace_files import SessionWorkspace


class Phase4DeliveryTests(unittest.TestCase):
    def test_deep_finalize_delivers_report_and_statistics(self):
        with tempfile.TemporaryDirectory() as root:
            workspace = SessionWorkspace("phase4/thread", storage_root=root)
            state = {
                "route": "deep",
                "thread_id": "phase4/thread",
                "status": "running",
                "final_report": "# 研究报告\n结论来自证据。",
                "deepsearch_artifacts": {
                    "compressed_knowledge": {
                        "statistics": [{"name": "覆盖率", "value": 0.9}],
                    },
                },
            }
            with patch.object(settings, "deepsearch_auto_deliver_artifacts", True), patch(
                "agent.workflows.routing_review_nodes.get_session_workspace",
                return_value=workspace,
            ):
                result = finalize_node(state)

            artifacts = result["deepsearch_artifacts"]["generated_artifacts"]
            paths = {item["path"] for item in artifacts}
            self.assertIn("reports/final_report.md", paths)
            self.assertIn("reports/statistics.json", paths)
            report = workspace.read_file("reports/final_report.md")["content"]
            self.assertIn("研究报告", report)
            statistics = json.loads(workspace.read_file("reports/statistics.json")["content"])
            self.assertEqual(statistics[0]["value"], 0.9)
            self.assertTrue(all(item["url"].startswith("/api/sessions/") for item in artifacts if item.get("path")))

    def test_sse_passes_workspace_artifacts_and_rejects_external_urls(self):
        event = RuntimeEvent(
            event="on_chain_end",
            name="finalize",
            metadata={"langgraph_node": "finalize"},
            data={"output": {
                "final_report": "报告",
                "deepsearch_artifacts": {"generated_artifacts": [
                    {"id": "report", "type": "report", "title": "报告", "url": "/api/sessions/t-1/workspace/files/reports/final_report.md"},
                    {"id": "bad", "type": "file", "title": "危险", "url": "javascript:alert(1)"},
                    {"id": "external", "type": "file", "title": "外链", "url": "https://evil.test/report.md"},
                ]},
            }},
        )
        completion = next(item for item in _runtime_event_to_legacy_events(event) if item["type"] == "completion")
        self.assertEqual([item["id"] for item in completion["data"]["artifacts"]], ["report"])

    def test_ragflow_response_is_normalized_without_leaking_credentials(self):
        response = SimpleNamespace(
            json=lambda: {"data": {"chunks": [{
                "content": "内部指标为 8%。",
                "document_name": "metrics.md",
                "position": 3,
                "similarity": 0.88,
                "document_id": "doc-1",
            }]}},
            raise_for_status=lambda: None,
        )
        test_case = self

        class FakeClient:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def post(self, url, **kwargs):
                test_case.assertTrue(url.endswith("/api/v1/retrieval"))
                test_case.assertNotIn("@", url)
                test_case.assertEqual(kwargs["json"]["dataset_ids"], ["dataset-1"])
                test_case.assertEqual(kwargs["json"]["user_id"], "owner-1")
                return response

        client = FakeClient()
        with patch.object(settings, "rag_provider", "ragflow"), patch.object(
            settings, "ragflow_base_url", "https://ragflow.test"
        ), patch.object(settings, "ragflow_api_key", "secret"), patch.object(
            settings, "ragflow_dataset_ids", "dataset-1"
        ), patch("tools.document_search.httpx.Client", return_value=client):
            rows = search_document_chunks("退款率", owner_id="owner-1")
        self.assertEqual(rows[0]["source"], "metrics.md")
        self.assertEqual(rows[0]["chunk_index"], 3)
        self.assertEqual(rows[0]["document_id"], "doc-1")


if __name__ == "__main__":
    unittest.main()
