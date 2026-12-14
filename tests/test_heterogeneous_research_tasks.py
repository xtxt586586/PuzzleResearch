import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent.core.graph import research_task_aggregate_node, research_task_worker_node
from agent.workflows.coordinator import _build_research_tasks
from agent.workflows.claim_verifier import ClaimVerifier
from agent.workflows.research_agent import ResearchTask
from agent.workflows.writer_evaluator_nodes import deep_writer_node
from api.routes.sessions import _evidence_from_snapshot
from common.config import settings
from tools.research.source_registry import SourceRegistry


class HeterogeneousResearchTaskTests(unittest.TestCase):
    def test_task_contract_selects_capabilities_by_type(self):
        self.assertEqual(ResearchTask(task_id="w", topic="web").allowed_tools, {"web_search"})
        self.assertEqual(ResearchTask(task_id="r", topic="rag", task_type="rag").allowed_tools, {"rag_search"})
        self.assertEqual(ResearchTask(task_id="a", topic="analysis", task_type="analysis").allowed_tools, {"python_executor"})

    def test_coordinator_adds_owner_scoped_rag_task_only_when_documents_exist(self):
        store = type("Store", (), {"count": lambda self: 4})()
        with patch.object(settings, "rag_enabled", True), patch("tools.document_search._store", return_value=store) as open_store:
            tasks = _build_research_tasks({"input": "研究销售策略", "user_id": "user-a"}, ["渠道策略"])
        rag_tasks = [task for task in tasks if task["task_type"] == "rag"]
        self.assertEqual(len(rag_tasks), 1)
        self.assertEqual(rag_tasks[0]["allowed_tools"], ["rag_search"])
        open_store.assert_called_once_with("user-a")

        with patch.object(settings, "rag_enabled", True), patch("tools.document_search._store", side_effect=RuntimeError("store unavailable")):
            fallback = _build_research_tasks({"input": "研究销售策略", "user_id": "user-b"}, ["渠道策略"])
        self.assertFalse(any(task["task_type"] == "rag" for task in fallback))

    def test_coordinator_preserves_explicit_task_type_with_role_tool_boundary(self):
        with patch.object(settings, "rag_enabled", False):
            tasks = _build_research_tasks(
                {"input": "analyze these values"},
                [{"task_id": "custom-web", "topic": "market data", "task_type": "web", "allowed_tools": ["web_search", "rag_search"]}],
            )
        self.assertEqual(tasks[0]["task_id"], "custom-web")
        self.assertEqual(tasks[0]["task_type"], "web")
        self.assertEqual(tasks[0]["allowed_tools"], ["web_search"])

        analysis_task = {"task_id": "explicit-analysis", "topic": "existing numeric context", "task_type": "analysis", "context": {"numeric_values": [2, 4]}}
        with patch.object(settings, "rag_enabled", False), patch.object(settings, "deepsearch_enable_analysis_agent", True):
            analysis_tasks = _build_research_tasks({"input": "research topic"}, [analysis_task])
        self.assertEqual(analysis_tasks[0]["task_type"], "analysis")
        self.assertEqual(analysis_tasks[0]["allowed_tools"], ["python_executor"])

    def test_rag_worker_is_owner_scoped_and_evidence_reaches_session_api(self):
        rows = [
            {"source": "内部指标.md", "chunk_index": 2, "text": "华东地区退款率为 8%。", "score": 0.91},
            {"source": "内部指标.md", "chunk_index": 3, "text": "华南地区退款率为 5%。", "score": 0.82},
        ]
        store = type("Store", (), {"search": lambda self, query, n_results: rows[:n_results]})()
        task = {"task_id": "rag-task", "topic": "地区退款率", "task_type": "rag", "allowed_tools": ["rag_search"]}
        state = {
            "input": "比较不同地区退款率",
            "user_id": "owner-17",
            "active_research_task": task,
            "research_tasks": [task],
            "deepsearch_artifacts": {"research_budget": {"max_tokens": 4000, "tokens_used": 0, "max_seconds": 60, "elapsed_seconds": 0, "stop_reason": ""}},
        }
        with patch.object(settings, "rag_enabled", True), patch("tools.document_search._store", return_value=store) as open_store:
            worker = research_task_worker_node(state, {})
        open_store.assert_called_once_with("owner-17")
        checkpoint = worker["research_task_checkpoints"][0]
        result = checkpoint["result"]
        self.assertEqual(len(result["passages"]), 2)
        self.assertIn("rag://", result["sources"][0]["url"])
        self.assertIn("chunk-2", result["sources"][0]["url"])

        aggregate_state = {
            "input": state["input"],
            "research_tasks": [task],
            "research_task_checkpoints": worker["research_task_checkpoints"],
            "deepsearch_artifacts": state["deepsearch_artifacts"],
        }
        aggregate = research_task_aggregate_node(aggregate_state)
        urls = [item["url"] for item in aggregate["sources"]]
        self.assertEqual(len(urls), 2)
        self.assertNotEqual(urls[0], urls[1])
        self.assertEqual(len(aggregate["passages"]), 2)
        evidence = _evidence_from_snapshot({"state": aggregate})
        self.assertEqual([item.url for item in evidence.sources], urls)
        self.assertEqual(len(evidence.passages), 2)
        registry = SourceRegistry()
        self.assertNotEqual(registry.canonicalize_url(urls[0]), registry.canonicalize_url(urls[1]))

        verifier = ClaimVerifier()
        verifier_result = verifier.verify_report(
            "数据显示，华东地区退款率为 8%，需要结合更多证据进一步核实。",
            [{"results": aggregate["search_results"]}],
            passages=aggregate["passages"],
        )
        self.assertTrue(verifier_result)
        verifier_evidence = verifier._extract_evidence([], passages=aggregate["passages"])
        self.assertEqual(len(verifier_evidence), 2)
        self.assertTrue(all(item["url"].startswith("rag://") for item in verifier_evidence))

        captured = []
        class FakeWriter:
            def bind(self, **kwargs):
                return self
            def invoke(self, messages, config=None):
                captured.extend(messages)
                return SimpleNamespace(content="知识库材料显示华东地区退款率为 8%。[来源1]", usage_metadata={"total_tokens": 50})

        writer_state = {
            **aggregate,
            "input": state["input"],
            "route": "deep",
            "deepsearch_mode": "tree",
            "research_plan": ["地区退款率"],
        }
        with patch("agent.workflows.nodes.ModelFactory.for_task", return_value=FakeWriter()):
            written = deep_writer_node(writer_state, {"configurable": {"deepsearch_max_tokens": 4000, "deepsearch_max_seconds": 60}})
        self.assertEqual(written["writer_agent_result"]["status"], "completed")
        self.assertIn("rag://", "\n".join(str(message.content) for message in captured))

    def test_rag_task_is_disabled_without_config_or_user(self):
        with patch.object(settings, "rag_enabled", False), patch("tools.document_search._store") as open_store:
            tasks = _build_research_tasks({"input": "research", "user_id": "owner"}, ["subtopic"])
        self.assertFalse(any(task["task_type"] == "rag" for task in tasks))
        open_store.assert_not_called()

    def test_analysis_failure_is_checkpointed_without_affecting_web_checkpoint(self):
        analysis = {"task_id": "analysis-task", "topic": "compare statistics", "task_type": "analysis", "allowed_tools": ["python_executor"], "context": {"numeric_values": [1, 2, 3]}}
        web = {"task_id": "web-task", "topic": "web evidence", "task_type": "web", "allowed_tools": ["web_search"]}
        base = {"input": "compare statistics", "research_tasks": [analysis, web], "active_research_task": analysis, "deepsearch_artifacts": {"research_budget": {"max_tokens": 3000, "tokens_used": 0, "max_seconds": 30, "elapsed_seconds": 0, "stop_reason": ""}}}
        with patch("tools.python_executor.PythonExecutor.execute", side_effect=TimeoutError("timeout")):
            failed = research_task_worker_node(base, {})
        self.assertEqual(failed["research_task_checkpoints"][0]["result"]["research_agent_results"][0]["status"], "failed")
        with patch("agent.core.graph.deep_tree_search_node", return_value={"search_results": [{"url": "https://example.test/web"}], "sources": [], "passages": [], "fetched_pages": []}):
            successful_web = research_task_worker_node({**base, "active_research_task": web}, {})
        self.assertEqual(successful_web["research_task_checkpoints"][0]["task_id"], "web-task")
        aggregated = research_task_aggregate_node({
            **base,
            "research_task_checkpoints": [
                failed["research_task_checkpoints"][0],
                successful_web["research_task_checkpoints"][0],
            ],
        })
        self.assertIn("https://example.test/web", [item["url"] for item in aggregated["search_results"]])
        self.assertTrue(aggregated["errors"])

    def test_analysis_worker_computes_statistics_from_bounded_values(self):
        task = {"task_id": "analysis-ok", "topic": "计算平均值", "task_type": "analysis", "allowed_tools": ["python_executor"], "context": {"numeric_values": [10, 20, 30], "numeric_evidence": [{"source": "https://example.test/data"}]}}
        state = {"input": "计算平均值", "research_tasks": [task], "active_research_task": task, "deepsearch_artifacts": {"research_budget": {"max_tokens": 3000, "tokens_used": 0, "max_seconds": 30, "elapsed_seconds": 0, "stop_reason": ""}}}
        checkpoint = research_task_worker_node(state, {})["research_task_checkpoints"][0]
        result = checkpoint["result"]
        self.assertEqual(result["research_agent_results"][0]["status"], "completed")
        self.assertEqual(result["search_results"][0]["statistics"]["mean"], 20)
        self.assertEqual(result["search_results"][0]["derived_from"], ["https://example.test/data"])


if __name__ == "__main__":
    unittest.main()
