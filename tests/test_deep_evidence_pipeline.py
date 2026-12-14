import unittest
import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from agent.workflows.nodes import deep_linear_search_node, deep_tree_search_node, deep_writer_node, search_node
from agent.workflows.research_tree import ResearchNodeStatus, ResearchTree
from common.config import settings
from tools.research.models import FetchedPage


class DeepEvidencePipelineTests(unittest.TestCase):
    def test_linear_and_tree_search_pass_budget_and_cancel_context_through_nodes_facade(self):
        captured = []
        def fake_search(payload):
            captured.append(dict(payload))
            item = {"query": payload["query"], "title": "evidence", "url": "https://example.test/evidence", "snippet": "research evidence", "provider": "test"}
            return {"search_results": [item], "sources": [{"title": "evidence", "url": item["url"], "provider": "test", "query": payload["query"]}], "passages": [], "fetched_pages": []}

        class FakeModelFactory:
            @staticmethod
            def for_task(*args, **kwargs):
                return object()

        class FakeExplorer:
            def __init__(self, *, search_func, **kwargs):
                self.search_func = search_func
            def run(self, topic, state, decompose_root=True):
                results = self.search_func({"query": "sub-query"})
                tree = ResearchTree.from_queries(topic, ["sub-query"])
                node = tree.get_pending_nodes()[0]
                node.findings = [{"query": "sub-query", "result": results[0]}]
                node.result_count = 1
                node.mark_complete("evidence summary")
                tree._refresh_root()
                return tree
            def get_budget_stats(self):
                return {"tokens_used": 0, "elapsed_seconds": 0, "searches_used": 1, "token_usage_by_stage": {}, "stop_reason": ""}
            def get_all_findings(self):
                return []
            def get_final_summary(self):
                return "summary"

        base = {
            "input": "research topic",
            "research_plan": ["research topic"],
            "cancel_token_id": "cancel-123",
            "is_cancelled": False,
            "deepsearch_artifacts": {"research_budget": {"max_tokens": 10000, "tokens_used": 100, "max_seconds": 120, "elapsed_seconds": 1, "stop_reason": ""}},
        }
        with patch("agent.workflows.nodes.search_node", side_effect=fake_search):
            deep_linear_search_node(base, {})
        self.assertEqual(captured[-1]["cancel_token_id"], "cancel-123")
        self.assertGreaterEqual(captured[-1]["research_budget"]["tokens_used"], 100)

        captured.clear()
        with (
            patch("agent.workflows.nodes.search_node", side_effect=fake_search),
            patch("agent.workflows.nodes.ModelFactory", FakeModelFactory),
            patch("agent.workflows.nodes.TreeExplorer", FakeExplorer),
            patch.object(settings, "deepsearch_tree_parallel_branches", 0),
        ):
            deep_tree_search_node(base, {})
        self.assertEqual(captured[-1]["cancel_token_id"], "cancel-123")
        self.assertGreaterEqual(captured[-1]["research_budget"]["tokens_used"], 100)

    def test_stalled_fetch_does_not_hold_search_node(self):
        release = threading.Event()
        try:
            with patch.object(settings, "deepsearch_enable_research_fetcher", True), patch.object(settings, "research_fetch_timeout_s", 0.01), patch("agent.workflows.nodes.SearchManager") as manager, patch("agent.workflows.nodes.ContentFetcher") as fetcher:
                manager.return_value.search.return_value = [{"title": "doc", "url": "https://example.org/doc"}]
                fetcher.return_value.fetch_many.side_effect = lambda urls: release.wait(2) and []
                start = time.monotonic()
                with self.assertLogs("agent.workflows.node_shared", level="WARNING"):
                    result = search_node({"query": "database", "search_mode": "deep"})
                self.assertLess(time.monotonic() - start, 1)
                self.assertEqual(len(result["search_results"]), 1)
        finally:
            release.set()

    def test_fetch_respects_budget_and_cancellation(self):
        with patch.object(settings, "deepsearch_enable_research_fetcher", True), patch("agent.workflows.nodes.SearchManager") as manager, patch("agent.workflows.nodes.ContentFetcher") as fetcher:
            manager.return_value.search.return_value = [{"title": "doc", "url": "https://example.org/doc"}]
            result = search_node({"query": "database", "search_mode": "deep", "research_budget": {"max_seconds": 1, "elapsed_seconds": 2, "max_tokens": 1000, "tokens_used": 0}})
            self.assertEqual(len(result["search_results"]), 1)
            fetcher.assert_not_called()
            with self.assertRaises(asyncio.CancelledError):
                search_node({"query": "database", "search_mode": "deep", "is_cancelled": True})
            fetcher.assert_not_called()

    def test_tree_branch_budget_still_allows_selective_fetch(self):
        with patch.object(settings, "deepsearch_enable_research_fetcher", True), patch.object(settings, "research_fetch_timeout_s", 25.0), patch("agent.workflows.nodes.SearchManager") as manager, patch("agent.workflows.nodes.ContentFetcher") as fetcher:
            manager.return_value.search.return_value = [{"title": "doc", "url": "https://docs.example.org/doc", "snippet": "database documentation"}]
            fetcher.return_value.fetch_many.return_value = [FetchedPage(url="https://docs.example.org/doc", raw_url="https://docs.example.org/doc", method="direct_http", text="full evidence", http_status=200)]
            result = search_node({"query": "database", "search_mode": "deep", "research_budget": {"max_seconds": 60, "elapsed_seconds": 0, "max_tokens": 5000, "tokens_used": 0, "stop_reason": ""}})
            self.assertEqual(len(result["fetched_pages"]), 1)
            fetcher.return_value.fetch_many.assert_called_once()

    def test_fetch_ranks_and_extracts_offsets_and_survives_errors(self):
        results = [
            {"title": "forum", "url": "https://forum.example/a", "snippet": "short"},
            {"title": "official documentation database", "url": "https://docs.example.org/guide", "snippet": "database official documentation"},
            {"title": "database paper", "url": "https://arxiv.org/abs/123", "snippet": "database paper"},
            {"title": "duplicate", "url": "https://docs.example.org/other", "snippet": "database"},
        ]
        page = FetchedPage(url="https://docs.example.org/guide", raw_url="https://docs.example.org/guide", method="direct_http", text="body", markdown="# Guide\n\nDetailed database evidence.", http_status=200)
        with patch.object(settings, "deepsearch_enable_research_fetcher", True), patch.object(settings, "deepsearch_selective_fetch_max_urls", 2), patch("agent.workflows.nodes.SearchManager") as manager, patch("agent.workflows.nodes.ContentFetcher") as fetcher:
            manager.return_value.search.return_value = results
            fetcher.return_value.fetch_many.return_value = [page]
            result = search_node({"query": "database", "search_mode": "deep"})
            urls = fetcher.return_value.fetch_many.call_args.args[0]
            self.assertEqual(urls, ["https://docs.example.org/guide", "https://arxiv.org/abs/123"])
            self.assertEqual(result["passages"][0]["heading_path"], ["Guide"])
            self.assertIn("start_char", result["passages"][0])
            fetcher.return_value.fetch_many.side_effect = TimeoutError("timeout")
            self.assertEqual(len(search_node({"query": "database", "search_mode": "deep"})["search_results"]), 4)

    def test_writer_receives_many_sources_and_precompressed_passage(self):
        seen = []
        class Writer:
            def bind(self, **kwargs): return self
            def invoke(self, messages, config=None):
                seen.extend(messages)
                return SimpleNamespace(content="报告 [来源1]", usage_metadata={"total_tokens": 100})

        # Unique text keeps the aggregator's semantic deduplication from collapsing sources.
        words = ["apple", "banana", "cherry", "dragonfruit", "elderberry", "fig", "grape", "hazelnut"]
        results = [{"query": "database", "title": word, "url": f"https://{word}.example/doc", "snippet": (word + " ") * 150} for word in words]
        passage = {"url": "https://apple.example/doc", "text": "Unique high density evidence 42 percent.", "heading_path": ["Metrics"], "start_char": 10, "end_char": 48}
        with patch("agent.workflows.nodes.ModelFactory.for_task", return_value=Writer()):
            result = deep_writer_node({"input": "database comparison", "search_results": results, "passages": [passage], "verifier_agent_result": {"claims": [{"status": "contradicted", "claim": "conflict marker"}]}}, {"configurable": {"deepsearch_max_tokens": 30000, "deepsearch_max_seconds": 120}})
        prompt = "\n".join(str(m.content) for m in seen)
        self.assertEqual(result["writer_agent_result"]["status"], "completed")
        self.assertGreater(result["deepsearch_artifacts"]["context_result_count"], 5)
        self.assertIn("Unique high density evidence", prompt)
        self.assertIn("Metrics", prompt)
        self.assertIn("结构化证据账本", prompt)
        self.assertGreater(len(prompt), 5 * 350)
        self.assertTrue(result["compressed_knowledge"]["facts"])
        self.assertEqual(result["compressed_knowledge"]["conflicts"][0]["claim"], "conflict marker")

    def test_writer_ledger_preserves_rag_excerpt_when_budget_is_tight(self):
        from agent.workflows.writer_evaluator_nodes import _writer_evidence_ledger
        rag = {"url": "rag://note#chunk-0", "title": "内部笔记", "content": "", "score": 0.1}
        web = {"url": "https://example.org", "title": "方法论", "content": "background " * 100, "score": 0.2}
        passage = {"url": rag["url"], "text": ("模块 A：P95 延迟 42ms，QPS 1180，内存 256MB。" * 6), "heading_path": ["指标"]}
        ledger = _writer_evidence_ledger([web, rag], [passage], {}, "模块 A 性能", 300)
        rag_entry = next(item for item in ledger if item["url"].startswith("rag://"))
        self.assertGreaterEqual(len(rag_entry["passages"][0]["text"]), 150)
        self.assertIn("42ms", rag_entry["passages"][0]["text"])

    def test_exhausted_budget_uses_rules_without_model(self):
        state = {"input": "database", "search_results": [{"url": "https://example.org/doc", "title": "doc", "snippet": "evidence"}], "deepsearch_artifacts": {"research_budget": {"max_tokens": 100, "tokens_used": 100}}}
        with patch("agent.workflows.nodes.ModelFactory.for_task") as model:
            result = deep_writer_node(state, {"configurable": {"deepsearch_max_tokens": 100}})
        model.assert_not_called()
        self.assertEqual(result["writer_agent_result"]["status"], "skipped")
        self.assertEqual(result["deepsearch_artifacts"]["research_budget"]["tokens_used"], 100)
        self.assertTrue(result["compressed_knowledge"]["facts"])


if __name__ == "__main__":
    unittest.main()
