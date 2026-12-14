import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent.workflows.writer_evaluator_nodes import (
    _apply_verifier_quality_gate,
    revise_node,
)
from agent.workflows.knowledge_gap import (
    analyze_research_quality,
    normalize_knowledge_gap_analysis,
)
from agent.workflows.research_tree import (
    ResearchNodeStatus,
    ResearchTree,
)


class ResearchQualityTests(unittest.TestCase):
    def test_verifier_gate_returns_precise_claim_gaps_for_followup(self):
        state = {
            "route": "deep",
            "thread_id": "quality",
            "deepsearch_epoch": 1,
            "verifier_agent_result": {
                "task_id": "verifier-quality-1",
                "status": "completed",
                "claims": [{
                    "claim": "2024年A公司营收增长35%",
                    "status": "unsupported",
                    "notes": "年份和数值没有得到证据支持",
                    "evidence_urls": [],
                    "evidence_passages": [],
                }],
                "verified_count": 0,
                "unsupported_count": 1,
                "contradicted_count": 0,
            },
        }
        with patch("agent.workflows.writer_evaluator_nodes.settings.claim_verifier_gate_max_unsupported", 0):
            result = _apply_verifier_quality_gate(state, {}, "pass", "初始评估", [])
        self.assertEqual(result[0], "revise")
        self.assertTrue(any("2024年A公司营收增长35%" in topic for topic in result[2]))
        self.assertTrue(any("数值" in topic for topic in result[2]))

    def test_revision_prompt_contains_verifier_details_and_passages(self):
        captured = []

        class FakeModel:
            def bind(self, **_kwargs):
                return self

            def invoke(self, messages, config=None):
                captured.extend(messages)
                return SimpleNamespace(
                    content="修订后的报告 [来源1]",
                    usage_metadata={"total_tokens": 20},
                )

        state = {
            "input": "研究主题",
            "route": "deep",
            "deepsearch_mode": "tree",
            "draft_report": "原始报告 [来源1]",
            "search_results": [{"title": "来源", "url": "https://example.test/source", "snippet": "证据"}],
            "passages": [{
                "url": "https://example.test/source",
                "heading_path": ["结果"],
                "text": "2024年A公司营收为100亿元。",
            }],
            "verifier_agent_result": {
                "claims": [{
                    "claim": "2024年A公司营收为120亿元",
                    "status": "contradicted",
                    "notes": "数值不匹配：主张120，证据100",
                    "evidence_urls": ["https://example.test/source"],
                    "evidence_passages": [{"quote": "2024年A公司营收为100亿元。"}],
                }],
            },
            "deepsearch_artifacts": {
                "research_budget": {
                    "max_tokens": 10000, "tokens_used": 0,
                    "max_seconds": 120, "elapsed_seconds": 0, "stop_reason": "",
                },
            },
        }
        with patch("agent.workflows.nodes.ModelFactory.for_task", return_value=FakeModel()):
            revise_node(state, {"configurable": {"deepsearch_max_tokens": 10000, "deepsearch_max_seconds": 120}})
        prompt = "\n".join(str(message.content) for message in captured)
        self.assertIn("2024年A公司营收为120亿元", prompt)
        self.assertIn("数值不匹配", prompt)
        self.assertIn("2024年A公司营收为100亿元", prompt)

    def test_knowledge_gap_analysis_normalizes_priority_and_coverage(self):
        result = normalize_knowledge_gap_analysis(
            {
                "overall_coverage": 1.2,
                "confidence": -0.1,
                "gaps": [
                    {
                        "aspect": "市场风险",
                        "importance": "HIGH",
                        "reason": "缺少量化证据",
                    },
                    {"aspect": " 市场风险 ", "importance": "low"},
                    {"aspect": "用户案例", "importance": "unknown"},
                ],
                "suggested_queries": [
                    "官方市场风险数据",
                    "官方市场风险数据",
                ],
                "covered_aspects": ["定义", "定义"],
            },
            coverage_threshold=0.8,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result["overall_coverage"], 1.0)
        self.assertEqual(result["confidence"], 0.0)
        self.assertEqual(
            result["gaps"],
            [
                {
                    "aspect": "市场风险",
                    "importance": "high",
                    "reason": "缺少量化证据",
                },
                {
                    "aspect": "用户案例",
                    "importance": "medium",
                    "reason": "",
                },
            ],
        )
        self.assertEqual(result["suggested_queries"], ["官方市场风险数据"])
        self.assertEqual(result["covered_aspects"], ["定义"])
        self.assertFalse(result["is_sufficient"])

    def test_knowledge_gap_analysis_accepts_coverage_without_high_priority_gaps(self):
        result = normalize_knowledge_gap_analysis(
            {
                "overall_coverage": 0.85,
                "gaps": [{"aspect": "未来趋势", "importance": "medium"}],
            }
        )

        self.assertTrue(result["is_sufficient"])

    def test_tree_records_query_results(self):
        tree = ResearchTree.from_queries(
            "LangGraph",
            [
                "LangGraph 官方文档",
                "LangGraph 状态图教程",
            ],
            max_branches=4,
        )

        tree.record_results(
            [
                {
                    "query": "LangGraph 官方文档",
                    "title": "Official",
                    "url": "https://example.com/docs",
                },
                {
                    "query": "LangGraph 官方文档",
                    "title": "Guide",
                    "url": "https://example.com/guide",
                },
            ]
        )
        tree.finalize()

        payload = tree.to_dict()

        branch_nodes = [
            node
            for node in payload["nodes"]
            if node["depth"] == 1
        ]

        self.assertEqual(
            len(branch_nodes),
            2,
        )

        completed = next(
            node
            for node in branch_nodes
            if node["query"]
            == "LangGraph 官方文档"
        )

        self.assertEqual(
            completed["status"],
            ResearchNodeStatus.COMPLETED.value,
        )
        self.assertEqual(
            completed["result_count"],
            2,
        )

    def test_quality_requires_body_citations(self):
        quality = analyze_research_quality(
            report=(
                "报告正文没有引用。"
                "\n\n参考来源：\n"
                "[来源 1] Official"
            ),
            sources=[
                {
                    "title": "Official",
                    "url": "https://example.com",
                },
            ],
            citation_threshold=0.6,
        )

        self.assertEqual(
            quality.citation_coverage,
            0.0,
        )
        self.assertFalse(
            quality.sufficient
        )
        self.assertIn(
            "报告引用覆盖率不足",
            quality.missing_topics,
        )

    def test_quality_accepts_cited_sources(self):
        quality = analyze_research_quality(
            report=(
                "结论来自 [来源 1]。"
                "\n\n参考来源：\n"
                "[来源 1] Official"
            ),
            sources=[
                {
                    "title": "Official",
                    "url": "https://example.com",
                },
            ],
            citation_threshold=0.6,
        )

        self.assertEqual(
            quality.citation_coverage,
            1.0,
        )
        self.assertTrue(
            quality.sufficient
        )


if __name__ == "__main__":
    unittest.main()
