import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent.workflows.claim_verifier import ClaimStatus, ClaimVerifier
from agent.workflows.nodes import evaluator_node
from common.config import settings


class ClaimVerifierTests(unittest.TestCase):
    def test_extract_claims_skips_headings_and_reference_lists(self):
        report = """# Milvus 2026 研究报告
正文研究表明，2024年企业的部署成本增长了20%，需要关注长期运维。
## 参考来源
[来源 1] 2024 年增长研究：https://example.com/2024
## 进一步研究
数据显示，2025年部署成本下降了10%，需要继续核对证据。
"""
        claims = ClaimVerifier().extract_claims(report)
        self.assertEqual(len(claims), 2)
        self.assertTrue(all("https://" not in claim for claim in claims))
        self.assertTrue(all(not claim.startswith("#") for claim in claims))

    def test_unsupported_claim_is_reported(self):
        checks = ClaimVerifier().verify_report(
            "2024年该公司营收增长了20%，并在海外市场创下历史新高。",
            [{
                "results": [{
                    "url": "https://example.com/product",
                    "summary": "The company launched a new product line for developers.",
                }]
            }],
        )
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0].status, ClaimStatus.UNSUPPORTED)

    def test_conflicting_evidence_is_contradicted(self):
        checks = ClaimVerifier().verify_report(
            "The company's revenue increased in 2024 according to the annual report.",
            [{
                "results": [{
                    "url": "https://example.com/earnings?utm_source=test",
                    "summary": "The company's revenue did not increase in 2024 and decreased by 5%.",
                }]
            }],
        )
        self.assertEqual(checks[0].status, ClaimStatus.CONTRADICTED)
        self.assertEqual(checks[0].evidence_urls, ["https://example.com/earnings"])

    def test_passage_evidence_is_attached_to_verified_claim(self):
        checks = ClaimVerifier().verify_report(
            "The company's revenue increased in 2024 according to the annual report.",
            [],
            passages=[{
                "url": "https://example.com/earnings?utm_source=test",
                "text": "In 2024, the company's revenue increased by 5% year over year.",
                "snippet_hash": "passage_123",
                "quote": "In 2024, the company's revenue increased by 5% year over year.",
                "heading_path": ["Results"],
            }],
        )
        self.assertEqual(checks[0].status, ClaimStatus.VERIFIED)
        self.assertEqual(checks[0].evidence_passages[0]["snippet_hash"], "passage_123")

    def test_numeric_year_and_entity_mismatch_is_not_verified(self):
        check = ClaimVerifier().verify_claim(
            "2024年A公司营收增长35%",
            [{"url": "https://example.com/a", "text": "2023年B公司营收增长18%"}],
        )
        self.assertNotEqual(check.status, ClaimStatus.VERIFIED)
        self.assertIn("年份", check.notes)
        self.assertIn("数值", check.notes)

    def test_same_scope_numeric_conflict_is_contradicted(self):
        check = ClaimVerifier().verify_claim(
            "2024年A公司营收增长35%",
            [{"url": "https://example.com/a", "text": "2024年A公司营收增长18%"}],
        )
        self.assertEqual(check.status, ClaimStatus.CONTRADICTED)
        self.assertIn("35", check.notes)
        self.assertIn("18", check.notes)

    def test_same_paragraph_multi_entity_numeric_claim_uses_local_scope(self):
        check = ClaimVerifier().verify_claim(
            "模块 A 的 P95 延迟为 42",
            [{"url": "rag://note#chunk-0", "text": "模块 A：P95 延迟 42ms，QPS 1180，内存 256MB。模块 B：P95 延迟 58ms，QPS 920，内存 384MB。模块 C：P95 延迟 35ms，QPS 1350，内存 192MB。"}],
        )
        self.assertEqual(check.status, ClaimStatus.VERIFIED)

    def test_extract_claims_skips_markdown_tables_and_recommendations(self):
        report = """| 模块 | P95 延迟 |\n|---|---|\n| A | 42ms |\n建议采集 P50/P95/P99 并补充测试环境。\n研究数据显示模块 A 的 P95 延迟为 42ms。"""
        claims = ClaimVerifier().extract_claims(report)
        self.assertEqual(len(claims), 1)
        self.assertIn("42ms", claims[0])

    def test_unitless_number_matches_unit_bearing_evidence(self):
        check = ClaimVerifier().verify_claim(
            "模块 A 的延迟为 42",
            [{"url": "rag://note#chunk-0", "text": "模块 A 的延迟为 42ms。"}],
        )
        self.assertEqual(check.status, ClaimStatus.VERIFIED)

    def test_semantic_verifier_can_refine_high_risk_claim(self):
        calls = []

        class FakeResponse:
            content = '{"checks":[{"id":"c1","status":"contradicted","notes":"证据明确否定该结论"}]}'

        def invoke(messages):
            calls.append(messages)
            return FakeResponse()

        checks = ClaimVerifier().verify_report(
            "The company's revenue increased in 2024 according to the annual report.",
            [],
            passages=[{
                "url": "https://example.com/earnings",
                "text": "The company's revenue increased in 2024.",
                "quote": "The company's revenue increased in 2024.",
            }],
            semantic_invoke=invoke,
        )
        self.assertEqual(checks[0].status, ClaimStatus.CONTRADICTED)
        self.assertEqual(len(calls), 1)

    def test_deep_evaluator_gate_persists_claims_and_forces_revision(self):
        class FakeModel:
            def invoke(self, messages, config=None):
                return SimpleNamespace(
                    content=json.dumps({
                        "verdict": "pass",
                        "evaluation": "good",
                        "eval_dimensions": {
                            "accuracy": 0.9,
                            "completeness": 0.9,
                            "citation": 0.9,
                        },
                        "missing_topics": [],
                    }),
                    usage_metadata={"total_tokens": 31},
                )

        state = {
            "route": "deep",
            "input": "revenue trend",
            "draft_report": "The company's revenue increased in 2024 according to the annual report.",
            "final_report": "The company's revenue increased in 2024 according to the annual report.",
            "search_results": [{
                "url": "https://example.com/earnings",
                "title": "Earnings",
                "snippet": "",
                "content": "The company's revenue did not increase in 2024 and decreased by 5%.",
            }],
            "sources": [{"url": "https://example.com/earnings", "title": "Earnings"}],
            "deepsearch_artifacts": {"phase": "synthesized"},
        }
        with patch.object(settings, "claim_verifier_gate_max_contradicted", 0), patch.object(
            settings, "claim_verifier_gate_max_unsupported", 0
        ), patch("agent.workflows.nodes.ModelFactory.for_task", return_value=FakeModel()):
            result = evaluator_node(
                state,
                config={"configurable": {"deepsearch_max_tokens": 100000}},
            )

        self.assertEqual(result["verdict"], "revise")
        self.assertEqual(
            result["deepsearch_artifacts"]["claims"][0]["status"],
            "contradicted",
        )
        self.assertEqual(
            result["deepsearch_artifacts"]["claim_verifier"]["contradicted_count"],
            1,
        )
        self.assertEqual(result["verifier_agent_result"]["status"], "completed")
        self.assertEqual(
            result["deepsearch_artifacts"]["verifier_agent"]["task_id"],
            result["verifier_agent_result"]["task_id"],
        )
        self.assertGreaterEqual(
            result["deepsearch_artifacts"]["research_budget"]["tokens_used"],
            31,
        )


if __name__ == "__main__":
    unittest.main()
