"""Compatibility facade re-exporting LangGraph workflow nodes."""

from __future__ import annotations

import json
import hashlib
import time
import re
import asyncio
import logging
import random
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from typing import Dict,Any
from collections.abc import Mapping

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage,HumanMessage,SystemMessage
from langgraph.types import interrupt
from langchain_core.runnables import RunnableConfig

from agent.core.model_factory import ModelFactory
from agent.core.middleware import clear_tool_results_for_context
from agent.core.state import AgentState,QueryState
from agent.parsers import XMLToolParser
from agent.core.profile import AgentProfile
from agent.core.smart_router import smart_route
from agent.prompts import get_prompt_manager
from common.config import settings
from tools.search import (
    SearchManager,
    get_default_search_runtime_state,
)
from tools.registry import ToolRegistry
from tools.builtin import create_default_registry
from agent.core.event_stream import (
    get_emitter_sync,
)
from agent.workflows.stuck_middleware import detect_stuck, inject_stuck_hint
from agent.workflows.research_tree import (
    ResearchTree,
    ResearchNodeStatus,
    TreeExplorationBudgetExceeded,
    TreeExplorer,
)

from agent.workflows.knowledge_gap import (
    analyze_research_quality,
    normalize_knowledge_gap_analysis,
)
from agent.workflows.research_budget import (
    add_budget_tokens,
    budget_state_fields,
    estimate_tokens,
    model_call_tokens,
    new_research_budget,
    refresh_research_budget,
    set_budget_elapsed,
)
from agent.workflows.domain_router import (
    DomainClassifier,
    ResearchDomain,
    build_provider_profile,
)
from agent.workflows.result_aggregator import ResultAggregator
from agent.workflows.evidence_passages import passages_from_fetched_pages
from agent.workflows.query_strategy import (
    analyze_query_coverage,
    backfill_diverse_queries,
    build_quality_diagnostics,
    merge_query_history,
    new_query_history_entries,
)
from agent.workflows.compressor import ResearchCompressor
from agent.workflows.viz_planner import (
    finalize_report_visualizations,
)
from agent.workflows.claim_verifier import ClaimStatus, ClaimVerifier
from agent.workflows.planner_agent import PlannerAgent, PlannerTask
from agent.workflows.role_agents import (
    EvaluatorAgent,
    EvaluatorTask,
    VerifierAgent,
    VerifierTask,
    WriterAgent,
    WriterTask,
)
from agent.workflows import quality_assessor
from tools.research import ContentFetcher


from agent.workflows.node_shared import *  # noqa: F401,F403
from agent.workflows.routing_review_nodes import *  # noqa: F401,F403
from agent.workflows.research_nodes import *  # noqa: F401,F403
from agent.workflows.writer_evaluator_nodes import *  # noqa: F401,F403
from agent.workflows.agent_loop_nodes import *  # noqa: F401,F403


from agent.workflows.node_shared import (  # noqa: F401
    _TODO_TOOL_NAMES,
    _DEFAULT_TODO_SYSTEM_PROMPT,
    _build_model_user_content,
    _research_budget_for,
    _store_research_budget,
    _record_research_model_usage,
    _research_budget_allows_call,
    _budget_limited_research_report,
    _compact_report_for_evaluation,
    _extract_response_text,
    _parse_json_object,
    _parse_plan_response,
    _normalize_planner_query,
    _append_source_references,
    _select_deep_search_results,
    _get_agent_profile,
    _profile_allows_rag_search,
    _apply_agent_system_prompt,
    _get_agent_tool_registry,
    nodes_attr,
)
from agent.workflows.routing_review_nodes import (  # noqa: F401
    _configured_route,
    _hitl_checkpoint_enabled,
    _normalize_reviewed_queries,
    _reviewed_tree_fields,
    _content_review_decision,
    _format_source_review_snapshot,
)
from agent.workflows.research_nodes import (  # noqa: F401
    _estimate_deepsearch_tokens,
    _normalize_research_topic,
    _estimate_search_result_tokens,
)
from agent.workflows.writer_evaluator_nodes import (  # noqa: F401
    _evaluate_report_node,
)
from agent.workflows.agent_loop_nodes import (  # noqa: F401
    _emit_tool_stream_event,
    _make_tool_event,
    _tool_call_signature,
    _has_prior_tool_call,
    _get_cached_tool_results,
    _limit_tool_result,
    _tool_definition_to_openai_schema,
    _extract_native_tool_calls,
    _select_agent_tools,
    _tool_requires_approval,
    _agent_tool_candidate_names,
)

__all__ = [
    "logger",
    "router_node",
    "sources_review_node",
    "draft_review_node",
    "plan_review_node",
    "clarify_node",
    "direct_answer_node",
    "finalize_node",
    "human_review_node",
    "web_plan_node",
    "deep_plan_node",
    "deep_followup_plan_node",
    "search_node",
    "deep_linear_search_node",
    "deep_tree_search_node",
    "writer_node",
    "deep_writer_node",
    "verifier_agent_node",
    "_evaluate_report_node",
    "evaluator_node",
    "revise_node",
    "should_use_agent_fast_path",
    "agent_fast_path_node",
    "_emit_tool_stream_event",
    "_select_agent_tools",
    "agent_plan_node",
    "agent_tool_node",
]
