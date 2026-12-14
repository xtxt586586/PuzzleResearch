from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field, StrictBool, field_validator

from common.audio_services import DEFAULT_VOICE
from common.config import settings


class ASRRequest(BaseModel):
    audio_data: str
    format: str = "wav"
    sample_rate: int = 16000
    language_hints: list[str] | None = None


class TTSRequest(BaseModel):
    text: str
    voice: str = DEFAULT_VOICE

    @field_validator("text")
    @classmethod
    def _normalize_text(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "text 不能为空。"
            )

        return normalized


class SessionSummaryResponse(BaseModel):
    thread_id: str
    status: str
    topic: str
    created_at: str
    updated_at: str
    route: str
    has_report: bool
    revision_count: int
    message_count: int
    agent_id: str
    user_id: str
    owner_id: str = "anonymous"


class SessionListResponse(BaseModel):
    count: int
    sessions: list[SessionSummaryResponse]


class SessionStateResponse(BaseModel):
    thread_id: str
    status: str
    state: dict[str, Any]
    interrupts: list[Any]
    checkpoint_id: str | None = None
    checkpoint_ts: str = ""
    parent_checkpoint_id: str | None = None
    deepsearch_artifacts: dict[str, Any] = Field(
        default_factory=dict
    )


class SessionResumeRequest(BaseModel):
    resume_value: Any = None
    additional_input: str | None = None
    update_state: dict[str, Any] | None = None


class InterruptResumeRequest(BaseModel):
    approved: bool | None = None
    resume_value: Any = None
    action: str | None = None
    feedback: str | None = None
    modifications: dict[str, Any] | None = None


class ShareRequest(BaseModel):
    permissions: str = "view"
    expires_hours: int | None = 72


class CommentRequest(BaseModel):
    content: str = Field(min_length=1, max_length=10000)
    message_id: str | None = None


class SessionComment(BaseModel):
    id: str
    thread_id: str
    message_id: str | None = None
    author: str
    content: str
    created_at: str
    updated_at: str


class CommentsResponse(BaseModel):
    comments: list[SessionComment]
    count: int


class SessionVersion(BaseModel):
    id: str
    thread_id: str
    version_number: int
    label: str
    created_at: str
    snapshot_size: int


class VersionsResponse(BaseModel):
    versions: list[SessionVersion]
    count: int


class AgentHealthResponse(BaseModel):
    agents_count: int
    agent_ids: list[str]
    tool_registry_total_tools: int
    enhanced_tool_discovery_enabled: bool
    enhanced_tool_discovery_recursive: bool
    rag_enabled: bool
    search_strategy: str
    search_engines: list[str]
    search_providers_available: list[str]
    rag_embedding: dict[str, Any]


class ToolRegistryState(BaseModel):
    total_tools: int
    enabled_tools: int
    deprecated_tools: int
    total_calls: int
    total_successes: int
    overall_success_rate: float
    most_used: list[dict[str, Any]]
    by_type: dict[str, int]
    tags: list[str]


class ToolRegistryTool(BaseModel):
    name: str
    description: str
    parameters: list[dict[str, Any]]
    enabled: bool
    source: str
    tool_type: str
    return_type: str | None = None
    module_name: str = ""
    class_name: str = ""
    function_name: str = ""
    version: str = "1.0.0"
    tags: list[str] = Field(default_factory=list)
    call_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    last_called: str | None = None
    average_duration_ms: float = 0.0
    deprecated: bool = False
    deprecation_message: str | None = None
    success_rate: float = 0.0


class ToolRegistryResponse(BaseModel):
    stats: ToolRegistryState
    tools: list[ToolRegistryTool]


class ToolRegistryRefreshResponse(BaseModel):
    discovered: int
    total_tools: int


class ProviderCircuitSnapshot(BaseModel):
    is_open: bool = False
    consecutive_failures: int = 0
    opened_for_seconds: float | None = None
    resets_in_seconds: float | None = None


class SearchProviderSnapshot(BaseModel):
    name: str
    configured: bool = False
    available: bool = False
    healthy: bool = False
    reason: str = ""
    calls: int = 0
    successes: int = 0
    failures: int = 0
    empty_results: int = 0
    last_error: str = ""
    total_calls: int = 0
    success_count: int = 0
    error_count: int = 0
    success_rate: float = 0.0
    avg_latency_ms: float = 0.0
    avg_result_quality: float = 0.0
    last_error_time: str | None = None
    circuit: ProviderCircuitSnapshot = Field(
        default_factory=ProviderCircuitSnapshot
    )


class SearchProviderResponse(BaseModel):
    providers: list[SearchProviderSnapshot]


class SearchProviderResetResponse(BaseModel):
    reset: bool
    message: str


class PublicConfigDefaults(BaseModel):
    port: int
    primary_model: str
    reasoning_model: str


class PublicConfigFeatures(BaseModel):
    mcp_enabled: bool
    sandbox_mode: str
    prometheus_enabled: bool
    tracing_enabled: bool


class PublicConfigStreamEndpoint(BaseModel):
    protocol: str
    endpoint: str


class PublicConfigStreaming(BaseModel):
    chat: PublicConfigStreamEndpoint
    research: PublicConfigStreamEndpoint
    events: PublicConfigStreamEndpoint
    browser: PublicConfigStreamEndpoint


class PublicConfigModels(BaseModel):
    default: str
    options: list[str]


class PublicConfigResponse(BaseModel):
    version: str
    defaults: PublicConfigDefaults
    features: PublicConfigFeatures
    streaming: PublicConfigStreaming
    models: PublicConfigModels


class SandboxBrowserConfigured(BaseModel):
    e2b_api_key: bool
    sandbox_template_browser: bool
    e2b_code_interpreter: bool
    playwright: bool


class SandboxBrowserDeepResult(BaseModel):
    ok: bool
    latency_ms: int
    frame_bytes: int | None = None
    error: str | None = None


class SandboxBrowserDiagnoseResponse(BaseModel):
    ready: bool
    missing: list[str]
    sandbox_mode: str
    allow_internet: bool
    configured: SandboxBrowserConfigured
    deep: SandboxBrowserDeepResult | None = None


class MCPServerDiagnostic(BaseModel):
    server_id: str
    transport: str
    status: str
    loaded_tools: int
    message: str | None = None


class MCPDiagnoseResponse(BaseModel):
    enabled: bool
    status: str
    ready: bool
    server_count: int
    connected_count: int
    servers: list[MCPServerDiagnostic]


class Message(BaseModel):
    role: str
    content: str


class SearchMode(BaseModel):
    useWebSearch: bool = False
    useAgent: bool = False
    useDeepSearch: bool = False


class ImagePayload(BaseModel):
    name: str | None = None
    data: str
    mime: str | None = None


class CancelRequest(BaseModel):
    reason: str = "用户取消"


class AgentUpsertRequest(BaseModel):
    id: str | None = None
    name: str
    description: str = ""
    system_prompt: str = ""
    model: str = ""
    enabled_tools: dict[str, bool] = Field(
        default_factory=dict
    )
    mcp_servers: dict[str, StrictBool] | None = None
    metadata: dict[str, Any] = Field(
        default_factory=dict
    )

    @field_validator("id")
    @classmethod
    def _normalize_id(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        normalized = value.strip()
        return normalized or None

    @field_validator("name")
    @classmethod
    def _normalize_name(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("名称不能为空。")

        return normalized


class AgentRecordResponse(BaseModel):
    id: str
    name: str
    description: str
    system_prompt: str
    model: str
    enabled_tools: dict[str, bool]
    mcp_servers: dict[str, bool] | None
    metadata: dict[str, Any]
    created_at: str
    updated_at: str


class AgentListsResponse(BaseModel):
    agents: list[AgentRecordResponse]


class SearchCacheStatsResponse(BaseModel):
    size: int
    max_size: int
    hits: int
    similar_hits: int
    misses: int
    hit_rate: float


class SearchCacheStateResponse(BaseModel):
    stats: SearchCacheStatsResponse


class SearchCacheClearResponse(BaseModel):
    cleared: bool


class RunEvidenceSummary(BaseModel):
    sources_count: int = 0
    unsupported_claims_count: int = 0
    freshness_ratio_30d: float | None = None
    citation_coverage: float | None = None
    query_coverage_score: float | None = None
    freshness_warning: str | None = None
    claim_verifier_total: int | None = None
    claim_verifier_verified: int | None = None
    claim_verifier_unsupported: int | None = None
    claim_verifier_contradicted: int | None = None


class RunMetricsResponse(BaseModel):
    run_id: str
    model: str
    route: str = ""
    started_at: str
    ended_at: str | None = None
    duration_ms: float
    first_token_ms: float | None = None
    event_count: int
    model_call_count: int = 0
    nodes_started: dict[str, int]
    nodes_completed: dict[str, int]
    node_durations_ms: dict[str, list[float]] = Field(default_factory=dict)
    tool_durations_ms: dict[str, list[float]] = Field(default_factory=dict)
    phase_durations_ms: dict[str, list[float]] = Field(default_factory=dict)
    errors: list[str]
    cancelled: bool
    evidence_summary: RunEvidenceSummary


class ExportRequest(BaseModel):
    format: str = "html"
    title: str | None = None
    template: str = "default"


class SupportChatRequest(BaseModel):
    message: str
    user_id: str | None = "default_user"
    stream: bool = False

    @field_validator("message")
    @classmethod
    def _normalize_message(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "message 不能为空。"
            )

        return normalized


class SupportChatResponse(BaseModel):
    content: str
    role: str = "assistant"
    timestamp: str


class ScheduledTriggerRequest(BaseModel):
    name: str
    description: str = ""
    schedule: str
    timezone: str = "Asia/Shanghai"
    run_immediately: bool = False
    agent_id: str = "default"
    task: str
    task_params: dict[str, Any] = Field(
        default_factory=dict
    )
    tags: list[str] = Field(
        default_factory=list
    )
    user_id: str | None = None


class WebhookTriggerRequest(BaseModel):
    name: str
    description: str = ""
    agent_id: str = "default"
    task: str
    task_params: dict[str, Any] = Field(
        default_factory=dict
    )
    http_methods: list[str] = Field(
        default_factory=lambda: ["POST"]
    )
    require_auth: bool = False
    rate_limit: int | None = None
    tags: list[str] = Field(
        default_factory=list
    )
    user_id: str | None = None


class EventTriggerRequest(BaseModel):
    name: str
    description: str = ""
    event_type: str
    event_source: str | None = None
    event_filters: dict[str, Any] = Field(
        default_factory=dict
    )
    debounce_seconds: int = 0
    agent_id: str = "default"
    task: str
    task_params: dict[str, Any] = Field(
        default_factory=dict
    )
    tags: list[str] = Field(
        default_factory=list
    )
    user_id: str | None = None


class GraphInterruptResumeRequest(BaseModel):
    thread_id: str
    payload: Any
    model: str | None = None
    search_mode: SearchMode | None = None
    agent_id: str | None = None

    @field_validator("search_mode", mode="before")
    @classmethod
    def _coerce_search_mode(
        cls,
        value: Any,
    ) -> SearchMode | None:
        return _coerce_search_mode_input(value)


class MCPConfigPayload(BaseModel):
    enable: bool | None = None
    servers: dict[str, Any] | None = None


def _normalize_search_mode(
    search_mode: SearchMode | Mapping[str, Any] | str | None,
) -> dict[str, Any]:
    if isinstance(search_mode, SearchMode):
        use_web = search_mode.useWebSearch
        use_agent = search_mode.useAgent
        use_deep = search_mode.useDeepSearch

    elif isinstance(search_mode, Mapping):
        use_web = bool(
            search_mode.get(
                "useWebSearch",
                search_mode.get("use_web", False)
            )
        )
        use_agent = bool(
            search_mode.get(
                "useAgent",
                search_mode.get("use_agent", False)
            )
        )
        use_deep = bool(
            search_mode.get(
                "useDeepSearch",
                search_mode.get("use_deep", False)
            )
        )

        if not (use_web or use_agent or use_deep):
            raw_mode = str(
                search_mode.get("mode", "")
            ).strip().lower()

            if raw_mode == "web":
                use_web = True
            elif raw_mode == "agent":
                use_agent = True
            elif raw_mode == "deep":
                use_agent = True
                use_deep = True

    elif isinstance(search_mode, str):
        mode = search_mode.strip().lower()

        use_web = mode in {
            "web",
            "search",
            "tavily",
        }

        use_agent = mode in {
            "agent",
            "mcp",
            "deep",
            "deep_agent",
            "deep-agent",
            "ultra",
        }
        use_deep = mode in {
            "deep",
            "deep_agent",
            "deep-agent",
            "ultra",
        }

    else:
        use_web = False
        use_agent = False
        use_deep = False

    if use_deep:
        use_agent = True

    if use_agent:
        mode = "deep" if use_deep else "agent"
    elif use_web:
        mode = "web"
    else:
        mode = "direct"

    return {
        "use_web": use_web,
        "use_agent": use_agent,
        "use_deep": use_deep,
        "use_deep_prompt": use_deep,
        "mode": mode,
    }


def _coerce_search_mode_input(
    value: Any,
) -> SearchMode | None:
    if value is None:
        return None

    if isinstance(value, SearchMode):
        return value

    normalized = _normalize_search_mode(value)

    return SearchMode(
        useWebSearch=normalized["use_web"],
        useAgent=normalized["use_agent"],
        useDeepSearch=normalized["use_deep"],
    )


class ChatRequest(BaseModel):
    messages: list[Message]
    stream: bool = True
    model: str | None = None
    search_mode: SearchMode | None = None
    agent_id: str | None = None
    mcp_server_id: str | None = None
    user_id: str | None = None
    project_id: str | None = None
    thread_id: str | None = None
    images: list[ImagePayload] | None = None

    @field_validator("search_mode", mode="before")
    @classmethod
    def _coerce_search_mode(
        cls,
        value: Any,
    ) -> SearchMode | None:
        return _coerce_search_mode_input(value)


class ResearchMemoryCreateRequest(BaseModel):
    kind: Literal["research_preference", "project_context"]
    content: str = Field(min_length=1, max_length=4000)
    project_id: str | None = Field(default=None, max_length=128)

    @field_validator("content")
    @classmethod
    def _normalize_memory_content(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("记忆内容不能为空")
        return normalized

    @field_validator("project_id")
    @classmethod
    def _normalize_project_id(cls, value: str | None) -> str | None:
        normalized = str(value or "").strip()
        return normalized or None


class ReportExportRequest(BaseModel):
    messages: list[Message]


class ResearchRequest(BaseModel):
    query: str
    model: str | None = None
    search_mode: SearchMode | None = None
    agent_id: str | None = None
    user_id: str | None = None
    images: list[ImagePayload] | None = None

    @field_validator("search_mode", mode="before")
    @classmethod
    def _coerce_search_mode(
        cls,
        value: Any,
    ) -> SearchMode | None:
        return _coerce_search_mode_input(value)


class ChatResponse(BaseModel):
    id: str
    content: str
    role: str = "assistant"
    timestamp: str


class EvidenceSource(BaseModel):
    title: str = ""
    url: str
    rawUrl: str | None = None
    domain: str | None = None
    provider: str | None = None
    publishedDate: str | None = None


class EvidenceClaimEvidence(BaseModel):
    url: str
    snippet_hash: str | None = None
    quote: str | None = None
    heading_path: list[str] | None = None


class EvidenceClaim(BaseModel):
    claim: str
    status: str
    evidence_urls: list[str] = Field(default_factory=list)
    evidence_passages: list[EvidenceClaimEvidence] = Field(
        default_factory=list
    )
    score: float = 0.0
    notes: str = ""


class FetchPageItem(BaseModel):
    url: str
    raw_url: str
    method: str
    text: str | None = None
    title: str | None = None
    published_date: str | None = None
    retrieved_date: str | None = None
    retrieved_at: str | None = None
    markdown: str | None = None
    http_status: int | None = None
    error: str | None = None
    attempts: int = 1


class EvidencePassageItem(BaseModel):
    url: str
    text: str
    start_char: int
    end_char: int
    heading: str | None = None
    heading_path: list[str] | None = None
    page_title: str | None = None
    retrieved_at: str | None = None
    method: str | None = None
    quote: str | None = None
    snippet_hash: str | None = None


class EvidenceResponse(BaseModel):
    sources: list[EvidenceSource] = Field(default_factory=list)
    claims: list[EvidenceClaim] = Field(default_factory=list)
    quality_summary: dict[str, Any] = Field(default_factory=dict)
    fetched_pages: list[FetchPageItem] = Field(default_factory=list)
    passages: list[EvidencePassageItem] = Field(default_factory=list)


class ResearchTreeResponse(BaseModel):
    thread_id: str
    tree: dict[str, Any] = Field(
        default_factory=dict
    )
    quality: dict[str, Any] = Field(
        default_factory=dict
    )
