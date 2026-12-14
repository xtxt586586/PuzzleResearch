# PuzzleResearch 功能与验收矩阵

状态说明：

- **已实现**：仓库内有对应实现，并有自动化测试覆盖主要行为。
- **待集成验收**：代码和模拟测试已具备，但仍依赖真实服务、凭据、运行环境或人工体验验收。
- **待完善**：功能契约、行为或视觉仍需进一步完善。

## Agent 与研究工作流

| 能力 | 状态 | 实现范围 |
|---|---|---|
| LangGraph AgentState、路由与条件工作流 | 已实现 | direct、web、agent、deep、clarify 路径及错误降级 |
| Agent Profile 与工具策略 | 已实现 | 工具白名单/阻止、策略映射、调用限制、结果驱动重新规划 |
| 工具审批、恢复和取消 | 已实现 | checkpoint 中断、恢复请求、运行状态和取消事件 |
| 线性与树状 Deep Research | 已实现 | 查询规划、并发分支、预算控制、续轮和节点事件 |
| 异构研究 Agent 协同 | 已实现 | Coordinator 分派 `web` / `rag` / `analysis` 任务；不同任务使用独立工具白名单和结构化结果契约 |
| 研究证据与质量回路 | 已实现 | 来源整理、选择性深抓、写作前压缩、证据账本、知识缺口、Claim 验证、评估和修订 |
| ClaimVerifier 与定向补研 | 已实现 | 数字/年份/实体一致性核查、可选语义核验；冲突或未支持主张回流 `missing_topics` 触发定向补搜 |
| Deep Research 工作区交付 | 已实现 | 自动生成 `reports/final_report.md`、可选 `reports/statistics.json`，并通过 SSE 和工作区 API 透传 |
| 上下文压缩、记忆和提示管理 | 已实现 | 会话摘要、短期/长期记忆适配和集中提示管理 |

## 工具与服务

| 能力 | 状态 | 实现范围 |
|---|---|---|
| 搜索与网页读取 | 已实现 | 多 Provider、fallback、缓存、feed/学术搜索、抓取和来源登记 |
| Python、规划、任务清单与人工确认 | 已实现 | 参数校验、执行限制、任务状态和人工交互 |
| RAG 与文档处理 | 已实现 | 用户隔离的本地文档上传/解析/检索，Deep Research `rag` worker 产出 `rag://...#chunk-N` 证据；真实向量后端仍依赖配置 |
| RAGFlow 外部检索 | 待集成验收 | `RAG_PROVIDER=ragflow`、HTTP 检索响应归一化和租户参数透传；尚未联调真实 RAGFlow 服务 |
| 浏览器、电脑操作与截图 | 待集成验收 | 会话工具、流式动作和截图；依赖浏览器/桌面运行环境 |
| MCP 客户端与工具发现 | 待集成验收 | 配置、诊断、工具刷新和调用；需要真实 MCP 服务做联调 |
| 文档、表格、演示文稿、图像和工作区工具 | 已实现 | 生成/读写接口和对应 SDK/API；仍需按目标 OS 验收外部应用兼容性 |

## 产品与接口

| 能力 | 状态 | 实现范围 |
|---|---|---|
| FastAPI API、OpenAPI、SSE | 已实现 | 聊天/研究流、运行事件、取消、会话和服务接口 |
| 会话、版本、证据、分享与协作 | 已实现 | 所有权校验、状态恢复、评论和版本接口 |
| Web 工作台 | 待集成验收 | 聊天、会话导航、研究活动、设置、工作区与扩展面板；最近冒烟只验证页面 HTTP 200，未完成完整交互点击验收 |
| Python 与 TypeScript SDK | 已实现 | API、SSE、会话、工具、研究和服务接口测试 |
| ASR/TTS、触发器与导出 | 待集成验收 | API/前端集成已实现；需供应商凭据、Webhook 目标和真实媒体验收 |
| PostgreSQL/Redis 与 Docker | 待集成验收 | Compose 含后端、PostgreSQL、Redis；本次真实冒烟使用内存回退，未验证真实持久化恢复 |

## Deep Research 第四阶段补充

| 能力 | 状态 | 实现范围 |
|---|---|---|
| 工作区报告与统计制品 | 已实现 | `finalize_node` 将最终报告和结构化统计写入会话工作区；SSE 白名单允许受信任的 `report` / `file` 制品 URL |
| 证据 API 兼容归一化 | 已实现 | `api/routes/sessions.py` 将旧 checkpoint 中字符串形式的 `heading_path` 安全归一化为列表，保持 `/evidence` schema 兼容 |
| RAGFlow 适配器 | 待集成验收 | 配置校验、HTTPX 检索调用、chunk 归一化和错误降级已有实现；需要真实服务和凭据验证 |

## 自动化质量门

- Python：`.venv\Scripts\python.exe -m unittest discover -s tests -q`，最近一次全量运行 1047 项，1 项跳过，其余通过。
- Web：在 `web` 目录执行 `npm test`，Next.js production build、TypeScript 检查和 8 组 Node 测试通过。
- TypeScript SDK：在 `sdk/typescript` 目录执行 `npm test`，TypeScript 构建和 18 组脚本测试通过。
- Python SDK：安装构建及 `test_sdk*.py` 回归测试，19 项通过。
- 真实冒烟：本机后端 `/health`、`/ready` 和前端页面 HTTP 200；执行 1 个短研究问题，真实模型约 7425 Token、1 次搜索、约 16.78 秒，收到研究阶段事件、`completion`/`done`，生成报告和统计制品；临时 RAG 上传成功，最终状态含公网 URL 和 `rag://...#chunk-0` 证据，工作区报告与统计文件可下载。测试使用内存存储回退，未做大规模压测、真实 RAGFlow 联调或完整浏览器交互点击验收。
- `/evidence` 回归：真实冒烟发现旧 checkpoint 的字符串 `heading_path` 会导致 500；已在 `api/routes/sessions.py` 增加安全归一化，并新增 API 回归测试验证列表格式兼容。
- Docker 集成：本次步骤 C 未重新启动 Docker；Docker、PostgreSQL、Redis 和数据卷恢复仍需在目标环境单独验收。
- 研究树检查点、分支结果恢复、失败分支的部分证据与统计有专门回归测试。

## 完成判定与剩余验收

目前可判定主要功能代码路径和自动化质量门已建立。项目完成前还需：

1. 在目标配置下继续进行多轮真实 Web/Deep Research 验收，并逐条核对引用与结论的支持关系。
2. 联调真实 RAGFlow，并验证 RAGFlow 超时、鉴权失败和空结果降级。
3. 验证 Docker Compose、PostgreSQL/Redis 检查点和数据卷恢复，并按目标环境验收 MCP、浏览器/桌面操作。
4. 逐页检查前端交互和视觉表现，补充人工验收记录。
5. 确认公开 API 与两个 SDK 的路径、参数、事件和错误语义没有契约漂移。
