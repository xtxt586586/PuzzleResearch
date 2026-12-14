import {
  getApiBaseUrl,
  type ChatMessage,
  type RuntimeEvent,
} from "../../lib/api"
import type { EvidenceSource } from "../../lib/evidence-api"
import type { ResearchTreeSummary } from "../../lib/research-tree"
import { firstPendingInterrupt } from "../../lib/runtime-event-lifecycle"
import type { GeneratedArtifact } from "../../lib/saved-artifacts"
import { finalResponseNodes } from "./constants"
import type {
  ChatImageAttachment,
  PendingInterrupt,
  ResearchQuality,
  TaskBoard,
  TaskBoardItem,
  TaskStatus,
  ToolCall,
  UiMessage,
} from "./types"

export function audioFormatFromMimeType(mimeType: string): string {
  const normalized = mimeType.toLowerCase()

  if (normalized.includes("webm")) return "webm"
  if (normalized.includes("ogg")) return "ogg"
  if (normalized.includes("mp4") || normalized.includes("m4a")) return "m4a"
  if (normalized.includes("wav")) return "wav"

  return "webm"
}

export function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer)
  const chunkSize = 0x8000
  let binary = ""

  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(
      ...bytes.subarray(offset, offset + chunkSize),
    )
  }

  return window.btoa(binary)
}

export async function imageFileToAttachment(
  file: File,
): Promise<ChatImageAttachment> {
  const mime = file.type.toLowerCase()
  if (!mime.startsWith("image/")) {
    throw new Error(`“${file.name}”不是支持的图片文件。`)
  }

  const data = arrayBufferToBase64(await file.arrayBuffer())
  return {
    id: crypto.randomUUID(),
    name: file.name,
    mime,
    data,
    preview: `data:${mime};base64,${data}`,
    size: file.size,
  }
}

export function interruptSubject(kind: PendingInterrupt["kind"]): string {
  switch (kind) {
    case "human_review": return "报告"
    case "draft_review": return "初稿"
    case "sources_review": return "来源"
    case "plan_review": return "研究计划"
    case "tool_approval": return "工具"
    default: return "操作"
  }
}

export function interruptWaitMessage(kind: PendingInterrupt["kind"]): string {
  switch (kind) {
    case "human_review": return "等待最终报告审核"
    case "draft_review": return "等待初稿审核"
    case "sources_review": return "等待来源审核"
    case "plan_review": return "等待研究计划审核"
    case "tool_approval": return "等待工具审批"
    default: return "等待确认"
  }
}

export function interruptApprovedMessage(kind: PendingInterrupt["kind"]): string {
  switch (kind) {
    case "human_review": return "报告审核通过，研究已恢复。"
    case "draft_review": return "初稿审核通过，开始质量评估。"
    case "sources_review": return "来源审核通过，开始撰写报告。"
    case "plan_review": return "研究计划已批准，开始搜索。"
    default: return `${interruptSubject(kind)}已批准，研究已恢复。`
  }
}

export function interruptEditedMessage(kind: PendingInterrupt["kind"]): string {
  switch (kind) {
    case "human_review": return "报告修改已提交，研究已恢复。"
    case "draft_review": return "初稿修改已提交，开始质量评估。"
    case "sources_review": return "补充要求已提交，开始撰写报告。"
    case "plan_review": return "研究计划已修改，研究已恢复。"
    default: return "修改后的工具已执行，研究已恢复。"
  }
}

export function interruptRejectedMessage(kind: PendingInterrupt["kind"]): string {
  switch (kind) {
    case "human_review": return "报告未通过人工审核。"
    case "draft_review": return "初稿审核后取消了本次研究。"
    case "sources_review": return "来源审核后取消了本次研究。"
    case "plan_review": return "研究计划已取消。"
    default: return `已拒绝${interruptSubject(kind)}。`
  }
}

export function asRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

export function normalizePendingInterrupt(
  payload: unknown,
  assistantId: string,
): PendingInterrupt | null {
  const root = asRecord(payload)
  const first = firstPendingInterrupt(payload)
  if (first === null) return null
  const firstRecord = asRecord(first)
  const value = asRecord(firstRecord?.value) ?? firstRecord ?? root

  if (!value) return null

  const prompts = Array.isArray(value.prompts)
    ? value.prompts.map(asRecord).filter(Boolean) as Array<Record<string, unknown>>
    : []
  const prompt = prompts[0]
  const rawActionRequests = value.action_requests ?? prompt?.action_requests
  const actionRequests = Array.isArray(rawActionRequests)
    ? rawActionRequests.map(asRecord).filter(Boolean) as Array<Record<string, unknown>>
    : []
  const rawToolCalls =
    value.tool_calls ??
    prompt?.tool_calls ??
    root?.tool_calls ??
    rawActionRequests
  const parsedToolCalls = Array.isArray(rawToolCalls)
    ? rawToolCalls.map(asRecord).filter(Boolean) as Array<Record<string, unknown>>
    : []
  const toolCalls = parsedToolCalls.length > 0
    ? parsedToolCalls
    : typeof value.tool_name === "string"
      ? [{
          tool_name: value.tool_name,
          arguments: value.arguments,
        }]
      : []
  const firstToolCall = toolCalls[0]
  const rawAllowedTools = Array.isArray(value.allowed_tools)
    ? value.allowed_tools
    : actionRequests.map((item) => item.name)
  const allowedTools = rawAllowedTools
    .filter((item): item is string => typeof item === "string")
    .map((item) => item.trim())
    .filter(Boolean)
  const toolName = String(
    firstToolCall?.tool_name ?? firstToolCall?.name ?? "",
  ).trim()
  const rawContent = value.content ?? prompt?.content ?? root?.content
  const contentText = typeof rawContent === "string" ? rawContent : ""
  const rawSnapshot = value.snapshot ?? prompt?.snapshot ?? root?.snapshot
  const snapshotText = typeof rawSnapshot === "string" ? rawSnapshot : ""
  const kind: PendingInterrupt["kind"] =
    value.type === "plan_review" ||
    prompt?.type === "plan_review"
      ? "plan_review"
      : value.type === "sources_review" ||
        prompt?.type === "sources_review"
        ? "sources_review"
      : value.type === "draft_review" ||
        prompt?.type === "draft_review"
        ? "draft_review"
      : value.type === "human_review" ||
    prompt?.type === "human_review" ||
    (!toolName && Boolean(contentText) && (
      value.checkpoint === "final" ||
      typeof value.instruction === "string" ||
      typeof prompt?.instruction === "string"
    ))
        ? "human_review"
        : value.type === "tool_approval" || toolName
        ? "tool_approval"
        : "generic"

  const stringList = (candidate: unknown): string[] => {
    if (typeof candidate === "string") return [candidate]
    return Array.isArray(candidate)
      ? candidate.filter((item): item is string => typeof item === "string")
      : []
  }
  const configuredActions = [
    ...stringList(value.available_actions),
    ...stringList(value.allowed_decisions),
    ...stringList(prompt?.available_actions),
  ]
  if (Array.isArray(value.review_configs)) {
    for (const item of value.review_configs) {
      configuredActions.push(
        ...stringList(asRecord(item)?.allowed_decisions),
      )
    }
  }
  const actionAliases: Record<string, string> = {
    accept: "approve",
    approved: "approve",
    modify: "edit",
    deny: "reject",
    rejected: "reject",
  }
  const availableActions = Array.from(new Set(
    configuredActions
      .map((item) => item.trim().toLowerCase())
      .filter(Boolean)
      .map((item) => actionAliases[item] ?? item),
  ))
  if (availableActions.length === 0) {
    availableActions.push("approve", "edit")
  }

  const rawArguments = firstToolCall?.arguments ?? firstToolCall?.args ?? {}
  let argumentsText = "{}"
  try {
    argumentsText = JSON.stringify(rawArguments, null, 2) ?? "{}"
  } catch {
    argumentsText = "{}"
  }
  const message = String(
    value.message ??
      prompt?.message ??
      value.instruction ??
      prompt?.instruction ??
      value.reason ??
      root?.message ??
      (kind === "human_review"
        ? "请审核最终报告。"
        : kind === "plan_review"
          ? "请审核研究计划。"
        : "执行前需要你的确认。"),
  ).trim()

  return {
    assistantId,
    kind,
    message: message || "执行前需要你的确认。",
    availableActions,
    allowedTools: allowedTools.length > 0
      ? allowedTools
      : toolName
        ? [toolName]
        : [],
    toolName,
    argumentsText,
    contentText,
    snapshotText,
  }
}

export function researchNodeStatusLabel(
  status: ResearchTreeSummary["nodes"][number]["status"],
): string {
  switch (status) {
    case "running":
      return "进行中"
    case "completed":
      return "已完成"
    case "empty":
      return "无结果"
    case "failed":
      return "失败"
    case "skipped":
      return "已跳过"
    default:
      return "待开始"
  }
}

export function researchDimensionLabel(value: string): string {
  const labels: Record<string, string> = {
    freshness: "时效",
    official: "官方资料",
    evidence: "数据证据",
    risk: "风险与局限",
    implementation: "实践与实施",
  }
  return labels[value] ?? value
}

export function researchBudgetReasonLabel(reason?: string): string {
  switch (reason) {
    case "time_budget_exceeded":
      return "达到时间上限"
    case "token_budget_exceeded":
      return "达到令牌上限"
    case "search_budget_exceeded":
      return "达到检索次数上限"
    default:
      return "预算使用情况"
  }
}

export function normalizeToolSequence(
  value: unknown,
): number | undefined {
  const numberValue =
    typeof value === "number"
      ? value
      : Number(value)

  return Number.isInteger(numberValue) &&
    numberValue > 0
    ? numberValue
    : undefined
}

export function summarizeToolCalls(
  toolCalls: ToolCall[],
): Array<ToolCall & { count: number }> {
  const summary: Array<ToolCall & { count: number }> = []

  for (const toolCall of toolCalls) {
    const existing = summary.find(
      (item) =>
        item.name === toolCall.name &&
        item.status === toolCall.status,
    )

    if (existing) {
      existing.count += 1
      existing.detail ||= toolCall.detail
      continue
    }

    summary.push({
      ...toolCall,
      count: 1,
    })
  }

  return summary
}

export function isAbortError(error: unknown): boolean {
  return (
    (error instanceof DOMException &&
      error.name === "AbortError") ||
    (error instanceof Error &&
      error.name === "AbortError")
  )
}

export function isPlannerPayload(value: string): boolean {
  const candidate = value.trim()

  if (!candidate.startsWith("{") || !candidate.endsWith("}")) {
    return false
  }

  try {
    const parsed = JSON.parse(candidate) as unknown

    return (
      parsed !== null &&
      typeof parsed === "object" &&
      "queries" in parsed &&
      "reasoning" in parsed
    )
  } catch {
    return false
  }
}

export function isFinalTextEvent(
  event: RuntimeEvent,
  content: string,
): boolean {
  const node =
    typeof event.data.node === "string"
      ? event.data.node
      : ""

  return (
    !isPlannerPayload(content) &&
    (!node || finalResponseNodes.has(node))
  )
}

export function userFacingErrorMessage(value: string): string {
  const normalized = value.toLowerCase()

  if (
    normalized.includes("insufficient balance") ||
    normalized.includes("insufficient_balance")
  ) {
    return "模型服务余额不足，请更换模型或补充服务额度。"
  }

  if (
    normalized.includes("invalid_api_key") ||
    normalized.includes("incorrect api key")
  ) {
    return "模型密钥无效，请检查相关配置。"
  }

  if (
    normalized.includes("failed to fetch") ||
    normalized.includes("networkerror") ||
    normalized.includes("network request failed")
  ) {
    return "无法连接到服务，请检查后端是否已启动。"
  }

  const requestStatus = value.match(
    /(?:chat request failed|request failed)\D*(\d{3})/i,
  )
  if (requestStatus) {
    return `请求未能完成（HTTP ${requestStatus[1]}），请稍后重试。`
  }

  return /[\u3400-\u9fff]/.test(value)
    ? value
    : "研究过程中发生错误，请稍后重试。"
}

export function localizeRuntimeStatus(value: string): string {
  const status = value.trim()

  if (!status) {
    return "正在处理请求…"
  }

  if (status.startsWith("开始执行：")) {
    return "正在执行研究流程"
  }

  if (/[\u3400-\u9fff]/.test(status)) {
    return status
  }

  const knownStatuses: Record<string, string> = {
    processing: "正在处理请求…",
    planning: "正在规划研究步骤…",
    searching: "正在搜索资料…",
    completed: "研究已完成",
    cancelled: "研究已取消",
    failed: "研究失败",
  }

  return knownStatuses[status.toLowerCase()] ?? "正在处理请求…"
}

export function messageStatusLabel(status?: string): string {
  if (!status) {
    return ""
  }

  const labels: Record<string, string> = {
    Processing: "处理中",
    Completed: "已完成",
    Cancelled: "已取消",
    Failed: "失败",
    Restored: "已恢复",
  }

  return labels[status] ?? status
}

export function sessionStatusLabel(status: string): string {
  const labels: Record<string, string> = {
    active: "进行中",
    running: "进行中",
    paused: "已暂停",
    completed: "已完成",
    complete: "已完成",
    failed: "失败",
    cancelled: "已取消",
    canceled: "已取消",
    pending: "等待中",
  }

  return labels[status.toLowerCase()] ?? "状态未知"
}

export function sessionRouteLabel(route: string): string {
  const labels: Record<string, string> = {
    direct: "直接回答",
    agent: "智能体",
    deep: "深度研究",
  }

  return labels[route.toLowerCase()] ?? "研究"
}

export function toolDisplayName(name: string): string {
  const labels: Record<string, string> = {
    ask_human: "向用户提问",
    web_search: "网页搜索",
    crawl_url: "网页抓取",
    crawl_urls: "批量网页抓取",
    write_file: "创建工作区文件",
    update_file: "更新工作区文件",
    read_file: "读取工作区文件",
    list_files: "查看工作区文件",
    str_replace: "替换文件内容",
    delete_file: "删除工作区文件",
    upload_file: "上传二进制文件",
    download_file: "读取二进制文件",
    execute_command: "执行工作区命令",
    check_output: "查看命令输出",
    kill_process: "终止后台命令",
    list_processes: "列出后台命令",
    install_package: "安装工作区依赖",
    expose_port: "查看本地端口",
    scaffold_web_project: "创建 Web 项目",
    deploy_web_project: "启动 Web 项目",
    python_executor: "Python 代码执行器",
    browser_search: "浏览器搜索",
    browser_navigate: "浏览器导航",
    browser_click: "浏览器点击",
    browser_back: "返回上一页",
    browser_extract_text: "提取网页文本",
    browser_list_links: "列出网页链接",
    browser_reset: "重置浏览器",
    browser_screenshot: "网页截图",
  }

  return labels[name] ?? name
}

export function resolveApiUrl(value: string): string {
  if (/^(?:https?:|data:|blob:)/i.test(value)) {
    return value
  }

  const normalized = value.startsWith("/")
    ? value
    : `/${value}`

  return `${getApiBaseUrl()}${normalized}`
}

export function safeMarkdownUrl(value: string): string {
  if (/^data:image\/svg\+xml;base64,[A-Za-z0-9+/]+={0,2}$/i.test(value)) {
    return value
  }

  const colon = value.indexOf(":")
  const questionMark = value.indexOf("?")
  const numberSign = value.indexOf("#")
  if (
    colon === -1 ||
    (questionMark !== -1 && colon > questionMark) ||
    (numberSign !== -1 && colon > numberSign) ||
    /^(https?|ircs?|mailto|xmpp)$/i.test(value.slice(0, colon))
  ) {
    return value
  }

  return ""
}

export function speechTextFromMarkdown(markdown: string): string {
  return markdown
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/!?\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/^\s{0,3}#{1,6}\s+/gm, "")
    .replace(/^\s*(?:[-*+] |\d+\. )/gm, "")
    .replace(/[>*_~]/g, "")
    .replace(/\s+/g, " ")
    .trim()
}

export async function requestReportExport(
  threadId: string,
  format: "markdown" | "html" | "json" | "pdf" | "docx",
  messages: ChatMessage[],
): Promise<Blob> {
  const response = await fetch(
    `${getApiBaseUrl()}/api/export/${encodeURIComponent(
      threadId,
    )}?format=${format}`,
    {
      method: "POST",
      credentials: "include",
      headers: {
        Accept:
          format === "json"
            ? "application/json"
            : format === "html"
              ? "text/html"
              : format === "markdown"
                ? "text/markdown"
                : format === "pdf"
                  ? "application/pdf"
                  : "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        messages: messages.map(({ role, content }) => ({
          role,
          content,
        })),
      }),
    },
  )

  if (!response.ok) {
    throw new Error(`报告导出失败：${response.status}`)
  }

  return response.blob()
}

export function browserActionLabel(action: string): string {
  const labels: Record<string, string> = {
    search_completed: "搜索完成",
    navigate_completed: "页面已打开",
    click_completed: "已点击链接",
    back_completed: "已返回上一页",
    text_extracted: "已提取正文",
    links_listed: "已整理链接",
    session_reset: "浏览器会话已重置",
    screenshot: "已截取页面",
  }

  return labels[action] ?? action.replaceAll("_", " ")
}

export function normalizeGeneratedArtifact(
  value: unknown,
  fallbackId: string,
): GeneratedArtifact | undefined {
  if (value === null || typeof value !== "object") {
    return undefined
  }

  const record = value as Record<string, unknown>
  const rawType = String(record.type ?? "text").toLowerCase()
  const type = [
    "code",
    "image",
    "text",
    "file",
    "report",
    "chart",
  ].includes(rawType)
    ? (rawType as GeneratedArtifact["type"])
    : "text"
  const title = String(
    record.title ?? record.name ?? "生成内容",
  ).trim()
  const content =
    record.content !== undefined
      ? valueToDisplayText(record.content)
      : record.text !== undefined
        ? valueToDisplayText(record.text)
        : undefined
  const url = String(
    record.url ?? record.download_url ?? "",
  ).trim()
  const mimeType = String(
    record.mime_type ?? record.mimeType ?? "",
  ).trim()

  if (!content && !url) {
    return undefined
  }

  return {
    id: String(record.id ?? fallbackId),
    type,
    title: title || "生成内容",
    content: content || undefined,
    url: url || undefined,
    mimeType: mimeType || undefined,
  }
}

export function generatedArtifactTypeLabel(
  type: GeneratedArtifact["type"],
): string {
  const labels: Record<GeneratedArtifact["type"], string> = {
    code: "代码",
    image: "图片",
    text: "文本",
    file: "文件",
    report: "报告",
    chart: "图表",
  }

  return labels[type]
}

export function evidencePercent(value: unknown): number | undefined {
  const number = Number(value)

  if (!Number.isFinite(number)) {
    return undefined
  }

  return Math.round(Math.max(0, Math.min(1, number)) * 100)
}

export function evidenceClaimStatus(status: string): {
  label: string
  className: string
} {
  const normalized = status.trim().toLowerCase()

  if (
    normalized.includes("contradict") ||
    normalized.includes("conflict")
  ) {
    return { label: "存在冲突", className: "contradicted" }
  }

  if (
    normalized.includes("unsupported") ||
    normalized.includes("missing")
  ) {
    return { label: "缺少证据", className: "unsupported" }
  }

  if (
    normalized.includes("support") ||
    normalized.includes("verified") ||
    normalized.includes("confirm")
  ) {
    return { label: "有证据支持", className: "supported" }
  }

  return { label: status || "待核验", className: "pending" }
}

export function extractGeneratedArtifacts(
  event: RuntimeEvent,
): GeneratedArtifact[] {
  const rawResult = event.data.result
  const resultRecord =
    rawResult !== null &&
    typeof rawResult === "object" &&
    !Array.isArray(rawResult)
      ? (rawResult as Record<string, unknown>)
      : undefined
  const resultTool =
    resultRecord?.tool_name ??
    resultRecord?.tool ??
    resultRecord?.name
  const tool = String(
    event.data.tool ??
      event.data.tool_name ??
      event.data.name ??
      event.data.tool_display_name ??
      resultTool ??
      "tool",
  ).trim()
  const normalizedTool = tool
    .toLowerCase()
    .replace(/[\s_-]+/g, "")
  const isPythonExecutor =
    normalizedTool === "pythonexecutor" ||
    (normalizedTool.includes("python") &&
      (normalizedTool.includes("executor") ||
        normalizedTool.includes("执行器") ||
        normalizedTool.includes("代码执行")))
  const action = String(
    event.data.action ?? event.type,
  ).trim()
  const url = String(
    event.data.page_url ?? event.data.url ?? "",
  ).trim()
  const title = String(
    event.data.title ?? "",
  ).trim()
  const screenshotUrl = String(
    event.data.screenshot_url ?? "",
  ).trim()
  const id = String(
    event.data.event_id ??
      `${tool}:${action}:${url}:${screenshotUrl}`,
  )
  const generatedArtifacts: GeneratedArtifact[] = []

  if (event.type === "tool_screenshot" && screenshotUrl) {
    generatedArtifacts.push({
      id: `screenshot:${id}`,
      type: "image",
      title: title || "浏览器页面截图",
      url: screenshotUrl,
      mimeType: "image/png",
    })
  }

  const rawArtifacts =
    event.data.artifacts ?? resultRecord?.artifacts

  if (Array.isArray(rawArtifacts)) {
    rawArtifacts.forEach((item, index) => {
      const normalized = normalizeGeneratedArtifact(
        item,
        `artifact:${id}:${index}`,
      )

      if (normalized) {
        generatedArtifacts.push(normalized)
      }
    })
  }

  const eventName = String(
    event.data.event_type ?? "",
  ).toLowerCase()
  const isToolResult =
    event.type === "tool_result" ||
    event.type === "tool_end" ||
    (event.type === "tool" &&
      !eventName.includes("start") &&
      !eventName.includes("retry"))

  if (
    isToolResult &&
    generatedArtifacts.length === 0 &&
    isPythonExecutor
  ) {
    const rawOutput = [
      event.data.output,
      event.data.stdout,
      resultRecord?.output,
      resultRecord?.stdout,
      resultRecord?.value,
      resultRecord?.content,
      typeof rawResult === "string" ? rawResult : undefined,
      event.data.value,
    ].find(
      (value) =>
        value !== undefined &&
        value !== null &&
        (typeof value !== "string" || value.trim().length > 0),
    )
    const output = valueToDisplayText(rawOutput).trim()

    if (output) {
      generatedArtifacts.push({
        id: `python-output:${id}`,
        type: "text",
        title: "Python 执行结果",
        content: output,
        mimeType: "text/plain",
      })
    }
  }

  return generatedArtifacts
}

export function contentToText(value: unknown): string {
  if (typeof value === "string") {
    return value
  }

  if (Array.isArray(value)) {
    return value
      .map((item) => {
        if (
          item !== null &&
          typeof item === "object" &&
          "text" in item
        ) {
          return String(
            (item as { text: unknown }).text,
          )
        }

        return String(item)
      })
      .join("")
  }

  if (
    value !== null &&
    typeof value === "object" &&
    "text" in value
  ) {
    return String(
      (value as { text: unknown }).text,
    )
  }

  return value === undefined || value === null
    ? ""
    : String(value)
}

export function valueToDisplayText(value: unknown): string {
  if (typeof value === "string") {
    return value
  }

  if (
    value !== null &&
    typeof value === "object"
  ) {
    try {
      return JSON.stringify(value)
    } catch {
      return contentToText(value)
    }
  }

  return contentToText(value)
}

export function normalizeEvidenceSources(
  value: unknown,
): EvidenceSource[] {
  if (!Array.isArray(value)) {
    return []
  }

  const sources: EvidenceSource[] = []
  const seen = new Set<string>()

  for (const item of value) {
    if (item === null || typeof item !== "object") {
      continue
    }

    const record = item as Record<string, unknown>
    const url = String(
      record.url ?? record.rawUrl ?? "",
    ).trim()

    if (!url || seen.has(url)) {
      continue
    }

    seen.add(url)

    let domain: string | null = null
    try {
      domain = new URL(url).hostname
    } catch {
      domain = null
    }

    sources.push({
      title: String(
        record.title ?? domain ?? url,
      ).trim(),
      url,
      rawUrl:
        typeof record.rawUrl === "string"
          ? record.rawUrl
          : null,
      domain:
        typeof record.domain === "string"
          ? record.domain
          : domain,
      provider:
        typeof record.provider === "string"
          ? record.provider
          : null,
      publishedDate:
        typeof record.publishedDate === "string"
          ? record.publishedDate
          : typeof record.published_date === "string"
            ? record.published_date
            : null,
    })
  }

  return sources
}

export function normalizeResearchQuality(
  value: Record<string, unknown>,
): ResearchQuality | undefined {
  const asNumber = (candidate: unknown) => {
    const number = Number(candidate)
    return Number.isFinite(number) ? number : undefined
  }

  const missingTopics = Array.isArray(
    value.missing_topics,
  )
    ? value.missing_topics
        .map((topic) => String(topic).trim())
        .filter(Boolean)
    : []

  const overallScore = asNumber(
    value.overall_score ?? value.quality_overall_score,
  )
  const citationCoverage = asNumber(
    value.citation_coverage ?? value.citation_coverage_score,
  )
  const sourceCount = asNumber(value.source_count)
  const citedSourceCount = asNumber(value.cited_source_count)
  const gapCount = asNumber(value.gap_count)
  const sufficient =
    typeof value.sufficient === "boolean" ? value.sufficient : undefined
  const summary =
    typeof value.summary === "string" ? value.summary : undefined

  if (
    overallScore === undefined &&
    citationCoverage === undefined &&
    sourceCount === undefined &&
    citedSourceCount === undefined &&
    gapCount === undefined &&
    sufficient === undefined &&
    !summary &&
    missingTopics.length === 0
  ) {
    return undefined
  }

  return {
    overallScore,
    citationCoverage,
    sourceCount,
    citedSourceCount,
    gapCount,
    sufficient,
    summary,
    missingTopics,
  }
}

export function normalizeTaskBoard(
  value: Record<string, unknown>,
): TaskBoard | undefined {
  if (!Array.isArray(value.task_list)) {
    return undefined
  }

  const allowedStatuses = new Set<TaskStatus>([
    "pending",
    "running",
    "completed",
    "failed",
    "cancelled",
  ])
  const sections: TaskBoard["sections"] = []

  for (const group of value.task_list) {
    if (group === null || typeof group !== "object") continue
    const record = group as Record<string, unknown>
    const rawSection = record.section
    const section =
      rawSection !== null && typeof rawSection === "object"
        ? (rawSection as Record<string, unknown>)
        : {}
    const tasks: TaskBoardItem[] = []

    if (Array.isArray(record.tasks)) {
      for (const rawTask of record.tasks) {
        if (rawTask === null || typeof rawTask !== "object") continue
        const task = rawTask as Record<string, unknown>
        const status = String(task.status ?? "pending") as TaskStatus
        if (!allowedStatuses.has(status)) continue
        tasks.push({
          id: String(task.id ?? crypto.randomUUID()),
          content: String(task.content ?? ""),
          status,
          progress: Math.max(
            0,
            Math.min(100, Number(task.progress) || 0),
          ),
          result:
            typeof task.result === "string" ? task.result : undefined,
          error:
            typeof task.error === "string" ? task.error : undefined,
        })
      }
    }

    sections.push({
      id: String(section.id ?? `section-${sections.length}`),
      title: String(section.title ?? "任务"),
      tasks,
    })
  }

  const rawProgress =
    value.progress !== null && typeof value.progress === "object"
      ? (value.progress as Record<string, unknown>)
      : {}
  const numberValue = (key: string) => {
    const number = Number(rawProgress[key])
    return Number.isFinite(number) ? Math.max(0, number) : 0
  }

  return {
    sections,
    progress: {
      total: numberValue("total"),
      completed: numberValue("completed"),
      running: numberValue("running"),
      failed: numberValue("failed"),
      pending: numberValue("pending"),
      cancelled: numberValue("cancelled"),
      progressPercent: Math.min(100, numberValue("progress_percent")),
    },
  }
}

export function restoreSessionMessages(
  value: unknown,
): UiMessage[] {
  if (!Array.isArray(value)) {
    return []
  }

  const restored: UiMessage[] = []

  value.forEach((item, index) => {
    if (
      item === null ||
      typeof item !== "object"
    ) {
      return
    }

    const record = item as Record<string, unknown>

    const rawRole = String(
      record.role ?? record.type ?? "",
    ).toLowerCase()

    if (
      rawRole.includes("system") ||
      rawRole.includes("tool")
    ) {
      return
    }

    const role: ChatMessage["role"] =
      rawRole.includes("human") ||
      rawRole === "user"
        ? "user"
        : "assistant"

    const content = contentToText(
      record.content,
    )

    if (!content.trim()) {
      return
    }

    restored.push({
      id: `restored-${index}`,
      role,
      content,
      status:
        role === "assistant"
          ? "Restored"
          : undefined,
    })
  })

  return restored
}
