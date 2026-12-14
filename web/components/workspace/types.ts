import type { LucideIcon } from "lucide-react"
import type { ChatMessage, ImagePayload } from "../../lib/api"
import type { ResearchTreeBudget, ResearchTreeSummary } from "../../lib/research-tree"
import type { GeneratedArtifact } from "../../lib/saved-artifacts"

export type VoiceInputState =
  | "idle"
  | "checking"
  | "recording"
  | "recognizing"
  | "processing"
export type ChatImageAttachment = ImagePayload & {
  id: string
  preview: string
  size: number
}
export type BrowserSpeechRecognitionResult = {
  0: { transcript: string }
  isFinal: boolean
}
export type BrowserSpeechRecognitionEvent = {
  resultIndex: number
  results: ArrayLike<BrowserSpeechRecognitionResult>
}
export type BrowserSpeechRecognitionLike = {
  lang: string
  interimResults: boolean
  continuous: boolean
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null
  onerror: ((event: { error: string }) => void) | null
  onend: (() => void) | null
  start(): void
  stop(): void
  abort(): void
}
export type BrowserSpeechRecognitionConstructor = new () => BrowserSpeechRecognitionLike
export type UiMessage = ChatMessage & {
  id: string
  attachments?: ChatImageAttachment[]
  status?: string
  steps?: string[]
  toolCalls?: ToolCall[]
  researchPlan?: ResearchPlan
  researchTree?: ResearchTreeSummary
  researchBudget?: ResearchTreeBudget
  quality?: ResearchQuality
  taskBoard?: TaskBoard
  browserActivities?: BrowserActivity[]
  generatedArtifacts?: GeneratedArtifact[]
}
export type PendingInterrupt = {
  assistantId: string
  kind:
    | "tool_approval"
    | "human_review"
    | "plan_review"
    | "sources_review"
    | "draft_review"
    | "generic"
  message: string
  availableActions: string[]
  allowedTools: string[]
  toolName: string
  argumentsText: string
  contentText: string
  snapshotText: string
}
export type ResearchPlan = {
  queries: string[]
  reasoning?: string
  mode?: string
}
export type ResearchQuality = {
  overallScore?: number
  citationCoverage?: number
  sourceCount?: number
  citedSourceCount?: number
  gapCount?: number
  sufficient?: boolean
  summary?: string
  missingTopics: string[]
}
export type TaskStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
export type TaskBoardItem = {
  id: string
  content: string
  status: TaskStatus
  progress: number
  result?: string
  error?: string
}
export type TaskBoard = {
  sections: Array<{
    id: string
    title: string
    tasks: TaskBoardItem[]
  }>
  progress: {
    total: number
    completed: number
    running: number
    failed: number
    pending: number
    cancelled: number
    progressPercent: number
  }
}
export type ToolCall = {
  id: string
  name: string
  status: "running" | "completed" | "failed"
  detail?: string
  callCount?: number
  attempt?: number
}
export type ToolCallMetadata = {
  callCount?: number
  attempt?: number
}
export type BrowserActivity = {
  id: string
  tool: string
  action: string
  url?: string
  title?: string
  screenshotUrl?: string
}
export type BrowserEventScreenshot = {
  id: string
  url: string
  action: string
  pageUrl?: string
  title?: string
  timestamp: number
}
export type NavigationItem = {
  key: "Dashboard" | "Discover" | "Library" | "Triggers"
  label: string
  icon: LucideIcon
}
export type LibraryFilter = "all" | "active" | "completed" | "failed"
export type LibraryKindFilter =
  | "all"
  | "sessions"
  | "saved"
  | "pinned"
  | "artifacts"
  | "documents"
export type DiscoverCategory =
  | "Research"
  | "Academic"
  | "Writing"
  | "Coding"
export type DiscoverPrompt = {
  title: string
  description: string
  category: DiscoverCategory
  prompt: string
  icon: LucideIcon
}
