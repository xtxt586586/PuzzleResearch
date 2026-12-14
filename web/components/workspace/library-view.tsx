"use client"

import {
  BarChart3,
  Code2,
  Download,
  FileText,
  FolderOpen,
  History,
  LoaderCircle,
  MessageSquare,
  Pencil,
  Pin,
  PinOff,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from "lucide-react"
import type { FormEvent, RefObject } from "react"
import type {
  KnowledgeDocument,
  KnowledgeSearchResult,
} from "../../lib/document-api"
import type { SavedAnswer } from "../../lib/saved-answers"
import type { SavedArtifact } from "../../lib/saved-artifacts"
import type { SessionSummary } from "../../lib/session-api"
import { AssistantMarkdown } from "./assistant-markdown"
import {
  generatedArtifactTypeLabel,
  resolveApiUrl,
  sessionRouteLabel,
  sessionStatusLabel,
} from "./helpers"
import type { LibraryFilter, LibraryKindFilter } from "./types"

type LibraryViewProps = {
  libraryQuery: string
  libraryFilter: LibraryFilter
  libraryKindFilter: LibraryKindFilter
  sessionsLoading: boolean
  sessionPreferencesLoaded: boolean
  librarySessions: SessionSummary[]
  librarySavedAnswers: SavedAnswer[]
  librarySavedArtifacts: SavedArtifact[]
  knowledgeDocuments: KnowledgeDocument[]
  knowledgeDocumentsLoading: boolean
  knowledgeUploadLoading: boolean
  knowledgeQuery: string
  knowledgeSearchLoading: boolean
  knowledgeSearchResults: KnowledgeSearchResult[] | null
  knowledgeDocumentsError: string
  knowledgeDocumentsNotice: string
  knowledgeDocumentInputRef: RefObject<HTMLInputElement>
  renameSessionId: string | null
  renameSessionDraft: string
  onResetWorkspace: () => void
  onLibraryQueryChange: (value: string) => void
  onLibraryFilterChange: (filter: LibraryFilter) => void
  onLibraryKindFilterChange: (filter: LibraryKindFilter) => void
  onKnowledgeDocumentUpload: (files: FileList | null) => void
  onRefreshKnowledgeDocuments: () => void
  onKnowledgeQueryChange: (value: string) => void
  onRunKnowledgeSearch: (event: FormEvent<HTMLFormElement>) => void
  onRemoveKnowledgeDocument: (document: KnowledgeDocument) => void
  onRemoveSavedAnswer: (answer: SavedAnswer) => void
  onRemoveSavedArtifact: (artifact: SavedArtifact) => void
  onOpenSession: (session: SessionSummary) => void
  onToggleSessionPin: (session: SessionSummary) => void
  onBeginRenameSession: (session: SessionSummary) => void
  onRemoveLibrarySession: (session: SessionSummary) => void
  onRenameSessionDraftChange: (value: string) => void
  onCloseRenameSession: () => void
  onSaveRenamedSession: () => void
  sessionDisplayTitle: (session: SessionSummary) => string
  sessionIsPinned: (threadId: string) => boolean
}

export function LibraryView({
  libraryQuery,
  libraryFilter,
  libraryKindFilter,
  sessionsLoading,
  sessionPreferencesLoaded,
  librarySessions,
  librarySavedAnswers,
  librarySavedArtifacts,
  knowledgeDocuments,
  knowledgeDocumentsLoading,
  knowledgeUploadLoading,
  knowledgeQuery,
  knowledgeSearchLoading,
  knowledgeSearchResults,
  knowledgeDocumentsError,
  knowledgeDocumentsNotice,
  knowledgeDocumentInputRef,
  renameSessionId,
  renameSessionDraft,
  onResetWorkspace,
  onLibraryQueryChange,
  onLibraryFilterChange,
  onLibraryKindFilterChange,
  onKnowledgeDocumentUpload,
  onRefreshKnowledgeDocuments,
  onKnowledgeQueryChange,
  onRunKnowledgeSearch,
  onRemoveKnowledgeDocument,
  onRemoveSavedAnswer,
  onRemoveSavedArtifact,
  onOpenSession,
  onToggleSessionPin,
  onBeginRenameSession,
  onRemoveLibrarySession,
  onRenameSessionDraftChange,
  onCloseRenameSession,
  onSaveRenamedSession,
  sessionDisplayTitle,
  sessionIsPinned,
}: LibraryViewProps) {
  return (
    <section className="library-view">
      <div className="library-content">
        <div className="library-heading">
          <div>
            <span className="library-eyebrow">工作区</span>
            <h1>
              <FolderOpen size={24} />
              资料库
            </h1>
            <p>管理研究会话、已保存回答、生成制品与知识库文档。</p>
          </div>
          <button
            className="library-new-button"
            type="button"
            onClick={onResetWorkspace}
          >
            <Plus size={15} />
            <span>新建研究</span>
          </button>
        </div>

        <div className="library-toolbar">
          {libraryKindFilter !== "documents" && (
            <label className="library-search">
              <Search size={15} />
              <input
                aria-label="搜索资料库"
                value={libraryQuery}
                placeholder="搜索会话、已保存回答和制品…"
                onChange={(event) => onLibraryQueryChange(event.target.value)}
              />
            </label>
          )}

          <div className="library-filter-groups">
            <div className="library-filters" role="group" aria-label="资料类型">
              {[
                ["all", "全部"],
                ["sessions", "研究会话"],
                ["saved", "已保存回答"],
                ["artifacts", "生成制品"],
                ["pinned", "置顶会话"],
                ["documents", "知识库文档"],
              ].map(([value, label]) => (
                <button
                  className={
                    libraryKindFilter === value
                      ? "library-filter active"
                      : "library-filter"
                  }
                  type="button"
                  key={value}
                  aria-pressed={libraryKindFilter === value}
                  onClick={() =>
                    onLibraryKindFilterChange(value as LibraryKindFilter)
                  }
                >
                  {label}
                </button>
              ))}
            </div>

            {libraryKindFilter !== "saved" &&
              libraryKindFilter !== "artifacts" &&
              libraryKindFilter !== "documents" && (
                <div
                  className="library-filters library-status-filters"
                  role="group"
                  aria-label="会话状态"
                >
                  {[
                    ["all", "全部状态"],
                    ["active", "进行中"],
                    ["completed", "已完成"],
                    ["failed", "失败"],
                  ].map(([value, label]) => (
                    <button
                      className={
                        libraryFilter === value
                          ? "library-filter active"
                          : "library-filter"
                      }
                      type="button"
                      key={value}
                      aria-pressed={libraryFilter === value}
                      onClick={() =>
                        onLibraryFilterChange(value as LibraryFilter)
                      }
                    >
                      {label}
                    </button>
                  ))}
                </div>
              )}
          </div>
        </div>

        <div className="library-summary">
          <span>
            {libraryKindFilter === "documents"
              ? `${knowledgeDocuments.length} 份知识库文档`
              : `${librarySessions.length} 个会话 · ${librarySavedAnswers.length} 条已保存回答 · ${librarySavedArtifacts.length} 个生成制品`}
          </span>
          {libraryKindFilter === "documents" && knowledgeDocumentsLoading ? (
            <span>正在刷新…</span>
          ) : sessionsLoading ? (
            <span>正在刷新…</span>
          ) : null}
        </div>

        {libraryKindFilter === "documents" && (
          <section className="knowledge-documents" aria-label="知识库文档管理">
            <input
              ref={knowledgeDocumentInputRef}
              className="knowledge-document-input"
              type="file"
              accept=".txt,.md,.csv,.pdf,.docx"
              multiple
              onChange={(event) => {
                const files = event.currentTarget.files
                onKnowledgeDocumentUpload(files)
                event.currentTarget.value = ""
              }}
            />
            <div className="knowledge-documents-toolbar">
              <div>
                <h2>知识库文档</h2>
                <p>上传文档供研究 Agent 检索引用，单个文件最大 50 MB。</p>
              </div>
              <div className="knowledge-document-actions">
                <button
                  className="library-new-button"
                  type="button"
                  disabled={knowledgeUploadLoading}
                  onClick={() => knowledgeDocumentInputRef.current?.click()}
                >
                  {knowledgeUploadLoading ? (
                    <LoaderCircle size={14} className="spin" />
                  ) : (
                    <Upload size={14} />
                  )}
                  <span>{knowledgeUploadLoading ? "正在上传…" : "上传文档"}</span>
                </button>
                <button
                  className="library-session-action"
                  type="button"
                  title="刷新文档列表"
                  aria-label="刷新文档列表"
                  disabled={knowledgeDocumentsLoading}
                  onClick={onRefreshKnowledgeDocuments}
                >
                  <RefreshCw
                    size={14}
                    className={knowledgeDocumentsLoading ? "spin" : ""}
                  />
                </button>
              </div>
            </div>

            <form
              className="knowledge-document-search"
              onSubmit={onRunKnowledgeSearch}
            >
              <label className="library-search">
                <Search size={15} />
                <input
                  aria-label="搜索知识库文档"
                  value={knowledgeQuery}
                  placeholder="搜索文档内容…"
                  onChange={(event) => onKnowledgeQueryChange(event.target.value)}
                />
              </label>
              <button
                className="library-new-button"
                type="submit"
                disabled={knowledgeSearchLoading || !knowledgeQuery.trim()}
              >
                {knowledgeSearchLoading ? (
                  <LoaderCircle size={14} className="spin" />
                ) : (
                  <Search size={14} />
                )}
                <span>搜索</span>
              </button>
            </form>

            {knowledgeDocumentsError && (
              <p className="knowledge-document-message error" role="alert">
                {knowledgeDocumentsError}
              </p>
            )}
            {knowledgeDocumentsNotice && (
              <p className="knowledge-document-message" role="status">
                {knowledgeDocumentsNotice}
              </p>
            )}

            {knowledgeSearchResults !== null && (
              <section
                className="knowledge-search-results"
                aria-label="文档搜索结果"
              >
                <div className="library-section-heading">
                  <h2>搜索结果</h2>
                  <small>{knowledgeSearchResults.length} 条</small>
                </div>
                {knowledgeSearchResults.length === 0 ? (
                  <p className="knowledge-document-empty">
                    没有找到匹配的文档片段。
                  </p>
                ) : (
                  knowledgeSearchResults.map((result, index) => (
                    <article
                      className="knowledge-search-result"
                      key={`${result.source}-${result.chunk_index}-${index}`}
                    >
                      <div>
                        <strong>{result.source}</strong>
                        <small>
                          片段 {result.chunk_index + 1} · 相关度{" "}
                          {result.score.toFixed(2)}
                        </small>
                      </div>
                      <p>{result.text.slice(0, 700)}</p>
                    </article>
                  ))
                )}
              </section>
            )}

            {knowledgeDocumentsLoading ? (
              <div className="knowledge-document-empty">正在读取文档列表…</div>
            ) : knowledgeDocuments.length === 0 ? (
              !knowledgeDocumentsError && (
                <div className="knowledge-document-empty">
                  <FileText size={22} />
                  <strong>知识库中还没有文档</strong>
                  <span>上传 TXT、Markdown、CSV、PDF 或 DOCX 文件开始使用。</span>
                </div>
              )
            ) : (
              <div className="knowledge-document-table-wrap">
                <table className="knowledge-document-table">
                  <thead>
                    <tr>
                      <th scope="col">文件</th>
                      <th scope="col">文本块</th>
                      <th scope="col">大小</th>
                      <th scope="col">上传时间</th>
                      <th scope="col" aria-label="操作"></th>
                    </tr>
                  </thead>
                  <tbody>
                    {knowledgeDocuments.map((document) => (
                      <tr key={document.source}>
                        <td>
                          <span className="knowledge-document-name">
                            <FileText size={15} />
                            <strong title={document.filename}>
                              {document.filename}
                            </strong>
                          </span>
                        </td>
                        <td>{document.chunks}</td>
                        <td>
                          {(document.size / (1024 * 1024)).toFixed(2)} MB
                        </td>
                        <td>
                          {new Date(document.uploaded_at).toLocaleString(
                            "zh-CN",
                            {
                              dateStyle: "medium",
                              timeStyle: "short",
                            },
                          )}
                        </td>
                        <td>
                          <button
                            className="library-delete-button"
                            type="button"
                            title={`删除 ${document.filename}`}
                            aria-label={`删除知识库文档：${document.filename}`}
                            onClick={() => onRemoveKnowledgeDocument(document)}
                          >
                            <Trash2 size={14} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {libraryKindFilter !== "documents" && librarySavedAnswers.length > 0 && (
          <section className="library-saved-section" aria-label="已保存回答">
            <div className="library-section-heading">
              <h2>已保存回答</h2>
              <small>{librarySavedAnswers.length} 条</small>
            </div>
            <div className="library-saved-grid">
              {librarySavedAnswers.map((answer) => (
                <article className="library-saved-card" key={answer.id}>
                  <div className="library-saved-heading">
                    <span className="library-saved-title">
                      <FileText size={15} />
                      <strong>{answer.title}</strong>
                    </span>
                    <button
                      className="library-delete-button"
                      type="button"
                      title="删除已保存回答"
                      aria-label={`删除已保存回答：${answer.title}`}
                      onClick={() => onRemoveSavedAnswer(answer)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                  <small className="library-saved-date">
                    {new Date(answer.createdAt).toLocaleString("zh-CN", {
                      dateStyle: "medium",
                      timeStyle: "short",
                    })}
                  </small>
                  <details className="library-saved-details">
                    <summary>展开回答</summary>
                    <AssistantMarkdown content={answer.content} sourceCount={0} />
                  </details>
                </article>
              ))}
            </div>
          </section>
        )}

        {libraryKindFilter !== "documents" &&
          librarySavedArtifacts.length > 0 && (
            <section className="library-saved-section" aria-label="生成制品">
              <div className="library-section-heading">
                <h2>生成制品</h2>
                <small>{librarySavedArtifacts.length} 项</small>
              </div>
              <div className="library-saved-grid">
                {librarySavedArtifacts.map((artifact) => {
                  const isVisual =
                    (artifact.type === "image" || artifact.type === "chart") &&
                    Boolean(artifact.url)

                  return (
                    <article
                      className="library-saved-card"
                      key={artifact.savedId}
                    >
                      <div className="library-saved-heading">
                        <span className="library-saved-title">
                          {artifact.type === "code" ? (
                            <Code2 size={15} />
                          ) : artifact.type === "chart" ? (
                            <BarChart3 size={15} />
                          ) : (
                            <FileText size={15} />
                          )}
                          <strong>{artifact.title}</strong>
                        </span>
                        <button
                          className="library-delete-button"
                          type="button"
                          title="删除生成制品"
                          aria-label={`删除生成制品：${artifact.title}`}
                          onClick={() => onRemoveSavedArtifact(artifact)}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                      <small className="library-saved-date">
                        {generatedArtifactTypeLabel(artifact.type)} ·{" "}
                        {new Date(artifact.createdAt).toLocaleString("zh-CN")}
                      </small>
                      {isVisual && artifact.url && (
                        <a
                          className="generated-artifact-preview library-artifact-preview"
                          href={resolveApiUrl(artifact.url)}
                          target="_blank"
                          rel="noreferrer"
                        >
                          <img
                            src={resolveApiUrl(artifact.url)}
                            alt={artifact.title}
                            loading="lazy"
                          />
                        </a>
                      )}
                      {artifact.content && (
                        <pre className="library-artifact-content">
                          {artifact.content}
                        </pre>
                      )}
                      {artifact.url && !isVisual && (
                        <a
                          className="generated-artifact-download"
                          href={resolveApiUrl(artifact.url)}
                          download
                          target="_blank"
                          rel="noreferrer"
                        >
                          <Download size={13} />
                          下载制品
                        </a>
                      )}
                    </article>
                  )
                })}
              </div>
            </section>
          )}

        {libraryKindFilter !== "documents" &&
          (librarySessions.length === 0 &&
          librarySavedAnswers.length === 0 &&
          librarySavedArtifacts.length === 0 ? (
            <div className="library-empty">
              <History size={28} />
              <h2>
                {libraryKindFilter === "saved"
                  ? "没有找到已保存回答"
                  : libraryKindFilter === "artifacts"
                    ? "没有找到生成制品"
                    : libraryKindFilter === "pinned"
                      ? "没有置顶会话"
                      : libraryKindFilter === "sessions"
                        ? "没有找到研究会话"
                        : "资料库中没有匹配内容"}
              </h2>
              <p>
                {libraryQuery.trim()
                  ? "换个关键词再试试。"
                  : libraryKindFilter === "saved"
                    ? "在回答下方点击收藏按钮，保存后可在这里查看。"
                    : libraryKindFilter === "artifacts"
                      ? "在生成内容旁点击收藏按钮，制品就会保存在这里。"
                      : libraryKindFilter === "pinned"
                        ? "点击会话上的图钉按钮即可置顶。"
                        : "开始一项研究后，会话会显示在这里。"}
              </p>
            </div>
          ) : librarySessions.length > 0 ? (
            <div className="library-session-grid">
              {librarySessions.map((session) => (
                <article
                  className={`library-session-card${
                    sessionIsPinned(session.thread_id) ? " pinned" : ""
                  }`}
                  key={session.thread_id}
                >
                  <button
                    className="library-session-open"
                    type="button"
                    onClick={() => onOpenSession(session)}
                  >
                    <span className="library-session-title">
                      <MessageSquare size={16} />
                      <strong>{sessionDisplayTitle(session)}</strong>
                    </span>
                    <span className="library-session-preview">
                      {session.message_count} 条消息
                      {session.route
                        ? ` · ${sessionRouteLabel(session.route)}`
                        : ""}
                    </span>
                    <span className="library-session-date">
                      {session.updated_at.replace("T", " ").slice(0, 16)}
                    </span>
                  </button>

                  <div className="library-session-footer">
                    <span
                      className={`library-status ${session.status.toLowerCase()}`}
                    >
                      {sessionStatusLabel(session.status)}
                    </span>
                    <div className="library-session-actions">
                      <button
                        className="library-session-action"
                        type="button"
                        title={
                          sessionIsPinned(session.thread_id)
                            ? "取消置顶"
                            : "置顶会话"
                        }
                        aria-label={
                          sessionIsPinned(session.thread_id)
                            ? "取消置顶会话"
                            : "置顶会话"
                        }
                        disabled={!sessionPreferencesLoaded}
                        onClick={() => onToggleSessionPin(session)}
                      >
                        {sessionIsPinned(session.thread_id) ? (
                          <PinOff size={14} />
                        ) : (
                          <Pin size={14} />
                        )}
                      </button>
                      <button
                        className="library-session-action"
                        type="button"
                        title="重命名会话"
                        aria-label="重命名会话"
                        onClick={() => onBeginRenameSession(session)}
                      >
                        <Pencil size={14} />
                      </button>
                      <button
                        className="library-delete-button"
                        type="button"
                        title="删除会话"
                        aria-label="删除会话"
                        onClick={() => onRemoveLibrarySession(session)}
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          ) : null)}

        {renameSessionId && (
          <div className="library-dialog-backdrop">
            <form
              className="library-rename-dialog"
              role="dialog"
              aria-modal="true"
              aria-labelledby="library-rename-title"
              onSubmit={(event) => {
                event.preventDefault()
                onSaveRenamedSession()
              }}
            >
              <h2 id="library-rename-title">重命名会话</h2>
              <label className="library-rename-field">
                <span>会话名称</span>
                <input
                  autoFocus
                  maxLength={80}
                  value={renameSessionDraft}
                  onChange={(event) =>
                    onRenameSessionDraftChange(event.target.value)
                  }
                />
              </label>
              <p>名称和置顶状态仅保存在此浏览器中。</p>
              <div className="library-rename-actions">
                <button
                  className="settings-secondary-button"
                  type="button"
                  onClick={onCloseRenameSession}
                >
                  取消
                </button>
                <button
                  className="settings-primary-button"
                  type="submit"
                  disabled={
                    !sessionPreferencesLoaded || !renameSessionDraft.trim()
                  }
                >
                  保存名称
                </button>
              </div>
            </form>
          </div>
        )}
      </div>
    </section>
  )
}
