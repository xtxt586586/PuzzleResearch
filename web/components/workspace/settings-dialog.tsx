"use client"

import { Check, CheckCircle2, RefreshCw, X } from "lucide-react"
import { McpDiagnosticsPanel } from "../mcp-diagnostics-panel"
import { SearchHealthPanel } from "../search-health-panel"

type SettingsDialogProps = {
  open: boolean
  model: string
  defaultModel: string
  modelOptions: string[]
  modelConfigStatus: string
  mcpEnabled: boolean
  mcpConfigDraft: string
  mcpLoadedTools: number
  mcpDiagnosticsVersion: number
  settingsLoading: boolean
  settingsNotice: string
  onClose: () => void
  onChooseModel: (option: string) => void
  onToggleMcp: () => void
  onChangeMcpConfigDraft: (value: string) => void
  onSaveMcpSettings: () => void
}

export function SettingsDialog({
  open,
  model,
  defaultModel,
  modelOptions,
  modelConfigStatus,
  mcpEnabled,
  mcpConfigDraft,
  mcpLoadedTools,
  mcpDiagnosticsVersion,
  settingsLoading,
  settingsNotice,
  onClose,
  onChooseModel,
  onToggleMcp,
  onChangeMcpConfigDraft,
  onSaveMcpSettings,
}: SettingsDialogProps) {
  if (!open) {
    return null
  }

  return (
    <div
      className="settings-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          onClose()
        }
      }}
    >
      <section
        className="settings-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
      >
        <header className="settings-dialog-header">
          <div>
            <span className="settings-eyebrow">控制面板</span>
            <h2 id="settings-title">设置</h2>
          </div>
          <button
            className="settings-close"
            type="button"
            title="关闭设置"
            aria-label="关闭设置"
            onClick={onClose}
          >
            <X size={17} />
          </button>
        </header>

        <div className="settings-dialog-body">
          <section className="settings-section">
            <div className="settings-section-heading">
              <div>
                <h3>默认模型</h3>
                <p>模型列表来自后端公开配置。</p>
              </div>
            </div>

            <div className="settings-model-list">
              {modelOptions.map((option) => (
                <button
                  className={
                    option === model
                      ? "settings-model-option selected"
                      : "settings-model-option"
                  }
                  type="button"
                  key={option}
                  onClick={() => onChooseModel(option)}
                >
                  <span>
                    <strong>{option}</strong>
                    {option === defaultModel && <small>后端默认</small>}
                  </span>
                  {option === model && <Check size={16} />}
                </button>
              ))}
            </div>

            {modelConfigStatus && (
              <p className="settings-notice">{modelConfigStatus}</p>
            )}
          </section>

          <SearchHealthPanel />

          <section className="settings-section">
            <div className="settings-section-heading">
              <div>
                <h3>MCP 扩展工具</h3>
                <p>
                  配置外部工具服务器。当前只保存配置，不会自动执行未知工具。
                </p>
              </div>
              <button
                className={`settings-switch ${mcpEnabled ? "active" : ""}`}
                type="button"
                role="switch"
                aria-label="启用 MCP 扩展工具"
                aria-checked={mcpEnabled}
                onClick={onToggleMcp}
              >
                <span className="settings-switch-track">
                  <span />
                </span>
                <strong>{mcpEnabled ? "已启用" : "已停用"}</strong>
              </button>
            </div>

            <label className="settings-field">
              <span>服务器配置（JSON）</span>
              <textarea
                className="settings-textarea"
                value={mcpConfigDraft}
                spellCheck={false}
                onChange={(event) => onChangeMcpConfigDraft(event.target.value)}
                placeholder={'{\n  "示例服务器": {}\n}'}
              />
            </label>

            <div className="settings-status">
              {settingsLoading ? (
                <RefreshCw size={14} className="spin" />
              ) : (
                <CheckCircle2 size={14} />
              )}
              <span>已加载工具：{mcpLoadedTools}</span>
            </div>

            <McpDiagnosticsPanel refreshKey={mcpDiagnosticsVersion} />

            {settingsNotice && (
              <p className="settings-notice">{settingsNotice}</p>
            )}
          </section>
        </div>

        <footer className="settings-dialog-footer">
          <button
            className="settings-secondary-button"
            type="button"
            onClick={onClose}
          >
            关闭
          </button>
          <button
            className="settings-primary-button"
            type="button"
            disabled={settingsLoading}
            onClick={onSaveMcpSettings}
          >
            保存配置
          </button>
        </footer>
      </section>
    </div>
  )
}
