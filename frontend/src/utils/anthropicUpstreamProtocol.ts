// Claude 平台 API Key 账号的上游协议，存于 credentials.upstream_protocol。
// 缺省（或 messages）走原生 /v1/messages；chat_completions 表示上游只支持
// /v1/chat/completions，由后端负责协议转换。
export type AnthropicUpstreamProtocol = 'messages' | 'chat_completions'

export const ANTHROPIC_UPSTREAM_PROTOCOL_KEY = 'upstream_protocol'

export function readAnthropicUpstreamProtocol(credentials: Record<string, unknown> | null | undefined): AnthropicUpstreamProtocol {
  return credentials?.[ANTHROPIC_UPSTREAM_PROTOCOL_KEY] === 'chat_completions' ? 'chat_completions' : 'messages'
}

// 写回凭据：messages 为默认值，删除字段保持旧账号凭据形状不变。
export function applyAnthropicUpstreamProtocol(
  credentials: Record<string, unknown>,
  protocol: AnthropicUpstreamProtocol
): void {
  if (protocol === 'chat_completions') {
    credentials[ANTHROPIC_UPSTREAM_PROTOCOL_KEY] = 'chat_completions'
  } else {
    delete credentials[ANTHROPIC_UPSTREAM_PROTOCOL_KEY]
  }
}
