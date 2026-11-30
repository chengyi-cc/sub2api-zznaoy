package service

import (
	"context"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
)

// AnthropicUpstreamProtocolCredentialKey 存放 Claude 平台 API Key 账号的上游协议。
// 缺失或为 messages 时走原生 /v1/messages；chat_completions 表示上游只提供
// OpenAI 兼容的 /v1/chat/completions，网关负责协议转换。
const AnthropicUpstreamProtocolCredentialKey = "upstream_protocol"

// AnthropicUpstreamChatCompletionsEndpoint 是此类账号实际访问的上游端点。
const AnthropicUpstreamChatCompletionsEndpoint = "/v1/chat/completions"

// UsesAnthropicChatCompletionsUpstream 报告 Claude 平台 API Key 账号的上游是否只支持
// Chat Completions。此类账号仍在 Claude 分组中调度，转发时复用 OpenAI 网关的
// Chat Completions 转换链路（Messages ⇄ Chat Completions）。
func (a *Account) UsesAnthropicChatCompletionsUpstream() bool {
	return a != nil &&
		a.Platform == PlatformAnthropic &&
		a.Type == AccountTypeAPIKey &&
		strings.TrimSpace(a.GetCredential(AnthropicUpstreamProtocolCredentialKey)) == APIProtocolChatCompletions
}

// ForwardAnthropicAccountMessagesViaChatCompletions 服务 Claude 分组 /v1/messages：
// Messages → Chat Completions → Messages。
func (s *OpenAIGatewayService) ForwardAnthropicAccountMessagesViaChatCompletions(
	ctx context.Context, c *gin.Context, account *Account, body []byte,
) (*ForwardResult, error) {
	res, err := s.forwardAnthropicViaRawChatCompletions(ctx, c, account, body, "")
	return gatewayResultFromOpenAIForward(res), err
}

// ForwardAnthropicAccountChatCompletions 服务 Claude 分组 /v1/chat/completions：
// 入站与上游同协议，仅做模型映射后直通。
func (s *OpenAIGatewayService) ForwardAnthropicAccountChatCompletions(
	ctx context.Context, c *gin.Context, account *Account, body []byte,
) (*ForwardResult, error) {
	res, err := s.forwardAsRawChatCompletions(ctx, c, account, body, "")
	return gatewayResultFromOpenAIForward(res), err
}

// ForwardAnthropicAccountResponsesViaChatCompletions 服务 Claude 分组 /v1/responses：
// Responses → Chat Completions → Responses。
func (s *OpenAIGatewayService) ForwardAnthropicAccountResponsesViaChatCompletions(
	ctx context.Context, c *gin.Context, account *Account, body []byte,
) (*ForwardResult, error) {
	res, err := s.forwardResponsesViaRawChatCompletions(ctx, c, account, body, time.Now())
	return gatewayResultFromOpenAIForward(res), err
}

// gatewayResultFromOpenAIForward 把 OpenAI 网关的结果换成 Claude 网关的 ForwardResult，
// 交给 GatewayService.RecordUsage 计费。OpenAI 的 input/prompt tokens 含缓存命中与
// 缓存写入，Claude 口径的 input_tokens 不含，按 billingUsageTokens 同一规则拆开。
// service_tier 不透传：Claude 计费把 priority/fast 视为快速档加价，而 Chat Completions
// 上游的 service_tier 语义不同。
func gatewayResultFromOpenAIForward(r *OpenAIForwardResult) *ForwardResult {
	if r == nil {
		return nil
	}
	tokens := r.Usage.billingUsageTokens()
	model := r.Model
	upstreamModel := strings.TrimSpace(r.UpstreamModel)
	if upstreamModel == "" {
		upstreamModel = strings.TrimSpace(r.BillingModel)
	}
	if upstreamModel == model {
		upstreamModel = ""
	}
	return &ForwardResult{
		RequestID:       r.RequestID,
		UpstreamHeaders: r.UpstreamHeaders,
		Usage: ClaudeUsage{
			InputTokens:              tokens.InputTokens,
			OutputTokens:             tokens.OutputTokens,
			CacheCreationInputTokens: tokens.CacheCreationTokens,
			CacheReadInputTokens:     tokens.CacheReadTokens,
			CacheCreation5mTokens:    tokens.CacheCreation5mTokens,
			CacheCreation1hTokens:    tokens.CacheCreation1hTokens,
			ImageOutputTokens:        tokens.ImageOutputTokens,
		},
		Model:                         model,
		UpstreamModel:                 upstreamModel,
		UpstreamResponseModel:         r.UpstreamResponseModel,
		UpstreamResponseModelConflict: r.UpstreamResponseModelConflict,
		Stream:                        r.Stream,
		Duration:                      r.Duration,
		FirstTokenMs:                  r.FirstTokenMs,
		ClientDisconnect:              r.ClientDisconnect,
		ReasoningEffort:               r.ReasoningEffort,
		RequestedReasoningEffort:      r.RequestedReasoningEffort,
	}
}
