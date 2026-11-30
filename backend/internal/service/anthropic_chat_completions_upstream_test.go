//go:build unit

package service

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func anthropicChatCompletionsUpstreamTestAccount() *Account {
	return &Account{
		ID:          202,
		Name:        "claude-cc-only",
		Platform:    PlatformAnthropic,
		Type:        AccountTypeAPIKey,
		Concurrency: 1,
		Credentials: map[string]any{
			"api_key":                              "sk-claude-cc",
			"base_url":                             "http://upstream.example",
			AnthropicUpstreamProtocolCredentialKey: APIProtocolChatCompletions,
		},
	}
}

func TestUsesAnthropicChatCompletionsUpstream(t *testing.T) {
	require.True(t, anthropicChatCompletionsUpstreamTestAccount().UsesAnthropicChatCompletionsUpstream())

	messages := anthropicChatCompletionsUpstreamTestAccount()
	delete(messages.Credentials, AnthropicUpstreamProtocolCredentialKey)
	require.False(t, messages.UsesAnthropicChatCompletionsUpstream(), "缺省为原生 Messages")

	oauth := anthropicChatCompletionsUpstreamTestAccount()
	oauth.Type = AccountTypeOAuth
	require.False(t, oauth.UsesAnthropicChatCompletionsUpstream(), "仅 API Key 账号支持")

	openaiAccount := anthropicChatCompletionsUpstreamTestAccount()
	openaiAccount.Platform = PlatformOpenAI
	require.False(t, openaiAccount.UsesAnthropicChatCompletionsUpstream(), "仅 Claude 平台")

	var nilAccount *Account
	require.False(t, nilAccount.UsesAnthropicChatCompletionsUpstream())
}

func TestAnthropicChatCompletionsUpstreamCredentials(t *testing.T) {
	account := anthropicChatCompletionsUpstreamTestAccount()
	require.Equal(t, "http://upstream.example", account.GetOpenAIBaseURL())
	require.Equal(t, "sk-claude-cc", account.GetOpenAIProtocolAPIKey())

	delete(account.Credentials, "base_url")
	require.Equal(t, "https://api.anthropic.com", account.GetOpenAIBaseURL())

	// 原生 Messages 账号不受影响：OpenAI 凭据访问器保持为空。
	native := anthropicChatCompletionsUpstreamTestAccount()
	delete(native.Credentials, AnthropicUpstreamProtocolCredentialKey)
	require.Empty(t, native.GetOpenAIBaseURL())
	require.Empty(t, native.GetOpenAIProtocolAPIKey())
}

func TestGatewayResultFromOpenAIForwardSplitsCachedInput(t *testing.T) {
	effort := "high"
	result := gatewayResultFromOpenAIForward(&OpenAIForwardResult{
		RequestID:     "rid",
		Model:         "claude-sonnet-4-5",
		BillingModel:  "upstream-claude",
		UpstreamModel: "upstream-claude",
		Usage: OpenAIUsage{
			InputTokens:              100,
			OutputTokens:             20,
			CacheReadInputTokens:     30,
			CacheCreationInputTokens: 10,
		},
		Stream:          true,
		ReasoningEffort: &effort,
	})
	require.NotNil(t, result)
	require.Equal(t, 60, result.Usage.InputTokens)
	require.Equal(t, 20, result.Usage.OutputTokens)
	require.Equal(t, 30, result.Usage.CacheReadInputTokens)
	require.Equal(t, 10, result.Usage.CacheCreationInputTokens)
	require.Equal(t, "claude-sonnet-4-5", result.Model)
	require.Equal(t, "upstream-claude", result.UpstreamModel)
	require.True(t, result.Stream)
	require.Equal(t, &effort, result.ReasoningEffort)
	require.Nil(t, result.ServiceTier)

	same := gatewayResultFromOpenAIForward(&OpenAIForwardResult{Model: "m", UpstreamModel: "m"})
	require.Empty(t, same.UpstreamModel, "未映射时 UpstreamModel 留空")

	require.Nil(t, gatewayResultFromOpenAIForward(nil))
}

func TestForwardAnthropicAccountMessagesViaChatCompletions(t *testing.T) {
	gin.SetMode(gin.TestMode)

	body := []byte(`{"model":"claude-sonnet-4-5","max_tokens":32,"messages":[{"role":"user","content":"hello"}],"stream":false}`)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(body))
	c.Request.Header.Set("Content-Type", "application/json")

	upstream := &httpUpstreamRecorder{resp: &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body: io.NopCloser(strings.NewReader(
			`{"id":"chatcmpl_1","object":"chat.completion","model":"claude-sonnet-4-5","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7,"prompt_tokens_details":{"cached_tokens":2}}}`,
		)),
	}}
	svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig(), httpUpstream: upstream}

	result, err := svc.ForwardAnthropicAccountMessagesViaChatCompletions(context.Background(), c, anthropicChatCompletionsUpstreamTestAccount(), body)
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, "http://upstream.example/v1/chat/completions", upstream.lastReq.URL.String())
	require.Equal(t, "Bearer sk-claude-cc", upstream.lastReq.Header.Get("Authorization"))
	require.Empty(t, upstream.lastReq.Header.Get("x-api-key"))
	require.Equal(t, "claude-sonnet-4-5", gjson.GetBytes(upstream.lastBody, "model").String())
	require.Equal(t, "hello", gjson.GetBytes(upstream.lastBody, "messages.0.content").String())

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, "message", gjson.Get(rec.Body.String(), "type").String())
	require.Equal(t, "ok", gjson.Get(rec.Body.String(), "content.0.text").String())
	require.Equal(t, "claude-sonnet-4-5", result.Model)
	require.Equal(t, 3, result.Usage.InputTokens, "Claude 口径 input 不含缓存命中")
	require.Equal(t, 2, result.Usage.CacheReadInputTokens)
	require.Equal(t, 2, result.Usage.OutputTokens)
}

func TestForwardAnthropicAccountChatCompletionsPassthrough(t *testing.T) {
	gin.SetMode(gin.TestMode)

	body := []byte(`{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":"hi"}]}`)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	c.Request.Header.Set("Content-Type", "application/json")

	upstream := &httpUpstreamRecorder{resp: &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body: io.NopCloser(strings.NewReader(
			`{"id":"chatcmpl_2","object":"chat.completion","model":"claude-sonnet-4-5","choices":[{"index":0,"message":{"role":"assistant","content":"yo"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":1,"total_tokens":5}}`,
		)),
	}}
	svc := &OpenAIGatewayService{cfg: rawChatCompletionsTestConfig(), httpUpstream: upstream}

	result, err := svc.ForwardAnthropicAccountChatCompletions(context.Background(), c, anthropicChatCompletionsUpstreamTestAccount(), body)
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, "http://upstream.example/v1/chat/completions", upstream.lastReq.URL.String())
	require.Equal(t, "Bearer sk-claude-cc", upstream.lastReq.Header.Get("Authorization"))
	require.Equal(t, "yo", gjson.Get(rec.Body.String(), "choices.0.message.content").String())
	require.Equal(t, 4, result.Usage.InputTokens)
	require.Equal(t, 1, result.Usage.OutputTokens)
}

func TestForwardCountTokensRejectsAnthropicChatCompletionsUpstream(t *testing.T) {
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", nil)

	svc := &GatewayService{}
	err := svc.ForwardCountTokens(context.Background(), c, anthropicChatCompletionsUpstreamTestAccount(), &ParsedRequest{Model: "claude-sonnet-4-5"})
	require.NoError(t, err)
	require.Equal(t, http.StatusNotFound, rec.Code)
}

func TestUpstreamModelsRequestForAnthropicChatCompletionsUpstream(t *testing.T) {
	svc := &AccountTestService{cfg: rawChatCompletionsTestConfig()}
	req, err := svc.buildUpstreamModelsRequest(context.Background(), anthropicChatCompletionsUpstreamTestAccount())
	require.NoError(t, err)
	require.Equal(t, "http://upstream.example/v1/models", req.URL.String())
	require.Equal(t, "Bearer sk-claude-cc", req.Header.Get("Authorization"))
	require.Empty(t, req.Header.Get("x-api-key"))
}
