package service

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/openai"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// [fork] 第三方客户端的原生 Responses 请求按官方 Codex rust-v0.172.0 结构转发：
// 任何模型都不发顶层 instructions，基础提示词是 input 开头的 developer 消息
// （content 为单个 input_text）；调用方 instructions 替换默认提示词，system 消息
// 改为 developer 留在 input。compact 与 Codex CLI 维持原结构。
func TestForwardCodeModeInstructions(t *testing.T) {
	gin.SetMode(gin.TestMode)
	const (
		shapeOfficial = "official"
		shapeTopLevel = "top-level"
	)
	for _, tc := range []struct {
		name, model, mapped, instructions, system, path, userAgent, wantPromptHead, shape string
		wantLite                                                                          bool
	}{
		{name: "sol", model: "gpt-5.6-sol", shape: shapeOfficial, wantLite: true},
		{name: "sol 6.1", model: "gpt-6.1-sol", shape: shapeOfficial, wantLite: true},
		{name: "terra 6.1", model: "gpt-6.1-terra", shape: shapeOfficial, wantLite: true},
		{name: "sol 6", model: "gpt-6-sol", shape: shapeOfficial, wantLite: true},
		{name: "luna 6", model: "gpt-6-luna", shape: shapeOfficial, wantLite: true},
		{name: "sol 6.2", model: "gpt-6.2-sol", shape: shapeOfficial, wantLite: true},
		{name: "mapped to sol 6.1", model: "client-model", mapped: "gpt-6.1-sol", shape: shapeOfficial, wantLite: true},
		{name: "astra", model: "gpt-6-astra", shape: shapeOfficial, wantLite: true},
		{name: "gpt-5.5 is not lite", model: "gpt-5.5", shape: shapeOfficial},
		{name: "mapped away from lite", model: "gpt-5.6-sol", mapped: "gpt-5.4", shape: shapeOfficial},
		{name: "bare astra alias resolves to lite", model: "gpt-6", shape: shapeOfficial, wantLite: true},
		{name: "bare sol alias resolves to lite", model: "gpt-5.6", shape: shapeOfficial, wantLite: true},
		{name: "codex fallback", model: "gpt-5.3-codex", shape: shapeOfficial, wantPromptHead: "You are a coding agent running in the Codex CLI"},
		{name: "legacy codex alias resolves to fallback", model: "gpt-5-codex", shape: shapeOfficial, wantPromptHead: "You are a coding agent running in the Codex CLI"},
		{name: "caller instructions replace the default", model: "gpt-5.6-sol", instructions: "Follow the caller's requirements", shape: shapeOfficial, wantLite: true},
		{name: "caller system stays as developer", model: "gpt-5.6-sol", system: "Use concise output", shape: shapeOfficial, wantLite: true},
		{name: "compact keeps top-level", model: "gpt-5.6-sol", path: "/v1/responses/compact", shape: shapeTopLevel},
		{name: "sol 6.1 compact keeps top-level", model: "gpt-6.1-sol", path: "/v1/responses/compact", shape: shapeTopLevel},
		{name: "native client keeps its own shape", model: "gpt-5.6-sol", userAgent: "codex_cli_rs/0.172.0", shape: shapeTopLevel},
	} {
		t.Run(tc.name, func(t *testing.T) {
			account := &Account{ID: 123, Platform: PlatformOpenAI, Type: AccountTypeOAuth,
				Credentials: map[string]any{"access_token": "test-token"}}
			if tc.mapped != "" {
				account.Credentials["model_mapping"] = map[string]any{tc.model: tc.mapped}
			}
			upstream := &httpUpstreamRecorder{err: errors.New("capture only")}
			gateway := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: upstream}
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			path := tc.path
			if path == "" {
				path = "/v1/responses"
			}
			c.Request = httptest.NewRequest(http.MethodPost, path, nil)
			c.Request.Header.Set("User-Agent", tc.userAgent)
			input := []any{map[string]any{"role": "user", "content": "hello"}}
			if tc.system != "" {
				input = append([]any{map[string]any{"role": "system", "content": tc.system}}, input...)
			}
			request := map[string]any{"model": tc.model, "input": input}
			if tc.instructions != "" {
				request["instructions"] = tc.instructions
			}
			body, err := json.Marshal(request)
			require.NoError(t, err)
			_, err = gateway.Forward(c.Request.Context(), c, account, body)
			require.Error(t, err)
			require.NotNil(t, upstream.lastReq)
			sent := gjson.ParseBytes(upstream.lastBody)
			if tc.mapped != "" {
				require.Equal(t, tc.mapped, sent.Get("model").String())
			}
			basePrompt := strings.TrimSpace(openai.CodexBaseInstructionsForModel(sent.Get("model").String()))

			if tc.shape == shapeTopLevel {
				require.NotEmpty(t, sent.Get("instructions").String())
				require.Equal(t, "user", sent.Get("input.0.role").String())
				return
			}

			require.False(t, sent.Get("instructions").Exists(), "official 0.172.0 requests carry no top-level instructions")
			require.Equal(t, "message", sent.Get("input.0.type").String())
			require.Equal(t, "developer", sent.Get("input.0.role").String())
			require.Equal(t, int64(1), sent.Get("input.0.content.#").Int())
			require.Equal(t, "input_text", sent.Get("input.0.content.0.type").String())
			prompt := sent.Get("input.0.content.0.text").String()
			switch {
			case tc.instructions != "":
				require.Equal(t, tc.instructions, prompt)
				require.NotContains(t, string(upstream.lastBody), "You are Codex")
				require.Equal(t, "hello", sent.Get("input.1.content").String())
			case tc.system != "":
				require.Equal(t, basePrompt, prompt)
				require.Equal(t, "developer", sent.Get("input.1.role").String())
				require.Equal(t, tc.system, sent.Get("input.1.content").String())
				require.Equal(t, "hello", sent.Get("input.2.content").String())
			default:
				require.Equal(t, basePrompt, prompt)
				require.Equal(t, "hello", sent.Get("input.1.content").String())
				if tc.wantPromptHead != "" {
					require.True(t, strings.HasPrefix(prompt, tc.wantPromptHead))
				}
			}

			if tc.wantLite {
				require.False(t, sent.Get("parallel_tool_calls").Bool())
				require.True(t, sent.Get("parallel_tool_calls").Exists())
				require.Equal(t, "all_turns", sent.Get("reasoning.context").String())
			} else {
				require.False(t, sent.Get("reasoning.context").Exists())
			}
		})
	}
}

func TestCodeModeRepeatedTransformClearsEmptyInstructions(t *testing.T) {
	for _, empty := range []any{nil, "", "  "} {
		prompt := strings.TrimSpace(openai.CodexBaseInstructionsForModel("gpt-5.6-sol"))
		body := map[string]any{
			"model": "gpt-5.6-sol", "instructions": empty,
			"input": []any{map[string]any{"role": "developer", "content": prompt}, map[string]any{"role": "user", "content": "hello"}},
		}
		result := applyCodexOAuthTransformWithOptions(body, codexOAuthTransformOptions{UseCodeModeInstructions: true})
		require.NoError(t, result.Error)
		require.NotContains(t, body, "instructions")
		require.Len(t, body["input"], 2)
	}
}

func TestConfiguredCodexPromptUsesRoutedModel(t *testing.T) {
	for alias, routed := range map[string]string{
		"gpt-6":       "gpt-6-astra",
		"gpt-5.6":     "gpt-5.6-sol",
		"gpt-5-codex": "gpt-5.3-codex",
	} {
		t.Run(alias, func(t *testing.T) {
			aliasDescriptor := newConfiguredCodexModelDescriptor(alias)
			routedDescriptor := newConfiguredCodexModelDescriptor(routed)
			require.Equal(t, alias, aliasDescriptor.Slug)
			require.Equal(t, routedDescriptor.ModelMessages.InstructionsTemplate, aliasDescriptor.ModelMessages.InstructionsTemplate)
		})
	}
}
