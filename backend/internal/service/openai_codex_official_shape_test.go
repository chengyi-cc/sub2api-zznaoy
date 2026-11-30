package service

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/openai"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// [fork] 官方 Codex rust-v0.172.0 create_tools_json_for_responses_lite：function/custom
// 工具并入 functions namespace，插在第一个此类工具的位置；其它工具原样保留并保持顺序。
func TestBuildCodexResponsesLiteToolsMatchesOfficialGrouping(t *testing.T) {
	tools := []any{
		map[string]any{"type": "web_search", "external_web_access": true},
		map[string]any{"type": "function", "name": "exec", "parameters": map[string]any{"type": "object"}, "function": map[string]any{"name": "exec"}},
		map[string]any{"type": "namespace", "name": "collaboration", "description": "agents", "tools": []any{map[string]any{"type": "function", "name": "spawn_agent"}}},
		map[string]any{"type": "custom", "name": "apply_patch", "format": map[string]any{"type": "grammar"}},
		map[string]any{"type": "namespace", "name": "functions", "description": "custom desc", "tools": []any{map[string]any{"type": "function", "name": "read"}}},
		map[string]any{"type": "image_generation"},
	}
	out, moved := buildCodexResponsesLiteTools(tools)

	types := make([]string, 0, len(out))
	for _, raw := range out {
		tool := raw.(map[string]any)
		name, _ := tool["name"].(string)
		types = append(types, tool["type"].(string)+":"+name)
	}
	require.Equal(t, []string{"web_search:", "namespace:functions", "namespace:collaboration", "image_generation:"}, types)

	functions := out[1].(map[string]any)
	require.Equal(t, "custom desc", functions["description"])
	members := functions["tools"].([]any)
	require.Len(t, members, 3)
	require.Equal(t, "exec", members[0].(map[string]any)["name"])
	require.NotContains(t, members[0].(map[string]any), "function", "the duplicated nested function object is dropped")
	require.Equal(t, "custom", members[1].(map[string]any)["type"])
	require.Equal(t, "read", members[2].(map[string]any)["name"])
	require.Equal(t, map[string]bool{"exec": true, "apply_patch": true, "read": true}, moved)
}

func TestApplyCodexOfficialResponsesLiteShape(t *testing.T) {
	body := map[string]any{
		"model": "gpt-6.1-sol",
		"tools": []any{map[string]any{"type": "function", "name": "exec", "parameters": map[string]any{"type": "object"}}},
		"input": []any{
			map[string]any{"type": "message", "role": "developer", "content": []any{map[string]any{"type": "input_text", "text": "base"}}},
			map[string]any{"type": "message", "role": "user", "content": []any{
				map[string]any{"type": "input_text", "text": "look"},
				map[string]any{"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "high"},
			}},
			map[string]any{"type": "function_call", "name": "exec", "call_id": "fc_1", "arguments": "{}"},
			map[string]any{"type": "function_call", "name": "spawn_agent", "namespace": "collaboration", "call_id": "fc_2", "arguments": "{}"},
			map[string]any{"type": "function_call", "name": "unknown_tool", "call_id": "fc_3", "arguments": "{}"},
		},
		"parallel_tool_calls": true,
		"reasoning":           map[string]any{"effort": "high"},
	}
	require.True(t, applyCodexOfficialResponsesLiteShape(body, "thread-1"))

	require.NotContains(t, body, "tools")
	require.Equal(t, false, body["parallel_tool_calls"])
	require.Equal(t, map[string]any{"effort": "high", "context": "all_turns"}, body["reasoning"])

	input := body["input"].([]any)
	require.Len(t, input, 6)
	declaration := input[0].(map[string]any)
	require.Equal(t, "additional_tools", declaration["type"])
	require.Equal(t, "developer", declaration["role"])
	require.Regexp(t, regexp.MustCompile(`^at_[0-9a-f]{32}$`), declaration["id"], "upstream #8754: OAuth needs the compact UUID form")
	require.Equal(t, "developer", input[1].(map[string]any)["role"], "base instructions follow additional_tools, as in the official prefix")

	image := input[2].(map[string]any)["content"].([]any)[1].(map[string]any)
	require.NotContains(t, image, "detail")
	require.Equal(t, "functions", input[3].(map[string]any)["namespace"], "replayed calls to moved tools need the namespace upstream resolves them by")
	require.Equal(t, "collaboration", input[4].(map[string]any)["namespace"])
	require.NotContains(t, input[5].(map[string]any), "namespace", "calls to tools that were not moved are left alone")

	again, _ := buildCodexResponsesLiteTools([]any{map[string]any{"type": "function", "name": "exec", "parameters": map[string]any{"type": "object"}}})
	require.Equal(t, declaration["id"], codexAdditionalToolsDeclarationID("thread-1", again), "declaration ids are deterministic per thread and tools")
	require.Empty(t, codexAdditionalToolsDeclarationID("", again), "no thread seed, no id")
}

func TestApplyCodexOfficialResponsesLiteShapeWithoutTools(t *testing.T) {
	body := map[string]any{"model": "gpt-5.6-sol", "input": []any{map[string]any{"type": "message", "role": "user", "content": "hi"}}}
	require.True(t, applyCodexOfficialResponsesLiteShape(body, "thread-1"))
	require.Len(t, body["input"], 1, "no tools means no additional_tools item")
	require.Equal(t, false, body["parallel_tool_calls"])
	require.Equal(t, map[string]any{"context": "all_turns"}, body["reasoning"])
}

// 官方 0.172.0 客户端已把基础提示词放进 input（带 model.base_instructions 标记），
// 网关不能再补一份顶层 instructions。
func TestForwardOfficialClientBaseInstructionsNotDuplicated(t *testing.T) {
	gin.SetMode(gin.TestMode)
	account := &Account{ID: 123, Platform: PlatformOpenAI, Type: AccountTypeOAuth,
		Credentials: map[string]any{"access_token": "test-token"}}
	upstream := &httpUpstreamRecorder{err: errors.New("capture only")}
	gateway := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: upstream}
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	c.Request.Header.Set("User-Agent", "codex_cli_rs/0.172.0 (Mac OS 26.5.0; arm64) iTerm.app/3.6.10")
	basePrompt := strings.TrimSpace(openai.CodexBaseInstructionsForModel("gpt-5.6-sol"))
	body, err := json.Marshal(map[string]any{
		"model": "gpt-5.6-sol",
		"input": []any{
			map[string]any{"type": "message", "role": "developer",
				"content": []any{map[string]any{"type": "input_text", "text": basePrompt}},
				"internal_chat_message_metadata_passthrough": map[string]any{"content_item_kinds": []any{"model.base_instructions"}}},
			map[string]any{"type": "message", "role": "user", "content": "hello"},
		},
	})
	require.NoError(t, err)

	_, err = gateway.Forward(c.Request.Context(), c, account, body)
	require.Error(t, err)
	sent := gjson.ParseBytes(upstream.lastBody)
	require.False(t, sent.Get("instructions").Exists(), "the base prompt is already in input")
	require.Equal(t, 1, strings.Count(string(upstream.lastBody), "You are Codex"))
	require.False(t, sent.Get("input.0.internal_chat_message_metadata_passthrough").Exists(), "ChatGPT rejects the internal metadata (upstream #7066)")
}

func TestCodexRequestHasOfficialBaseInstructions(t *testing.T) {
	require.True(t, codexRequestHasOfficialBaseInstructions([]byte(`{"input":[{"role":"developer","internal_chat_message_metadata_passthrough":{"content_item_kinds":["model.base_instructions"]}}]}`)))
	require.False(t, codexRequestHasOfficialBaseInstructions([]byte(`{"input":[{"role":"user","internal_chat_message_metadata_passthrough":{"content_item_kinds":["model.base_instructions"]}}]}`)))
	require.False(t, codexRequestHasOfficialBaseInstructions([]byte(`{"input":[{"role":"developer","content":"model.base_instructions"}]}`)))
	require.False(t, codexRequestHasOfficialBaseInstructions([]byte(`{"instructions":"x"}`)))
}
