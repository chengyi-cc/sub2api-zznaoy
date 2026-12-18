package service

import (
	"encoding/json"
	"slices"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
)

// [fork] 本文件让第三方客户端经 OAuth 发往 /backend-api/codex/responses 的原生
// Responses 请求，按官方 Codex rust-v0.172.0 的请求结构构造
// （codex-rs/core/src/client.rs build_responses_request）：
//
//   - 不发顶层 instructions：基础提示词放进 input 开头的一条 developer 消息
//     （官方 BaseInstructionsFragment，content 为单个 input_text）。调用方自带的
//     instructions 相当于官方的 base_instructions 覆写，替换默认提示词；system 消息
//     相当于额外的 developer 指令，保留在 input 中、改为 developer 角色。
//   - Responses Lite 模型（openai.CodexUsesResponsesLite）：工具不放顶层 tools，
//     而是放进最前面的 additional_tools 条目；function/custom 工具并入名为
//     "functions" 的 namespace（官方 create_tools_json_for_responses_lite）；
//     parallel_tool_calls=false；reasoning.context=all_turns；input_image 不带 detail。
//
// 有三处刻意不照搬官方字节格式，均因上游 sub2api 已有真实账号报错证据：
//   - 不发 internal_chat_message_metadata_passthrough（ChatGPT 拒收，上游 #7066，
//     由 normalizeOpenAIOAuthResponsesCompatibilityFields 统一删除）；
//   - 基础提示词消息不带 id（上游对 OAuth 请求统一删除消息条目 id）；
//   - additional_tools 的 id 用无连字符的 UUID（上游 #8754：带连字符的 UUID 在
//     OAuth 场景不可用，见 normalizeCodexAdditionalToolsID）。

const codexDefaultFunctionNamespace = "functions"

// codexOfficialBaseInstructionsKind 是官方客户端给基础提示词 developer 消息打的
// content_item_kinds 标记（BaseInstructionsFragment::KIND）。
const codexOfficialBaseInstructionsKind = "model.base_instructions"

// codexRequestHasOfficialBaseInstructions 判断请求是否来自已按 0.172.0 结构携带
// 基础提示词的官方客户端。必须在 normalizeOpenAIOAuthResponsesCompatibilityFields
// 删除内部元数据之前判断。
func codexRequestHasOfficialBaseInstructions(body []byte) bool {
	if len(body) == 0 || !strings.Contains(string(body), codexOfficialBaseInstructionsKind) {
		return false
	}
	var parsed struct {
		Input []struct {
			Role     string `json:"role"`
			Metadata *struct {
				ContentItemKinds []string `json:"content_item_kinds"`
			} `json:"internal_chat_message_metadata_passthrough"`
		} `json:"input"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return false
	}
	for _, item := range parsed.Input {
		if item.Role != "developer" || item.Metadata == nil {
			continue
		}
		for _, kind := range item.Metadata.ContentItemKinds {
			if kind == codexOfficialBaseInstructionsKind {
				return true
			}
		}
	}
	return false
}

// convertCodexSystemMessagesToDeveloper 把 input 里的 system 消息原地改为 developer。
// ChatGPT Codex 端点不接受 system 角色；官方客户端的额外指令就是 developer 消息。
func convertCodexSystemMessagesToDeveloper(reqBody map[string]any) bool {
	input, ok := reqBody["input"].([]any)
	if !ok {
		return false
	}
	changed := false
	for _, raw := range input {
		item, ok := raw.(map[string]any)
		if ok && item["role"] == "system" {
			item["role"] = "developer"
			changed = true
		}
	}
	return changed
}

// moveCodexInstructionsToInputPrefix 把顶层 instructions 移到 input 开头，
// 形状同官方 BaseInstructionsFragment：developer 角色、单个 input_text。
func moveCodexInstructionsToInputPrefix(reqBody map[string]any) bool {
	raw, exists := reqBody["instructions"]
	if !exists {
		return false
	}
	delete(reqBody, "instructions")
	text, _ := raw.(string)
	if strings.TrimSpace(text) == "" {
		return true
	}
	message := map[string]any{
		"type":    "message",
		"role":    "developer",
		"content": []any{map[string]any{"type": "input_text", "text": text}},
	}
	input, _ := reqBody["input"].([]any)
	// 与上游一致：开头的 configuration_update 留在基础提示词之前。
	pos := 0
	for pos < len(input) {
		item, _ := input[pos].(map[string]any)
		if item["type"] != responsesConfigurationUpdate {
			break
		}
		pos++
	}
	reqBody["input"] = slices.Insert(input, pos, any(message))
	return true
}

// applyCodexOfficialResponsesLiteShape 按官方 Responses Lite 结构改写请求。
// idSeed 对应官方的 thread_id，用于生成 additional_tools 的确定性 id；为空时不发 id。
func applyCodexOfficialResponsesLiteShape(reqBody map[string]any, idSeed string) bool {
	changed := false

	tools, _ := reqBody["tools"].([]any)
	if _, exists := reqBody["tools"]; exists {
		delete(reqBody, "tools")
		changed = true
	}
	liteTools, movedNames := buildCodexResponsesLiteTools(tools)
	input, _ := reqBody["input"].([]any)
	if len(liteTools) > 0 {
		item := map[string]any{
			"type":  "additional_tools",
			"role":  "developer",
			"tools": liteTools,
		}
		if id := codexAdditionalToolsDeclarationID(idSeed, liteTools); id != "" {
			item["id"] = id
		}
		input = append([]any{item}, input...)
		changed = true
	}
	// /backend-api/codex/responses 按 namespace 解析历史工具调用，缺字段会 400
	// （"Missing namespace for function_call"，上游 #4761）。第三方客户端回传的
	// 历史调用不带 namespace，这里为已并入 functions 的工具补齐。
	if len(movedNames) > 0 {
		for _, raw := range input {
			item, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			switch strings.TrimSpace(firstNonEmptyString(item["type"])) {
			case "function_call", "custom_tool_call":
			default:
				continue
			}
			if ns, _ := item["namespace"].(string); strings.TrimSpace(ns) != "" {
				continue
			}
			if name, _ := item["name"].(string); movedNames[name] {
				item["namespace"] = codexDefaultFunctionNamespace
				changed = true
			}
		}
	}
	if stripCodexInputImageDetail(input) {
		changed = true
	}
	if input != nil {
		reqBody["input"] = input
	}

	if v, ok := reqBody["parallel_tool_calls"].(bool); !ok || v {
		reqBody["parallel_tool_calls"] = false
		changed = true
	}
	switch reasoning := reqBody["reasoning"].(type) {
	case map[string]any:
		if reasoning["context"] != "all_turns" {
			reasoning["context"] = "all_turns"
			changed = true
		}
	case nil:
		reqBody["reasoning"] = map[string]any{"context": "all_turns"}
		changed = true
	}
	return changed
}

// buildCodexResponsesLiteTools 对应官方 create_tools_json_for_responses_lite：
// function/custom 工具（及名为 functions 的 namespace 的成员）并入一个 functions
// namespace，插在第一个此类工具原来的位置；其它工具原样保留。
func buildCodexResponsesLiteTools(tools []any) ([]any, map[string]bool) {
	namespace := map[string]any{
		"type":        "namespace",
		"name":        codexDefaultFunctionNamespace,
		"description": "",
	}
	var members []any
	movedNames := make(map[string]bool)
	functionsIndex := -1
	out := make([]any, 0, len(tools))
	for _, raw := range tools {
		tool, ok := raw.(map[string]any)
		if !ok {
			out = append(out, raw)
			continue
		}
		switch strings.TrimSpace(firstNonEmptyString(tool["type"])) {
		case "function", "custom":
			member := make(map[string]any, len(tool))
			for key, value := range tool {
				// normalizeCodexTools 把嵌套 function 的字段复制到了顶层，嵌套副本不再需要。
				if key != "function" {
					member[key] = value
				}
			}
			if name, _ := member["name"].(string); name != "" {
				movedNames[name] = true
			}
			members = append(members, member)
		case "namespace":
			if name, _ := tool["name"].(string); name != codexDefaultFunctionNamespace {
				out = append(out, tool)
				continue
			}
			if description, _ := tool["description"].(string); strings.TrimSpace(description) != "" {
				namespace["description"] = description
			}
			nested, _ := tool["tools"].([]any)
			for _, rawMember := range nested {
				if member, ok := rawMember.(map[string]any); ok {
					if name, _ := member["name"].(string); name != "" {
						movedNames[name] = true
					}
				}
			}
			members = append(members, nested...)
		default:
			out = append(out, tool)
			continue
		}
		if functionsIndex < 0 {
			functionsIndex = len(out)
		}
	}
	if functionsIndex >= 0 && len(members) > 0 {
		namespace["tools"] = members
		out = append(out, nil)
		copy(out[functionsIndex+1:], out[functionsIndex:])
		out[functionsIndex] = namespace
	}
	return out, movedNames
}

// codexAdditionalToolsDeclarationID 对应官方
// ResponseItemId::with_suffix("at", Uuid::new_v5(&Uuid::new_v5(&NAMESPACE_OID, thread_id), tools_json))，
// 但按上游 #8754 的实测结论输出无连字符形式。
func codexAdditionalToolsDeclarationID(idSeed string, tools []any) string {
	idSeed = strings.TrimSpace(idSeed)
	if idSeed == "" {
		return ""
	}
	encoded, err := json.Marshal(tools)
	if err != nil {
		return ""
	}
	prefixNamespace := uuid.NewSHA1(uuid.NameSpaceOID, []byte(idSeed))
	return normalizeCodexAdditionalToolsID("at_" + uuid.NewSHA1(prefixNamespace, encoded).String())
}

// stripCodexInputImageDetail 对应官方 normalize_image_detail：Responses Lite 模型
// 的 input_image 不带 detail。
func stripCodexInputImageDetail(input []any) bool {
	changed := false
	for _, raw := range input {
		item, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		if strings.TrimSpace(firstNonEmptyString(item["type"])) == "input_image" {
			if _, exists := item["detail"]; exists {
				delete(item, "detail")
				changed = true
			}
			continue
		}
		content, _ := item["content"].([]any)
		for _, rawPart := range content {
			part, ok := rawPart.(map[string]any)
			if !ok || strings.TrimSpace(firstNonEmptyString(part["type"])) != "input_image" {
				continue
			}
			if _, exists := part["detail"]; exists {
				delete(part, "detail")
				changed = true
			}
		}
	}
	return changed
}

// codexOfficialThreadIDSeed 取官方 thread_id 的对应物：客户端会话 id，其次是
// prompt_cache_key（官方的 prompt_cache_key 本身就由会话派生）。
func codexOfficialThreadIDSeed(c *gin.Context, reqBody map[string]any) string {
	if sessionID := strings.TrimSpace(codexClientSessionID(c)); sessionID != "" {
		return sessionID
	}
	key, _ := reqBody["prompt_cache_key"].(string)
	return strings.TrimSpace(key)
}
