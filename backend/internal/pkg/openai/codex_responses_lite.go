package openai

import "strings"

// [fork] codexCatalogResponsesLite mirrors the use_responses_lite flag of every
// entry in the official Codex catalog, openai/codex rust-v0.172.0
// codex-rs/models-manager/models.json.
var codexCatalogResponsesLite = map[string]bool{
	"gpt-6.3-astra":            true, // [fork] rust-v0.177.3 目录（上游 codex_gpt63_astra.json）
	"gpt-6.2-sol":              true,
	"gpt-6.2-astra":            true,
	"gpt-6-astra":              true,
	"gpt-6.1-sol":              true,
	"gpt-6.1-terra":            true,
	"gpt-6-sol":                true,
	"gpt-6-luna":               true,
	"gpt-5.6-sol":              true,
	"gpt-5.6-terra":            true,
	"gpt-5.6-luna":             true,
	"gpt-daybreak-blue-latest": true,
	"gpt-daybreak-red-latest":  true,
	"gpt-5.5":                  false,
	"codex-auto-review":        true,
}

// CodexUsesResponsesLite reports whether official Codex rust-v0.172.0 sends a
// request for this model in Responses Lite shape (tools in an additional_tools
// input item, parallel_tool_calls=false, reasoning.context=all_turns).
//
// It resolves the model the way the official client does
// (models-manager/src/manager.rs find_model_by_longest_prefix): the longest
// catalog slug the model starts with wins, and a model matching no slug uses the
// default model info, which is not Responses Lite.
func CodexUsesResponsesLite(model string) bool {
	canonical := CanonicalizeOpenAIModelAliasSpelling(model)
	if canonical == "" {
		return false
	}
	best := ""
	for slug := range codexCatalogResponsesLite {
		if strings.HasPrefix(canonical, slug) && len(slug) > len(best) {
			best = slug
		}
	}
	return best != "" && codexCatalogResponsesLite[best]
}
