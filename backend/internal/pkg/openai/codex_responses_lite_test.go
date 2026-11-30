package openai

import "testing"

// [fork] 与官方 rust-v0.172.0 models.json 的 use_responses_lite 及最长前缀匹配一致。
func TestCodexUsesResponsesLite(t *testing.T) {
	for model, want := range map[string]bool{
		"gpt-6.2-sol":              true,
		"gpt-6.2-astra":            true,
		"gpt-6-astra":              true,
		"gpt-6-astra-2026-09-01":   true,
		"openai/gpt-6.1-sol":       true,
		"gpt-6.1-sol-high":         true,
		"gpt-6.1-terra":            true,
		"gpt-6-sol":                true,
		"gpt-6-luna":               true,
		"gpt-5.6-sol":              true,
		"gpt-5.6-terra":            true,
		"gpt-5.6-luna":             true,
		"gpt-daybreak-blue-latest": true,
		"codex-auto-review":        true,
		"gpt-5.5":                  false,
		"gpt-5.5-pro":              false,
		"gpt-5.4":                  false,
		"gpt-5.3-codex":            false,
		"gpt-5.6":                  false, // no catalog slug is a prefix of the bare name
		"gpt-6":                    false,
		"":                         false,
		"some-unknown-model":       false,
	} {
		if got := CodexUsesResponsesLite(model); got != want {
			t.Errorf("CodexUsesResponsesLite(%q) = %v, want %v", model, got, want)
		}
	}
}
