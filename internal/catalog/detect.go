package catalog

import (
	"regexp"
	"strings"

	"github.com/satellitedown/collaborator/internal/hf"
)

// DetectReasoning reports whether a chat template supports thinking.
// Templates with an enable_thinking switch (Qwen3 style) report the
// "qwen-chat-template" thinking format.
func DetectReasoning(chatTemplate string) (reasoning bool, thinkingFormat string) {
	switch {
	case strings.Contains(chatTemplate, "enable_thinking"):
		return true, "qwen-chat-template"
	case strings.Contains(chatTemplate, "<think>"),
		strings.Contains(chatTemplate, "reasoning_content"),
		strings.Contains(chatTemplate, "thinking"):
		return true, ""
	}
	return false, ""
}

var toolsRe = regexp.MustCompile(`\btools\b|tool_calls?\b|<tool_call>|\[TOOL_CALLS\]|<\|python_tag\|>|<\|tool`)

// DetectToolCalls reports whether a chat template renders tool definitions
// or tool calls.
func DetectToolCalls(chatTemplate string) bool {
	return toolsRe.MatchString(chatTemplate)
}

// DetectVision reports whether the model accepts images: a projector
// (mmproj) is present, the config has a vision tower, or the repo is tagged
// image-text-to-text. GGUF-only repos need an mmproj, since llama.cpp cannot
// see images without one whatever the pipeline tag says.
func DetectVision(info *hf.RepoInfo, cfg *hf.ModelConfig) bool {
	if cfg != nil && cfg.Vision {
		return true
	}
	if info == nil {
		return false
	}
	if len(hf.MMProjFiles(info)) > 0 {
		return true
	}
	if info.PipelineTag != "image-text-to-text" {
		return false
	}
	for _, f := range info.Files {
		if strings.HasSuffix(f.Path, ".safetensors") {
			return true
		}
	}
	return false
}

// VLLMParsers picks vLLM's --tool-call-parser and --reasoning-parser for a
// model; "" means the flag should not be passed.
func VLLMParsers(cfg *hf.ModelConfig, chatTemplate string) (toolParser, reasoningParser string) {
	var mt, archs string
	if cfg != nil {
		mt = strings.ToLower(cfg.ModelType)
		archs = strings.ToLower(strings.Join(cfg.Architectures, " "))
	}
	thinking, _ := DetectReasoning(chatTemplate)
	think := strings.Contains(chatTemplate, "<think>")
	hermes := strings.Contains(chatTemplate, "<tool_call>")
	has := func(prefixes ...string) bool {
		for _, p := range prefixes {
			if strings.HasPrefix(mt, p) {
				return true
			}
		}
		return false
	}

	switch {
	case mt == "gpt_oss" || strings.Contains(archs, "gptoss"):
		return "openai", "openai_gptoss"
	case has("glm4_moe", "glm4v_moe"):
		return "glm45", "glm45"
	case has("deepseek_v3", "deepseek_v32"):
		if think {
			reasoningParser = "deepseek_r1"
		}
		return "deepseek_v3", reasoningParser
	case has("qwen2", "qwen3"):
		toolParser = "hermes"
		if strings.Contains(chatTemplate, "<function=") {
			toolParser = "qwen3_coder"
		}
		if thinking {
			reasoningParser = "qwen3"
		}
		return toolParser, reasoningParser
	case has("llama4"):
		return "llama4_pythonic", ""
	case has("llama") && hermes:
		return "hermes", genericReasoning(think)
	case has("llama"):
		if strings.Contains(chatTemplate, "<|python_tag|>") || strings.Contains(chatTemplate, "<|eot_id|>") || strings.Contains(chatTemplate, "<|start_header_id|>") {
			return "llama3_json", genericReasoning(think)
		}
		return "", genericReasoning(think)
	case has("mistral", "mixtral", "ministral"):
		return "mistral", genericReasoning(think)
	case has("granite"):
		if hermes {
			return "hermes", ""
		}
		return "granite", ""
	case has("phi4") || (has("phi3") && strings.Contains(chatTemplate, "<|tool|>")):
		return "phi4_mini_json", ""
	case hermes:
		return "hermes", genericReasoning(think)
	}
	return "", genericReasoning(think)
}

// genericReasoning: <think>…</think> output is what the deepseek_r1 parser handles.
func genericReasoning(think bool) string {
	if think {
		return "deepseek_r1"
	}
	return ""
}
