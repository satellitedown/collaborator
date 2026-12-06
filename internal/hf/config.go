package hf

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
)

// ModelConfig is the subset of a transformers config.json needed for sizing
// and engine selection. Multimodal configs are flattened: missing text fields
// come from text_config (or llm_config/language_config).
type ModelConfig struct {
	ModelType             string
	Architectures         []string
	NumLayers             int
	NumHeads              int
	NumKVHeads            int
	HeadDim               int
	HiddenSize            int
	MaxPositionEmbeddings int
	SlidingWindow         int
	LayerTypes            []string
	TorchDtype            string
	QuantMethod           string
	Vision                bool

	// Multi-head latent attention (DeepSeek V2/V3): one compressed latent of
	// kvLoraRank+qkRopeDim elements per layer replaces per-head K/V.
	kvLoraRank int
	qkRopeDim  int
}

// Config fetches and parses config.json.
func (c *Client) Config(ctx context.Context, repo, revision string) (*ModelConfig, error) {
	if err := checkRepo(repo); err != nil {
		return nil, err
	}
	b, err := c.fetchFile(ctx, repo, revision, "config.json")
	if errors.Is(err, ErrNotFound) {
		return nil, fmt.Errorf("%s has no config.json (not a transformers model?): %w", repo, err)
	}
	if err != nil {
		return nil, err
	}
	cfg, err := parseConfig(b)
	if err != nil {
		return nil, fmt.Errorf("parsing config.json of %s: %w", repo, err)
	}
	return cfg, nil
}

type jsonObj map[string]any

func (o jsonObj) obj(k string) jsonObj {
	m, _ := o[k].(map[string]any)
	return m
}

func (o jsonObj) str(k string) string {
	s, _ := o[k].(string)
	return s
}

func (o jsonObj) int(keys ...string) int {
	for _, k := range keys {
		switch v := o[k].(type) {
		case json.Number:
			if f, err := v.Float64(); err == nil && f > 0 && f <= math.MaxInt32 {
				return int(f)
			}
		}
	}
	return 0
}

func (o jsonObj) strings(k string) []string {
	list, _ := o[k].([]any)
	var out []string
	for _, v := range list {
		if s, ok := v.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

func parseConfig(b []byte) (*ModelConfig, error) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var top jsonObj
	if err := dec.Decode(&top); err != nil {
		return nil, err
	}
	if top == nil {
		return nil, errors.New("config.json is not a JSON object")
	}
	// Text-model fields: top level first, then the nested language model config.
	srcs := []jsonObj{top}
	for _, k := range []string{"text_config", "llm_config", "language_config"} {
		if n := top.obj(k); n != nil {
			srcs = append(srcs, n)
		}
	}
	pickInt := func(keys ...string) int {
		for _, s := range srcs {
			if v := s.int(keys...); v > 0 {
				return v
			}
		}
		return 0
	}
	pickStr := func(keys ...string) string {
		for _, s := range srcs {
			for _, k := range keys {
				if v := s.str(k); v != "" {
					return v
				}
			}
		}
		return ""
	}
	c := &ModelConfig{
		ModelType:             pickStr("model_type"),
		Architectures:         top.strings("architectures"),
		NumLayers:             pickInt("num_hidden_layers", "n_layer", "num_layers", "n_layers"),
		NumHeads:              pickInt("num_attention_heads", "n_head", "num_heads", "n_heads"),
		NumKVHeads:            pickInt("num_key_value_heads", "num_kv_heads", "multi_query_group_num", "n_kv_heads"),
		HeadDim:               pickInt("head_dim", "kv_channels"),
		HiddenSize:            pickInt("hidden_size", "n_embd", "d_model", "dim"),
		MaxPositionEmbeddings: pickInt("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length", "max_seq_len"),
		SlidingWindow:         pickInt("sliding_window"),
		TorchDtype:            pickStr("torch_dtype", "dtype"),
		kvLoraRank:            pickInt("kv_lora_rank"),
		qkRopeDim:             pickInt("qk_rope_head_dim"),
	}
	if len(c.Architectures) == 0 {
		for _, s := range srcs[1:] {
			if a := s.strings("architectures"); len(a) > 0 {
				c.Architectures = a
				break
			}
		}
	}
	for _, s := range srcs {
		if q := s.obj("quantization_config"); q != nil && c.QuantMethod == "" {
			c.QuantMethod = q.str("quant_method")
		}
		if q := s.obj("compression_config"); q != nil && c.QuantMethod == "" {
			c.QuantMethod = firstNonEmpty(q.str("quant_method"), "compressed-tensors")
		}
	}
	c.Vision = top.obj("vision_config") != nil || top["vision_tower"] != nil || top["mm_vision_tower"] != nil
	c.LayerTypes = layerTypes(srcs, c.NumLayers)
	return c, nil
}

// layerTypes returns per-layer attention kinds from layer_types or from the
// hybrid-model conventions that encode it differently.
func layerTypes(srcs []jsonObj, layers int) []string {
	for _, s := range srcs {
		if lt := s.strings("layer_types"); len(lt) > 0 {
			return lt
		}
	}
	for _, s := range srcs {
		// Nemotron-H: one char per layer, '*' attention, 'M' mamba, '-' MLP, 'E' MoE.
		if p := s.str("hybrid_override_pattern"); p != "" {
			out := make([]string, 0, len(p))
			for _, ch := range p {
				switch ch {
				case '*':
					out = append(out, "attention")
				case 'M':
					out = append(out, "mamba")
				case 'E':
					out = append(out, "moe")
				default:
					out = append(out, "mlp")
				}
			}
			return out
		}
		if layers <= 0 {
			continue
		}
		// Qwen3-Next style: every Nth layer is full attention, the rest linear.
		if n := s.int("full_attention_interval"); n > 0 {
			out := make([]string, layers)
			for i := range out {
				out[i] = "linear_attention"
				if (i+1)%n == 0 {
					out[i] = "full_attention"
				}
			}
			return out
		}
		// Jamba style: attention at layers where i % period == offset.
		if period := s.int("attn_layer_period"); period > 0 {
			offset := s.int("attn_layer_offset")
			out := make([]string, layers)
			for i := range out {
				out[i] = "mamba"
				if i%period == offset {
					out[i] = "attention"
				}
			}
			return out
		}
	}
	return nil
}

// isAttentionLayer reports whether a layer_types entry keeps a KV cache.
func isAttentionLayer(t string) bool {
	t = strings.ToLower(t)
	if strings.Contains(t, "linear") {
		return false
	}
	return strings.Contains(t, "attention") || t == "attn"
}

// KVBytesPerToken returns the KV-cache bytes one token costs with
// bytesPerElem bytes per element. Only attention layers count when
// LayerTypes marks others as linear attention, mamba, etc.
func (c *ModelConfig) KVBytesPerToken(bytesPerElem float64) int64 {
	if c == nil || c.NumLayers <= 0 {
		return 0
	}
	layers := c.NumLayers
	if len(c.LayerTypes) > 0 {
		layers = 0
		for i, t := range c.LayerTypes {
			if i >= c.NumLayers {
				break
			}
			if isAttentionLayer(t) {
				layers++
			}
		}
	}
	var perLayer float64
	if c.kvLoraRank > 0 {
		perLayer = float64(c.kvLoraRank + c.qkRopeDim)
	} else {
		kv := c.NumKVHeads
		if kv == 0 {
			kv = c.NumHeads
		}
		hd := c.HeadDim
		if hd == 0 && c.NumHeads > 0 {
			hd = c.HiddenSize / c.NumHeads
		}
		perLayer = float64(2 * kv * hd)
	}
	return int64(math.Round(float64(layers) * perLayer * bytesPerElem))
}
