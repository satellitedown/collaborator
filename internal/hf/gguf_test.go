package hf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"slices"
	"strings"
	"testing"
)

// ggufEnc builds synthetic GGUF headers.
type ggufEnc struct{ b bytes.Buffer }

func (e *ggufEnc) u32(v uint32) { binary.Write(&e.b, binary.LittleEndian, v) }
func (e *ggufEnc) u64(v uint64) { binary.Write(&e.b, binary.LittleEndian, v) }
func (e *ggufEnc) str(s string) { e.u64(uint64(len(s))); e.b.WriteString(s) }

func newGGUF(version uint32, kvs int) *ggufEnc {
	e := &ggufEnc{}
	e.u32(ggufMagic)
	e.u32(version)
	e.u64(291) // tensor count
	e.u64(uint64(kvs))
	return e
}

func (e *ggufEnc) kvString(k, v string) { e.str(k); e.u32(ggufString); e.str(v) }
func (e *ggufEnc) kvU32(k string, v uint32) {
	e.str(k)
	e.u32(ggufUint32)
	e.u32(v)
}

// kvTyped writes a scalar of any fixed-size type.
func (e *ggufEnc) kvTyped(k string, t uint32, v any) {
	e.str(k)
	e.u32(t)
	binary.Write(&e.b, binary.LittleEndian, v)
}

func (e *ggufEnc) kvStringArray(k string, vs []string) {
	e.str(k)
	e.u32(ggufArray)
	e.u32(ggufString)
	e.u64(uint64(len(vs)))
	for _, v := range vs {
		e.str(v)
	}
}

func (e *ggufEnc) kvArray(k string, et uint32, n int, elem func(i int)) {
	e.str(k)
	e.u32(ggufArray)
	e.u32(et)
	e.u64(uint64(n))
	for i := range n {
		elem(i)
	}
}

const testTemplate = "{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}{% if enable_thinking %}<think>{% endif %}"

// llamaHeader is a realistic small header: scalars of several types, a big
// tokenizer string array, float/int arrays, a nested array and the template.
func llamaHeader(t *testing.T, version uint32) []byte {
	t.Helper()
	e := newGGUF(version, 17)
	e.kvString("general.architecture", "llama")
	e.kvString("general.name", "Test Llama")
	e.kvU32("general.file_type", 15)
	e.kvTyped("general.quantization_version", ggufUint64, uint64(2))
	e.kvTyped("llama.context_length", ggufUint64, uint64(131072))
	e.kvU32("llama.block_count", 32)
	e.kvTyped("llama.embedding_length", ggufInt32, int32(4096))
	e.kvTyped("llama.attention.head_count", ggufUint16, uint16(32))
	e.kvU32("llama.attention.head_count_kv", 8)
	e.kvTyped("llama.rope.freq_base", ggufFloat32, float32(500000))
	e.kvTyped("llama.attention.layer_norm_rms_epsilon", ggufFloat64, 1e-5)
	e.kvTyped("tokenizer.ggml.add_bos_token", ggufBool, uint8(1))
	tokens := make([]string, 5000)
	for i := range tokens {
		tokens[i] = strings.Repeat("t", i%17)
	}
	e.kvStringArray("tokenizer.ggml.tokens", tokens)
	e.kvArray("tokenizer.ggml.scores", ggufFloat32, len(tokens), func(i int) { binary.Write(&e.b, binary.LittleEndian, float32(i)) })
	e.kvArray("tokenizer.ggml.token_type", ggufInt32, len(tokens), func(int) { binary.Write(&e.b, binary.LittleEndian, int32(1)) })
	// Nested array of int8 arrays: exercises recursive skipping.
	e.kvArray("custom.nested", ggufArray, 3, func(i int) {
		e.u32(ggufInt8)
		e.u64(uint64(i + 2))
		for range i + 2 {
			e.b.WriteByte(7)
		}
	})
	e.kvString("tokenizer.chat_template", testTemplate)
	// Tensor info would follow; the parser must not need it.
	e.b.WriteString("TENSORINFO")
	return e.b.Bytes()
}

func TestParseGGUFV3(t *testing.T) {
	for _, v := range []uint32{2, 3} {
		m, err := parseGGUF(bytes.NewReader(llamaHeader(t, v)))
		if err != nil {
			t.Fatalf("v%d: %v", v, err)
		}
		want := GGUFMeta{
			Architecture: "llama", Name: "Test Llama", FileType: 15, ContextLength: 131072,
			BlockCount: 32, EmbeddingLength: 4096, HeadCount: 32, HeadCountKV: []int{8},
			ChatTemplate: testTemplate,
		}
		if m.Architecture != want.Architecture || m.Name != want.Name || m.FileType != want.FileType ||
			m.ContextLength != want.ContextLength || m.BlockCount != want.BlockCount ||
			m.EmbeddingLength != want.EmbeddingLength || m.HeadCount != want.HeadCount ||
			len(m.HeadCountKV) != 1 || m.HeadCountKV[0] != 8 || m.ChatTemplate != want.ChatTemplate {
			t.Fatalf("v%d: got %+v", v, m)
		}
		// Llama 3 8B: 32 layers · 8 KV heads · (128+128) · 2 bytes = 131072 B/token.
		if got := m.KVBytesPerToken(2); got != 131072 {
			t.Fatalf("KV f16 = %d, want 131072", got)
		}
		if got := m.KVBytesPerToken(1.0625); got != 69632 {
			t.Fatalf("KV q8_0 = %d, want 69632", got)
		}
	}
}

func TestParseGGUFStopsAfterKV(t *testing.T) {
	data := llamaHeader(t, 3)
	// A reader that fails past the KV section proves the parser stops there.
	kvEnd := bytes.LastIndex(data, []byte("TENSORINFO"))
	r := io.MultiReader(bytes.NewReader(data[:kvEnd]), failingReader{})
	if _, err := parseGGUF(r); err != nil {
		t.Fatalf("parser read past the KV section: %v", err)
	}
}

type failingReader struct{}

func (failingReader) Read([]byte) (int, error) { return 0, errors.New("read past KV section") }

func TestParseGGUFPerLayerKVHeads(t *testing.T) {
	// Hybrid layout: attention every 4th layer, recurrent layers have 0 KV heads.
	const layers = 8
	e := newGGUF(3, 7)
	e.kvString("general.architecture", "lfm2")
	e.kvU32("lfm2.block_count", layers)
	e.kvU32("lfm2.embedding_length", 2048)
	e.kvU32("lfm2.attention.head_count", 32)
	e.kvArray("lfm2.attention.head_count_kv", ggufInt32, layers, func(i int) {
		v := int32(0)
		if i%4 == 3 {
			v = 8
		}
		binary.Write(&e.b, binary.LittleEndian, v)
	})
	e.kvU32("lfm2.attention.key_length", 64)
	e.kvU32("lfm2.attention.value_length", 64)
	m, err := parseGGUF(bytes.NewReader(e.b.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{0, 0, 0, 8, 0, 0, 0, 8}; !slices.Equal(m.HeadCountKV, want) {
		t.Fatalf("HeadCountKV = %v, want %v", m.HeadCountKV, want)
	}
	// 2 attention layers · 8 heads · (64+64) · 2 bytes.
	if got := m.KVBytesPerToken(2); got != 2*8*128*2 {
		t.Fatalf("KV = %d, want %d", got, 2*8*128*2)
	}
}

func TestGGUFFullAttentionInterval(t *testing.T) {
	// qwen35-style hybrid: scalar head_count_kv applies to every 4th of 64 layers.
	e := newGGUF(3, 7)
	e.kvString("general.architecture", "qwen35")
	e.kvU32("qwen35.block_count", 64)
	e.kvU32("qwen35.attention.head_count", 24)
	e.kvU32("qwen35.attention.head_count_kv", 4)
	e.kvU32("qwen35.attention.key_length", 256)
	e.kvU32("qwen35.attention.value_length", 256)
	e.kvU32("qwen35.full_attention_interval", 4)
	m, err := parseGGUF(bytes.NewReader(e.b.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := m.KVBytesPerToken(2), int64(16*4*512*2); got != want {
		t.Fatalf("KV = %d, want %d", got, want)
	}
}

func TestParseGGUFDefaultsKeyLength(t *testing.T) {
	m := &GGUFMeta{BlockCount: 40, EmbeddingLength: 5120, HeadCount: 40}
	// No head_count_kv → MHA: 40 layers · 40 heads · (128+128) · 2.
	if got := m.KVBytesPerToken(2); got != 40*40*256*2 {
		t.Fatalf("KV = %d", got)
	}
}

func TestParseGGUFTruncated(t *testing.T) {
	data := llamaHeader(t, 3)
	kvEnd := bytes.LastIndex(data, []byte("TENSORINFO"))
	// Every prefix shorter than the KV section must fail cleanly as truncated.
	for _, n := range []int{0, 3, 4, 10, 23, 30, 60, kvEnd / 3, kvEnd / 2, kvEnd - 40, kvEnd - 1} {
		_, err := parseGGUF(bytes.NewReader(data[:n]))
		if !errors.Is(err, errTruncated) {
			t.Fatalf("prefix %d/%d: err = %v, want truncated", n, kvEnd, err)
		}
	}
}

func TestParseGGUFRejects(t *testing.T) {
	cases := map[string][]byte{
		"magic": []byte("GGML\x03\x00\x00\x00"),
		"v1":    newGGUF(1, 0).b.Bytes(),
		"big-endian": func() []byte {
			b := []byte("GGUF")
			return binary.BigEndian.AppendUint32(b, 3)
		}(),
		"no-arch": newGGUF(3, 0).b.Bytes(),
		"huge-string": func() []byte {
			e := newGGUF(3, 1)
			e.u64(math.MaxUint32 + 1)
			return e.b.Bytes()
		}(),
		"bad-type": func() []byte {
			e := newGGUF(3, 1)
			e.str("x.y")
			e.u32(99)
			return e.b.Bytes()
		}(),
	}
	for name, data := range cases {
		_, err := parseGGUF(bytes.NewReader(data))
		if err == nil || errors.Is(err, errTruncated) {
			t.Errorf("%s: err = %v, want a format error", name, err)
		}
	}
}
