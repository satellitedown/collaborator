package hf

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
)

// GGUFMeta is the subset of GGUF header metadata needed for sizing and serving.
type GGUFMeta struct {
	Architecture    string
	Name            string
	FileType        int
	ContextLength   int
	BlockCount      int
	EmbeddingLength int
	HeadCount       int
	HeadCountKV     []int // per layer if the file stores an array, else one element; nil when absent
	KeyLength       int
	ValueLength     int
	SlidingWindow   int
	ExpertCount     int
	ChatTemplate    string

	// fullAttentionInterval marks hybrid models (qwen3next, qwen35) whose
	// scalar head_count_kv applies only to every Nth layer; the others are
	// linear-attention layers without a KV cache.
	fullAttentionInterval int
}

// KVBytesPerToken returns the KV-cache bytes one token of context costs:
// the sum over layers of kv_heads·(key_len+value_len)·bytesPerElem. Layers
// with zero KV heads (recurrent/hybrid layers) contribute nothing.
func (m *GGUFMeta) KVBytesPerToken(bytesPerElem float64) int64 {
	if m == nil || m.BlockCount <= 0 {
		return 0
	}
	keyLen, valLen := m.KeyLength, m.ValueLength
	if m.HeadCount > 0 {
		if keyLen == 0 {
			keyLen = m.EmbeddingLength / m.HeadCount
		}
		if valLen == 0 {
			valLen = m.EmbeddingLength / m.HeadCount
		}
	}
	attnLayers := int64(m.BlockCount)
	if m.fullAttentionInterval > 1 {
		attnLayers /= int64(m.fullAttentionInterval)
	}
	var heads int64
	switch {
	case len(m.HeadCountKV) == 0:
		heads = int64(m.HeadCount) * attnLayers
	case len(m.HeadCountKV) == 1:
		heads = int64(m.HeadCountKV[0]) * attnLayers
	default:
		for i, h := range m.HeadCountKV {
			if i >= m.BlockCount {
				break
			}
			heads += int64(h)
		}
	}
	return int64(math.Round(float64(heads) * float64(keyLen+valLen) * bytesPerElem))
}

// maxGGUFHeader bounds how much of a file GGUFMetadata will read; real
// headers (tokenizer included) are a few MB to a few tens of MB.
const maxGGUFHeader = 256 << 20

// GGUFMetadata streams the header of a GGUF file and parses its key/value
// section, stopping before the tensor data.
func (c *Client) GGUFMetadata(ctx context.Context, repo, revision, path string) (*GGUFMeta, error) {
	if err := checkRepo(repo); err != nil {
		return nil, err
	}
	h := http.Header{}
	h.Set("Range", fmt.Sprintf("bytes=0-%d", maxGGUFHeader-1))
	resp, err := c.get(ctx, ResolveURL(c.endpoint(), repo, revision, path), path+" in "+repo, h)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	m, err := parseGGUF(io.LimitReader(resp.Body, maxGGUFHeader))
	if err != nil {
		return nil, fmt.Errorf("%s in %s: %w", path, repo, err)
	}
	return m, nil
}

// GGUF value types.
const (
	ggufUint8 uint32 = iota
	ggufInt8
	ggufUint16
	ggufInt16
	ggufUint32
	ggufInt32
	ggufFloat32
	ggufBool
	ggufString
	ggufArray
	ggufUint64
	ggufInt64
	ggufFloat64
)

var ggufFixedSize = map[uint32]int64{
	ggufUint8: 1, ggufInt8: 1, ggufBool: 1,
	ggufUint16: 2, ggufInt16: 2,
	ggufUint32: 4, ggufInt32: 4, ggufFloat32: 4,
	ggufUint64: 8, ggufInt64: 8, ggufFloat64: 8,
}

const (
	ggufMagic        = 0x46554747 // "GGUF" little-endian
	maxGGUFKeyLen    = 1 << 16
	maxGGUFKVCount   = 1 << 20
	maxGGUFString    = 64 << 20
	maxGGUFIntArray  = 1 << 16 // per-layer arrays are tiny; larger numeric arrays are skipped
	maxGGUFNestDepth = 8
)

var errTruncated = errors.New("truncated GGUF header")

type ggufReader struct {
	r   *bufio.Reader
	buf [8]byte
}

func (g *ggufReader) full(n int) ([]byte, error) {
	if _, err := io.ReadFull(g.r, g.buf[:n]); err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, errTruncated
		}
		return nil, err
	}
	return g.buf[:n], nil
}

func (g *ggufReader) u32() (uint32, error) {
	b, err := g.full(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (g *ggufReader) u64() (uint64, error) {
	b, err := g.full(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (g *ggufReader) discard(n uint64) error {
	for n > 0 {
		chunk := n
		if chunk > 1<<30 {
			chunk = 1 << 30
		}
		d, err := g.r.Discard(int(chunk))
		n -= uint64(d)
		if err != nil {
			if errors.Is(err, io.EOF) {
				return errTruncated
			}
			return err
		}
	}
	return nil
}

func (g *ggufReader) str(limit uint64) (string, error) {
	n, err := g.u64()
	if err != nil {
		return "", err
	}
	if n > limit {
		return "", fmt.Errorf("GGUF string of %d bytes exceeds limit (corrupt file?)", n)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(g.r, b); err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return "", errTruncated
		}
		return "", err
	}
	return string(b), nil
}

func (g *ggufReader) skipString() error {
	n, err := g.u64()
	if err != nil {
		return err
	}
	return g.discard(n)
}

// skip consumes a value of type t without retaining it.
func (g *ggufReader) skip(t uint32, depth int) error {
	if sz, ok := ggufFixedSize[t]; ok {
		return g.discard(uint64(sz))
	}
	switch t {
	case ggufString:
		return g.skipString()
	case ggufArray:
		et, err := g.u32()
		if err != nil {
			return err
		}
		n, err := g.u64()
		if err != nil {
			return err
		}
		return g.skipArrayBody(et, n, depth)
	}
	return fmt.Errorf("unknown GGUF value type %d", t)
}

// number reads a scalar numeric value of type t; ok is false for
// non-numeric types (the value is then left unread).
func (g *ggufReader) number(t uint32) (v int64, ok bool, err error) {
	sz, fixed := ggufFixedSize[t]
	if !fixed {
		return 0, false, nil
	}
	b, err := g.full(int(sz))
	if err != nil {
		return 0, true, err
	}
	switch t {
	case ggufUint8, ggufBool:
		v = int64(b[0])
	case ggufInt8:
		v = int64(int8(b[0]))
	case ggufUint16:
		v = int64(binary.LittleEndian.Uint16(b))
	case ggufInt16:
		v = int64(int16(binary.LittleEndian.Uint16(b)))
	case ggufUint32:
		v = int64(binary.LittleEndian.Uint32(b))
	case ggufInt32:
		v = int64(int32(binary.LittleEndian.Uint32(b)))
	case ggufFloat32:
		v = int64(math.Float32frombits(binary.LittleEndian.Uint32(b)))
	case ggufUint64:
		u := binary.LittleEndian.Uint64(b)
		if u > math.MaxInt64 {
			u = math.MaxInt64
		}
		v = int64(u)
	case ggufInt64:
		v = int64(binary.LittleEndian.Uint64(b))
	case ggufFloat64:
		v = int64(math.Float64frombits(binary.LittleEndian.Uint64(b)))
	}
	return v, true, nil
}

// numbers reads a numeric scalar (one element) or a small numeric array.
// Other values are skipped and reported as nil.
func (g *ggufReader) numbers(t uint32) ([]int64, error) {
	if t != ggufArray {
		v, ok, err := g.number(t)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, g.skip(t, 0)
		}
		return []int64{v}, nil
	}
	et, err := g.u32()
	if err != nil {
		return nil, err
	}
	n, err := g.u64()
	if err != nil {
		return nil, err
	}
	if _, fixed := ggufFixedSize[et]; !fixed || n > maxGGUFIntArray {
		// Re-skip the array body: element type and count are already consumed.
		return nil, g.skipArrayBody(et, n, 0)
	}
	out := make([]int64, n)
	for i := range out {
		v, _, err := g.number(et)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

func (g *ggufReader) skipArrayBody(et uint32, n uint64, depth int) error {
	if depth >= maxGGUFNestDepth {
		return errors.New("GGUF arrays nested too deeply (corrupt file?)")
	}
	if sz, ok := ggufFixedSize[et]; ok {
		if n > math.MaxInt64/uint64(sz) {
			return fmt.Errorf("GGUF array of %d elements is too large (corrupt file?)", n)
		}
		return g.discard(n * uint64(sz))
	}
	if et != ggufString && et != ggufArray {
		return fmt.Errorf("unknown GGUF array element type %d", et)
	}
	for i := uint64(0); i < n; i++ {
		if err := g.skip(et, depth+1); err != nil {
			return err
		}
	}
	return nil
}

// archKeys are the "<arch>.<suffix>" keys parseGGUF keeps.
var archKeys = map[string]bool{
	"context_length":           true,
	"block_count":              true,
	"embedding_length":         true,
	"expert_count":             true,
	"attention.head_count":     true,
	"attention.head_count_kv":  true,
	"attention.key_length":     true,
	"attention.value_length":   true,
	"attention.sliding_window": true,
	"full_attention_interval":  true,
}

// parseGGUF reads a little-endian GGUF v2/v3 header up to the end of the
// key/value section. It never reads tensor infos or data.
func parseGGUF(r io.Reader) (*GGUFMeta, error) {
	g := &ggufReader{r: bufio.NewReaderSize(r, 256<<10)}
	magic, err := g.u32()
	if err != nil {
		return nil, err
	}
	if magic != ggufMagic {
		return nil, errors.New("not a GGUF file (bad magic)")
	}
	version, err := g.u32()
	if err != nil {
		return nil, err
	}
	switch {
	case version == 2 || version == 3:
	case version&0xFFFF == 0 && version>>16 != 0:
		return nil, errors.New("big-endian GGUF files are not supported")
	default:
		return nil, fmt.Errorf("unsupported GGUF version %d (need 2 or 3)", version)
	}
	if _, err := g.u64(); err != nil { // tensor count
		return nil, err
	}
	kvCount, err := g.u64()
	if err != nil {
		return nil, err
	}
	if kvCount > maxGGUFKVCount {
		return nil, fmt.Errorf("GGUF header claims %d metadata keys (corrupt file?)", kvCount)
	}
	m := &GGUFMeta{}
	nums := map[string][]int64{}
	for i := uint64(0); i < kvCount; i++ {
		key, err := g.str(maxGGUFKeyLen)
		if err != nil {
			return nil, err
		}
		t, err := g.u32()
		if err != nil {
			return nil, err
		}
		switch key {
		case "general.architecture", "general.name", "tokenizer.chat_template":
			if t != ggufString {
				if err := g.skip(t, 0); err != nil {
					return nil, err
				}
				continue
			}
			s, err := g.str(maxGGUFString)
			if err != nil {
				return nil, err
			}
			switch key {
			case "general.architecture":
				m.Architecture = s
			case "general.name":
				m.Name = s
			default:
				m.ChatTemplate = s
			}
			continue
		case "general.file_type":
			v, err := g.numbers(t)
			if err != nil {
				return nil, err
			}
			if len(v) == 1 {
				m.FileType = int(v[0])
			}
			continue
		}
		if _, suffix, ok := strings.Cut(key, "."); ok && archKeys[suffix] {
			v, err := g.numbers(t)
			if err != nil {
				return nil, err
			}
			if v != nil {
				nums[key] = v
			}
			continue
		}
		if err := g.skip(t, 0); err != nil {
			return nil, err
		}
	}
	if m.Architecture == "" {
		return nil, errors.New("GGUF header has no general.architecture")
	}
	p := m.Architecture + "."
	scalar := func(k string) int {
		v := nums[p+k]
		best := int64(0)
		for _, x := range v {
			best = max(best, x)
		}
		return int(min(best, math.MaxInt32))
	}
	m.ContextLength = scalar("context_length")
	m.BlockCount = scalar("block_count")
	m.EmbeddingLength = scalar("embedding_length")
	m.HeadCount = scalar("attention.head_count")
	m.KeyLength = scalar("attention.key_length")
	m.ValueLength = scalar("attention.value_length")
	m.SlidingWindow = scalar("attention.sliding_window")
	m.fullAttentionInterval = scalar("full_attention_interval")
	m.ExpertCount = scalar("expert_count")
	if kv, ok := nums[p+"attention.head_count_kv"]; ok {
		m.HeadCountKV = make([]int, len(kv))
		for i, x := range kv {
			m.HeadCountKV[i] = int(min(max(x, 0), math.MaxInt32))
		}
	}
	return m, nil
}
