// Package hf is a small Hugging Face Hub client: model search, repository
// listings, config/chat-template fetching, streaming GGUF header parsing and
// grouping of repository files into runnable variants.
package hf

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// DefaultEndpoint is the public Hugging Face Hub.
const DefaultEndpoint = "https://huggingface.co"

// Errors wrapped by Client methods; test with errors.Is.
var (
	// ErrNotFound reports a missing repository, revision or file.
	ErrNotFound = errors.New("not found on Hugging Face")
	// ErrUnauthorized reports a gated or private resource the token cannot access.
	ErrUnauthorized = errors.New("Hugging Face access denied")
)

const (
	maxJSONBytes = 64 << 20
	maxTreePages = 200
)

// Client talks to the Hugging Face Hub HTTP API. The zero value is usable;
// empty fields fall back to DefaultEndpoint, http.DefaultClient and
// UserAgent "collaborator".
type Client struct {
	Endpoint  string
	Token     string
	UserAgent string
	HTTP      *http.Client
}

// New returns a Client for the public Hub with sane timeouts.
func New(token string) *Client {
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.DialContext = (&net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}).DialContext
	tr.TLSHandshakeTimeout = 15 * time.Second
	tr.ResponseHeaderTimeout = 45 * time.Second
	return &Client{
		Endpoint:  DefaultEndpoint,
		Token:     token,
		UserAgent: "collaborator",
		HTTP:      &http.Client{Transport: tr, Timeout: 3 * time.Minute},
	}
}

func (c *Client) endpoint() string {
	if c.Endpoint == "" {
		return DefaultEndpoint
	}
	return strings.TrimRight(c.Endpoint, "/")
}

func (c *Client) httpClient() *http.Client {
	if c.HTTP == nil {
		return http.DefaultClient
	}
	return c.HTTP
}

var repoIDRe = regexp.MustCompile(`^(?:[A-Za-z0-9][A-Za-z0-9._-]*/)?[A-Za-z0-9][A-Za-z0-9._-]*$`)

func checkRepo(repo string) error {
	if !repoIDRe.MatchString(repo) || strings.Contains(repo, "..") {
		return fmt.Errorf("invalid Hugging Face repository id %q (expected owner/name)", repo)
	}
	return nil
}

func rev(revision string) string {
	if revision == "" {
		return "main"
	}
	return revision
}

// ResolveURL returns the download URL of a file in a repository.
func ResolveURL(endpoint, repo, revision, path string) string {
	if endpoint == "" {
		endpoint = DefaultEndpoint
	}
	segs := strings.Split(strings.TrimLeft(path, "/"), "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	return strings.TrimRight(endpoint, "/") + "/" + repo + "/resolve/" + url.PathEscape(rev(revision)) + "/" + strings.Join(segs, "/")
}

// get performs an authenticated GET. what names the resource in errors.
func (c *Client) get(ctx context.Context, rawURL, what string, header http.Header) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, err
	}
	ua := c.UserAgent
	if ua == "" {
		ua = "collaborator"
	}
	req.Header.Set("User-Agent", ua)
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	for k, v := range header {
		req.Header[k] = v
	}
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetching %s from Hugging Face: %w", what, err)
	}
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		return resp, nil
	}
	defer resp.Body.Close()
	return nil, c.statusError(resp, what)
}

func (c *Client) statusError(resp *http.Response, what string) error {
	code := resp.Header.Get("X-Error-Code")
	msg := resp.Header.Get("X-Error-Message")
	if msg == "" {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		var e struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(body, &e) == nil && e.Error != "" {
			msg = e.Error
		} else {
			msg = strings.TrimSpace(string(body))
		}
	}
	switch {
	case resp.StatusCode == http.StatusNotFound && code == "RevisionNotFound":
		return fmt.Errorf("%s: revision not found: %w", what, ErrNotFound)
	case resp.StatusCode == http.StatusNotFound && code == "EntryNotFound":
		return fmt.Errorf("%s: file not found: %w", what, ErrNotFound)
	case resp.StatusCode == http.StatusNotFound:
		return fmt.Errorf("%s: repository not found: %w", what, ErrNotFound)
	case code == "GatedRepo":
		return fmt.Errorf("%s: the repository is gated: accept its terms on huggingface.co and set a Hugging Face token with access: %w", what, ErrUnauthorized)
	case resp.StatusCode == http.StatusUnauthorized && c.Token == "":
		return fmt.Errorf("%s: repository not found, or it is private/gated and needs a Hugging Face token: %w", what, ErrUnauthorized)
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		return fmt.Errorf("%s: the Hugging Face token was rejected or lacks access (%s): %w", what, firstNonEmpty(msg, resp.Status), ErrUnauthorized)
	case resp.StatusCode == http.StatusTooManyRequests:
		return fmt.Errorf("%s: rate limited by Hugging Face; wait a few minutes (a Hugging Face token raises the limit)", what)
	}
	if msg != "" {
		return fmt.Errorf("%s: Hugging Face returned %s: %s", what, resp.Status, msg)
	}
	return fmt.Errorf("%s: Hugging Face returned %s", what, resp.Status)
}

func firstNonEmpty(s ...string) string {
	for _, v := range s {
		if v != "" {
			return v
		}
	}
	return ""
}

func (c *Client) getJSON(ctx context.Context, rawURL, what string, v any) (http.Header, error) {
	resp, err := c.get(ctx, rawURL, what, nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxJSONBytes)).Decode(v); err != nil {
		return nil, fmt.Errorf("%s: decoding Hugging Face response: %w", what, err)
	}
	return resp.Header, nil
}

// gatedFlag decodes the Hub's "gated" field: false, "auto" or "manual".
type gatedFlag bool

func (g *gatedFlag) UnmarshalJSON(b []byte) error {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	switch t := v.(type) {
	case bool:
		*g = gatedFlag(t)
	case string:
		*g = gatedFlag(t != "" && t != "false")
	default:
		*g = false
	}
	return nil
}

// SearchOptions selects models for Search.
type SearchOptions struct {
	Query    string
	GGUFOnly bool
	Sort     string // downloads (default) | likes | trending | updated
	Limit    int    // default 30, max 100
}

// ModelSummary is one search hit.
type ModelSummary struct {
	ID           string
	Downloads    int64
	Likes        int64
	LastModified time.Time
	Tags         []string
	PipelineTag  string
	Gated        bool
	Formats      []string // "gguf", "safetensors"
}

type apiModel struct {
	ID           string    `json:"id"`
	Downloads    int64     `json:"downloads"`
	Likes        int64     `json:"likes"`
	LastModified time.Time `json:"lastModified"`
	Tags         []string  `json:"tags"`
	PipelineTag  string    `json:"pipeline_tag"`
	Gated        gatedFlag `json:"gated"`
	LibraryName  string    `json:"library_name"`
}

func (m apiModel) summary() ModelSummary {
	s := ModelSummary{
		ID:           m.ID,
		Downloads:    m.Downloads,
		Likes:        m.Likes,
		LastModified: m.LastModified,
		Tags:         m.Tags,
		PipelineTag:  m.PipelineTag,
		Gated:        bool(m.Gated),
	}
	var gguf, st bool
	for _, t := range m.Tags {
		switch t {
		case "gguf":
			gguf = true
		case "safetensors":
			st = true
		}
	}
	gguf = gguf || m.LibraryName == "gguf"
	if gguf {
		s.Formats = append(s.Formats, "gguf")
	}
	if st {
		s.Formats = append(s.Formats, "safetensors")
	}
	return s
}

var sortKeys = map[string]string{
	"":          "downloads",
	"downloads": "downloads",
	"likes":     "likes",
	"trending":  "trendingScore",
	"updated":   "lastModified",
}

var summaryFields = []string{"downloads", "likes", "lastModified", "tags", "pipeline_tag", "gated", "library_name"}

func (c *Client) listModels(ctx context.Context, q url.Values, what string) ([]ModelSummary, error) {
	for _, f := range summaryFields {
		q.Add("expand[]", f)
	}
	var raw []apiModel
	if _, err := c.getJSON(ctx, c.endpoint()+"/api/models?"+q.Encode(), what, &raw); err != nil {
		return nil, err
	}
	out := make([]ModelSummary, 0, len(raw))
	for _, m := range raw {
		out = append(out, m.summary())
	}
	return out, nil
}

func clampLimit(n int) int {
	switch {
	case n <= 0:
		return 30
	case n > 100:
		return 100
	}
	return n
}

// Search lists models matching o, most popular first.
func (c *Client) Search(ctx context.Context, o SearchOptions) ([]ModelSummary, error) {
	sortKey, ok := sortKeys[o.Sort]
	if !ok {
		return nil, fmt.Errorf("unknown sort %q (use downloads, likes, trending or updated)", o.Sort)
	}
	q := url.Values{}
	if s := strings.TrimSpace(o.Query); s != "" {
		q.Set("search", s)
	}
	if o.GGUFOnly {
		q.Add("filter", "gguf")
	}
	q.Set("sort", sortKey)
	q.Set("direction", "-1")
	q.Set("limit", strconv.Itoa(clampLimit(o.Limit)))
	return c.listModels(ctx, q, "model search")
}

// Quantizations lists GGUF repositories quantized from baseRepo, by downloads.
func (c *Client) Quantizations(ctx context.Context, baseRepo string, limit int) ([]ModelSummary, error) {
	if err := checkRepo(baseRepo); err != nil {
		return nil, err
	}
	q := url.Values{}
	q.Add("filter", "base_model:quantized:"+baseRepo)
	q.Add("filter", "gguf")
	q.Set("sort", "downloads")
	q.Set("direction", "-1")
	q.Set("limit", strconv.Itoa(clampLimit(limit)))
	out, err := c.listModels(ctx, q, "quantizations of "+baseRepo)
	if err != nil {
		return nil, err
	}
	kept := out[:0]
	for _, m := range out {
		if !strings.EqualFold(m.ID, baseRepo) {
			kept = append(kept, m)
		}
	}
	return kept, nil
}

// File is one file of a repository.
type File struct {
	Path   string
	Size   int64
	SHA256 string // LFS oid when known
}

// GGUFSummary is the Hub's own GGUF analysis of a repository.
type GGUFSummary struct {
	Architecture  string
	ContextLength int
	ChatTemplate  string
	Total         int64 // parameter count
}

// RepoInfo describes a repository at a revision.
type RepoInfo struct {
	ID, SHA     string
	Gated       bool
	Private     bool
	Tags        []string
	PipelineTag string
	License     string
	BaseModels  []string
	Files       []File // recursive, with sizes
	Params      int64
	GGUF        *GGUFSummary
}

type apiRepo struct {
	ID          string          `json:"id"`
	SHA         string          `json:"sha"`
	Private     bool            `json:"private"`
	Gated       gatedFlag       `json:"gated"`
	Tags        []string        `json:"tags"`
	PipelineTag string          `json:"pipeline_tag"`
	CardData    json.RawMessage `json:"cardData"`
	Safetensors *struct {
		Total int64 `json:"total"`
	} `json:"safetensors"`
	GGUF *struct {
		Total         int64  `json:"total"`
		Architecture  string `json:"architecture"`
		ContextLength int    `json:"context_length"`
		ChatTemplate  string `json:"chat_template"`
	} `json:"gguf"`
}

type treeEntry struct {
	Type string `json:"type"`
	Path string `json:"path"`
	Size int64  `json:"size"`
	LFS  *struct {
		OID  string `json:"oid"`
		Size int64  `json:"size"`
	} `json:"lfs"`
}

// Repo fetches repository metadata and its full recursive file listing.
func (c *Client) Repo(ctx context.Context, repo, revision string) (*RepoInfo, error) {
	if err := checkRepo(repo); err != nil {
		return nil, err
	}
	what := repo
	var a apiRepo
	if _, err := c.getJSON(ctx, c.endpoint()+"/api/models/"+repo+"/revision/"+url.PathEscape(rev(revision)), what, &a); err != nil {
		return nil, err
	}
	info := &RepoInfo{
		ID:          firstNonEmpty(a.ID, repo),
		SHA:         a.SHA,
		Gated:       bool(a.Gated),
		Private:     a.Private,
		Tags:        a.Tags,
		PipelineTag: a.PipelineTag,
	}
	info.License, info.BaseModels = cardMeta(a.CardData, a.Tags)
	if a.Safetensors != nil {
		info.Params = a.Safetensors.Total
	}
	if a.GGUF != nil {
		info.GGUF = &GGUFSummary{
			Architecture:  a.GGUF.Architecture,
			ContextLength: a.GGUF.ContextLength,
			ChatTemplate:  a.GGUF.ChatTemplate,
			Total:         a.GGUF.Total,
		}
		if info.Params == 0 {
			info.Params = a.GGUF.Total
		}
	}
	// List the tree at the resolved commit so files match SHA.
	treeRev := firstNonEmpty(a.SHA, rev(revision))
	next := c.endpoint() + "/api/models/" + info.ID + "/tree/" + url.PathEscape(treeRev) + "?recursive=true&expand=false"
	for page := 0; next != ""; page++ {
		if page == maxTreePages {
			return nil, fmt.Errorf("%s: file listing exceeds %d pages", what, maxTreePages)
		}
		var entries []treeEntry
		h, err := c.getJSON(ctx, next, what+" file list", &entries)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			if e.Type != "file" {
				continue
			}
			f := File{Path: e.Path, Size: e.Size}
			if e.LFS != nil {
				f.SHA256 = e.LFS.OID
				if e.LFS.Size > 0 {
					f.Size = e.LFS.Size
				}
			}
			info.Files = append(info.Files, f)
		}
		next = nextLink(h.Get("Link"), next)
	}
	return info, nil
}

// cardMeta extracts the license and base models from cardData, falling back to tags.
func cardMeta(card json.RawMessage, tags []string) (license string, bases []string) {
	var cd struct {
		License   any `json:"license"`
		BaseModel any `json:"base_model"`
	}
	if len(card) > 0 {
		_ = json.Unmarshal(card, &cd)
	}
	if s, ok := cd.License.(string); ok {
		license = s
	}
	switch b := cd.BaseModel.(type) {
	case string:
		if b != "" {
			bases = []string{b}
		}
	case []any:
		for _, v := range b {
			if s, ok := v.(string); ok && s != "" {
				bases = append(bases, s)
			}
		}
	}
	for _, t := range tags {
		if license != "" {
			break
		}
		if v, ok := strings.CutPrefix(t, "license:"); ok {
			license = v
		}
	}
	if len(bases) == 0 {
		for _, t := range tags {
			v, ok := strings.CutPrefix(t, "base_model:")
			// Relation tags look like base_model:quantized:org/name.
			if ok && !strings.Contains(v, ":") {
				bases = append(bases, v)
			}
		}
	}
	return license, bases
}

// nextLink returns the absolute rel="next" target of a Link header, or "".
func nextLink(link, current string) string {
	for _, part := range strings.Split(link, ",") {
		segs := strings.Split(part, ";")
		if len(segs) < 2 {
			continue
		}
		target := strings.TrimSpace(segs[0])
		if !strings.HasPrefix(target, "<") || !strings.HasSuffix(target, ">") {
			continue
		}
		isNext := false
		for _, p := range segs[1:] {
			p = strings.ReplaceAll(strings.TrimSpace(p), " ", "")
			if p == `rel="next"` || p == "rel=next" {
				isNext = true
			}
		}
		if !isNext {
			continue
		}
		u, err := url.Parse(target[1 : len(target)-1])
		if err != nil {
			return ""
		}
		base, err := url.Parse(current)
		if err != nil {
			return ""
		}
		return base.ResolveReference(u).String()
	}
	return ""
}

// fetchFile downloads a small repository file (≤ maxJSONBytes).
func (c *Client) fetchFile(ctx context.Context, repo, revision, path string) ([]byte, error) {
	resp, err := c.get(ctx, ResolveURL(c.endpoint(), repo, revision, path), path+" in "+repo, nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxJSONBytes+1))
	if err != nil {
		return nil, fmt.Errorf("reading %s in %s: %w", path, repo, err)
	}
	if len(b) > maxJSONBytes {
		return nil, fmt.Errorf("%s in %s is larger than %d MiB", path, repo, maxJSONBytes>>20)
	}
	return b, nil
}

// ChatTemplate returns the repository's chat template from chat_template.jinja,
// tokenizer_config.json or chat_template.json; "" when it has none.
func (c *Client) ChatTemplate(ctx context.Context, repo, revision string) (string, error) {
	if err := checkRepo(repo); err != nil {
		return "", err
	}
	b, err := c.fetchFile(ctx, repo, revision, "chat_template.jinja")
	if err == nil {
		return string(b), nil
	}
	if !errors.Is(err, ErrNotFound) {
		return "", err
	}
	for _, name := range []string{"tokenizer_config.json", "chat_template.json"} {
		b, err := c.fetchFile(ctx, repo, revision, name)
		if errors.Is(err, ErrNotFound) {
			continue
		}
		if err != nil {
			return "", err
		}
		var v struct {
			ChatTemplate json.RawMessage `json:"chat_template"`
		}
		if err := json.Unmarshal(b, &v); err != nil {
			return "", fmt.Errorf("parsing %s in %s: %w", name, repo, err)
		}
		if t := templateFromJSON(v.ChatTemplate); t != "" {
			return t, nil
		}
	}
	return "", nil
}

// templateFromJSON decodes a chat_template value: a string or a list of
// {name, template}, preferring the "default" entry.
func templateFromJSON(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var list []struct {
		Name     string `json:"name"`
		Template string `json:"template"`
	}
	if json.Unmarshal(raw, &list) != nil || len(list) == 0 {
		return ""
	}
	for _, t := range list {
		if t.Name == "default" {
			return t.Template
		}
	}
	return list[0].Template
}
