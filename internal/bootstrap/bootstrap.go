// Package bootstrap installs the managed toolchain: a pinned uv binary and,
// through it, Google's Colab CLI (with a managed Python) into collaborator's
// data directory. Nothing is added to the user's PATH or global Python.
package bootstrap

import (
	"archive/tar"
	"bufio"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

const (
	// UVVersion is the uv release used to install the Colab CLI.
	UVVersion = "0.13.10"
	// ColabRelease is the google-colab-cli version this build is tested with.
	// 0.8.0 no longer works: runtimes answer its SSH upgrade with HTTP 403.
	ColabRelease = "0.8.1"
	// ColabPackage is the PyPI requirement for Google's Colab CLI. keyrings.alt
	// gives the CLI a file-backed credential store on machines without an OS
	// keyring (otherwise it asks to sign in on every command).
	ColabPackage = "google-colab-cli==" + ColabRelease
	// PythonVersion is the managed interpreter for the Colab CLI.
	PythonVersion = "3.12"
)

// Toolchain is the managed install rooted at Dir.
type Toolchain struct {
	Dir      string // e.g. ~/.local/share/collaborator/tools
	CacheDir string // uv cache
}

// Progress receives install progress: a step label, byte counters (total 0 =
// indeterminate) and output lines.
type Progress func(step string, done, total int64, line string)

// BinDir holds uv and the colab entry point.
func (t Toolchain) BinDir() string { return filepath.Join(t.Dir, "bin") }

// UVPath is the managed uv binary.
func (t Toolchain) UVPath() string { return filepath.Join(t.BinDir(), "uv") }

// ColabPython is the interpreter of the Colab CLI's tool environment.
func (t Toolchain) ColabPython() string {
	return filepath.Join(t.Dir, "uv-tools", "google-colab-cli", "bin", "python")
}

// ColabPath is the managed colab entry point.
func (t Toolchain) ColabPath() string { return filepath.Join(t.BinDir(), "colab") }

// Installed reports whether the colab entry point exists.
func (t Toolchain) Installed() bool { return isExecutable(t.ColabPath()) }

func isExecutable(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir() && st.Mode()&0o111 != 0
}

// uvTarget maps GOOS/GOARCH to uv's release target triple.
func uvTarget() (string, error) {
	switch runtime.GOOS + "/" + runtime.GOARCH {
	case "linux/amd64":
		return "x86_64-unknown-linux-musl", nil
	case "linux/arm64":
		return "aarch64-unknown-linux-musl", nil
	case "darwin/amd64":
		return "x86_64-apple-darwin", nil
	case "darwin/arm64":
		return "aarch64-apple-darwin", nil
	}
	return "", fmt.Errorf("unsupported platform %s/%s", runtime.GOOS, runtime.GOARCH)
}

// Install installs uv (if missing or force) and the Colab CLI.
func (t Toolchain) Install(ctx context.Context, force bool, progress Progress) error {
	if progress == nil {
		progress = func(string, int64, int64, string) {}
	}
	if err := os.MkdirAll(t.BinDir(), 0o755); err != nil {
		return err
	}
	if force || !isExecutable(t.UVPath()) {
		if err := t.installUV(ctx, progress); err != nil {
			return fmt.Errorf("install uv: %w", err)
		}
	}
	if err := t.installColab(ctx, progress); err != nil {
		return fmt.Errorf("install Google Colab CLI: %w", err)
	}
	v, err := ColabVersion(ctx, t.ColabPath())
	if err != nil {
		return fmt.Errorf("verify Google Colab CLI: %w", err)
	}
	progress("Installed Google Colab CLI "+v, 1, 1, "")
	return nil
}

func (t Toolchain) installUV(ctx context.Context, progress Progress) error {
	target, err := uvTarget()
	if err != nil {
		return err
	}
	base := fmt.Sprintf("https://github.com/astral-sh/uv/releases/download/%s/uv-%s.tar.gz", UVVersion, target)
	step := "Downloading uv " + UVVersion
	progress(step, 0, 0, base)

	sumText, err := httpGetSmall(ctx, base+".sha256")
	if err != nil {
		return err
	}
	fields := strings.Fields(sumText)
	if len(fields) == 0 || len(fields[0]) != 64 {
		return fmt.Errorf("malformed checksum file for %s", base)
	}
	want := strings.ToLower(fields[0])

	tmp, err := os.CreateTemp(t.Dir, "uv-*.tar.gz")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base, nil)
	if err != nil {
		return err
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", base, resp.Status)
	}
	h := sha256.New()
	pr := &progressReader{r: resp.Body, total: resp.ContentLength, fn: func(done, total int64) { progress(step, done, total, "") }}
	if _, err := io.Copy(io.MultiWriter(tmp, h), pr); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		return fmt.Errorf("uv checksum mismatch: got %s want %s", got, want)
	}
	if _, err := tmp.Seek(0, io.SeekStart); err != nil {
		return err
	}
	return extractUV(tmp, t.BinDir())
}

// extractUV copies the uv and uvx binaries out of the release tarball.
func extractUV(r io.Reader, binDir string) error {
	gz, err := gzip.NewReader(r)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	found := 0
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		name := filepath.Base(hdr.Name)
		if hdr.Typeflag != tar.TypeReg || (name != "uv" && name != "uvx") {
			continue
		}
		dst := filepath.Join(binDir, name)
		tmp := dst + ".tmp"
		f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755)
		if err != nil {
			return err
		}
		if _, err := io.Copy(f, tr); err != nil {
			f.Close()
			return err
		}
		if err := f.Close(); err != nil {
			return err
		}
		if err := os.Rename(tmp, dst); err != nil {
			return err
		}
		found++
	}
	if found == 0 {
		return errors.New("uv binary not found in release archive")
	}
	return nil
}

func (t Toolchain) uvEnv() []string {
	env := os.Environ()
	return append(env,
		"UV_TOOL_DIR="+filepath.Join(t.Dir, "uv-tools"),
		"UV_TOOL_BIN_DIR="+t.BinDir(),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(t.Dir, "python"),
		"UV_CACHE_DIR="+t.CacheDir,
		"UV_PYTHON_PREFERENCE=only-managed",
		"UV_PYTHON_DOWNLOADS=automatic",
		"UV_NO_PROGRESS=1",
		"NO_COLOR=1",
	)
}

func (t Toolchain) installColab(ctx context.Context, progress Progress) error {
	step := "Installing Google Colab CLI"
	progress(step, 0, 0, "")
	args := []string{"tool", "install", "--force", "--python", PythonVersion, ColabPackage, "--with", "keyrings.alt"}
	cmd := exec.CommandContext(ctx, t.UVPath(), args...)
	cmd.Env = t.uvEnv()
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return err
	}
	var tail []string
	sc := bufio.NewScanner(out)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		tail = append(tail, line)
		if len(tail) > 20 {
			tail = tail[1:]
		}
		progress(step, 0, 0, line)
	}
	if err := cmd.Wait(); err != nil {
		return fmt.Errorf("%w: %s", err, strings.Join(tail, "\n"))
	}
	if !isExecutable(t.ColabPath()) {
		return fmt.Errorf("uv finished but %s is missing", t.ColabPath())
	}
	return nil
}

// Uninstall removes the managed toolchain.
func (t Toolchain) Uninstall() error { return os.RemoveAll(t.Dir) }

// ColabVersion runs `colab version`.
func ColabVersion(ctx context.Context, colab string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, colab, "version").CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("%s version: %w: %s", colab, err, strings.TrimSpace(string(out)))
	}
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line != "" && !strings.HasPrefix(line, "[colab]") {
			return strings.TrimSpace(strings.TrimPrefix(line, "Version:")), nil
		}
	}
	return "", fmt.Errorf("%s version printed nothing", colab)
}

var httpClient = &http.Client{Timeout: 10 * time.Minute}

func httpGetSmall(ctx context.Context, url string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", err
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	return string(b), err
}

type progressReader struct {
	r     io.Reader
	done  int64
	total int64
	last  time.Time
	fn    func(done, total int64)
}

func (p *progressReader) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	p.done += int64(n)
	if time.Since(p.last) > 200*time.Millisecond || err != nil {
		p.last = time.Now()
		p.fn(p.done, p.total)
	}
	return n, err
}
