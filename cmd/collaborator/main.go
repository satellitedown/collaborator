// Command collaborator runs Hugging Face models on Google Colab GPUs and
// serves them locally as an OpenAI-compatible API (with OMP integration).
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"sort"
	"strings"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/autostart"
	"github.com/satellitedown/collaborator/internal/daemon"
	"github.com/satellitedown/collaborator/internal/paths"
	"github.com/satellitedown/collaborator/internal/tray"
	"github.com/satellitedown/collaborator/internal/tui"
)

// version is set at build time with -ldflags "-X main.version=v1.2.3".
var version = "dev"

const usage = `collaborator — run Hugging Face models on your Google Colab compute units.

Usage:
  collaborator                       open the terminal app
  collaborator start <model> [--gpu L4] [--detach]
  collaborator stop <model>
  collaborator status [--json]       models, runtimes, compute units
  collaborator models                list the library
  collaborator add <org/repo> [--variant Q4_K_M] [--name N] [--id ID] [--download]
  collaborator rm <model>
  collaborator download <model>      copy a model into your Google Drive library
  collaborator search <query> [--category abliterated] [--all-formats]
  collaborator logs <model> [-n 200]
  collaborator endpoint              local API base URL and key
  collaborator login | logout        Google sign-in for the Colab CLI
  collaborator setup [--force]       install/repair the bundled Colab tools
  collaborator omp sync|status       OMP (oh-my-pi) integration
  collaborator autostart enable|disable|status [--no-tray]
  collaborator tray                  menu bar / system tray icon
  collaborator daemon                run the background service in the foreground
  collaborator shutdown              stop the background service (runtimes keep running)
  collaborator version
`

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "collaborator:", err)
		os.Exit(1)
	}
}

func exe() string {
	p, err := os.Executable()
	if err != nil {
		return os.Args[0]
	}
	return p
}

func connect(ctx context.Context) (*api.Client, error) {
	if err := paths.Ensure(); err != nil {
		return nil, err
	}
	return api.Connect(ctx, paths.Socket(), exe(), paths.DaemonLog())
}

func run(args []string) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	cmd := ""
	if len(args) > 0 {
		cmd, args = args[0], args[1:]
	}
	switch cmd {
	case "":
		c, err := connect(ctx)
		if err != nil {
			return err
		}
		if err := tui.Run(ctx, c, tui.Options{Version: version}); err != nil {
			return err
		}
		return nil
	case "daemon":
		return runDaemon(ctx)
	case "tray":
		if err := paths.Ensure(); err != nil {
			return err
		}
		stop() // the tray installs its own signal handling
		return tray.Run(tray.Options{Socket: paths.Socket(), Exe: exe(), LogPath: paths.DaemonLog(), Version: version})
	case "start":
		return cmdStart(ctx, args)
	case "stop":
		return withModel(ctx, args, "stop", func(c *api.Client, id string) error {
			if err := c.StopModel(ctx, id); err != nil {
				return err
			}
			fmt.Printf("Stopping %s (the Colab runtime is released).\n", id)
			return nil
		})
	case "status":
		return cmdStatus(ctx, args)
	case "models", "ls", "list":
		return cmdModels(ctx)
	case "add":
		return cmdAdd(ctx, args)
	case "rm", "remove":
		return withModel(ctx, args, "rm", func(c *api.Client, id string) error {
			if err := c.RemoveModel(ctx, id); err != nil {
				return err
			}
			fmt.Printf("Removed %s from the library (files in Google Drive are kept).\n", id)
			return nil
		})
	case "download":
		return withModel(ctx, args, "download", func(c *api.Client, id string) error {
			if err := ensureSignedIn(ctx, c); err != nil {
				return err
			}
			if err := c.DownloadModel(ctx, id); err != nil {
				return err
			}
			fmt.Printf("Queued %s for download into Google Drive. Follow it with `collaborator status`.\n", id)
			return nil
		})
	case "search":
		return cmdSearch(ctx, args)
	case "logs":
		return cmdLogs(ctx, args)
	case "endpoint", "env":
		return cmdEndpoint(ctx)
	case "api-key":
		c, err := connect(ctx)
		if err != nil {
			return err
		}
		st, err := c.State(ctx, 0, 0)
		if err != nil {
			return err
		}
		fmt.Println(st.Endpoint.APIKey)
		return nil
	case "login":
		return cmdLogin(ctx)
	case "logout":
		c, err := connect(ctx)
		if err != nil {
			return err
		}
		if err := c.Logout(ctx); err != nil {
			return err
		}
		fmt.Println("Signed out.")
		return nil
	case "setup":
		return cmdSetup(ctx, args)
	case "omp":
		return cmdOMP(ctx, args)
	case "autostart":
		return cmdAutostart(args)
	case "shutdown":
		c := api.NewClient(paths.Socket())
		if err := c.Shutdown(ctx); err != nil {
			if api.IsNotRunning(err) {
				fmt.Println("The background service is not running.")
				return nil
			}
			return err
		}
		fmt.Println("Background service stopped. Colab runtimes keep running; run `collaborator` again to re-attach.")
		return nil
	case "version", "--version", "-v":
		fmt.Printf("collaborator %s (%s/%s)\n", version, runtime.GOOS, runtime.GOARCH)
		return nil
	case "help", "-h", "--help":
		fmt.Print(usage)
		return nil
	}
	fmt.Fprint(os.Stderr, usage)
	return fmt.Errorf("unknown command %q", cmd)
}

func runDaemon(ctx context.Context) error {
	d, err := daemon.New(daemon.Options{Version: version, Socket: paths.Socket()})
	if err != nil {
		return err
	}
	err = d.Run(ctx)
	if err != nil && strings.Contains(err.Error(), "already running") {
		// Autostart managers restart on failure; another instance is fine.
		fmt.Fprintln(os.Stderr, "collaborator:", err)
		return nil
	}
	return err
}

func withModel(ctx context.Context, args []string, name string, f func(*api.Client, string) error) error {
	if len(args) != 1 {
		return fmt.Errorf("usage: collaborator %s <model>", name)
	}
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	return f(c, args[0])
}

func parse(fs *flag.FlagSet, args []string) ([]string, error) {
	// Allow flags after positional arguments.
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		args = fs.Args()
		if len(args) == 0 {
			return pos, nil
		}
		pos = append(pos, args[0])
		args = args[1:]
	}
}

func cmdStart(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("start", flag.ContinueOnError)
	gpu := fs.String("gpu", "", "accelerator: T4, L4, A100, A100-80, H100, G4 or CPU (default: recommended)")
	detach := fs.Bool("detach", false, "return immediately instead of following progress")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return errors.New("usage: collaborator start <model> [--gpu L4] [--detach]")
	}
	id := pos[0]
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	if err := ensureSignedIn(ctx, c); err != nil {
		return err
	}
	if err := c.StartModel(ctx, id, api.StartRequest{GPU: *gpu}); err != nil {
		return err
	}
	if *detach {
		fmt.Printf("Starting %s. Follow it with `collaborator status`.\n", id)
		return nil
	}
	return follow(ctx, c, id)
}

// follow prints progress of a model's serve run until it is ready or ends,
// handling Drive consent prompts in the terminal.
func follow(ctx context.Context, c *api.Client, id string) error {
	var version uint64
	lastLine := ""
	handled := map[string]bool{}
	in := bufio.NewReader(os.Stdin)
	for {
		st, err := c.State(ctx, version, 20*time.Second)
		if err != nil {
			if ctx.Err() != nil {
				fmt.Println("\nStill starting in the background; `collaborator stop " + id + "` cancels it.")
				return nil
			}
			return err
		}
		version = st.Version
		for _, a := range st.Actions {
			if handled[a.ID] {
				continue
			}
			handled[a.ID] = true
			if a.Kind == api.ActionDriveConsent {
				fmt.Printf("\n%s\n%s\n\n  %s\n\nPress Enter after approving (or type n to skip Drive): ", a.Title, a.Message, a.URL)
				openURL(a.URL)
				line, _ := in.ReadString('\n')
				_ = c.ResolveAction(ctx, a.ID, api.ResolveRequest{Cancel: strings.HasPrefix(strings.ToLower(strings.TrimSpace(line)), "n")})
			}
		}
		m := st.Model(id)
		if m == nil {
			return fmt.Errorf("model %s not found", id)
		}
		r := m.Run
		if r == nil {
			continue
		}
		line := fmt.Sprintf("[%s] %s", r.Phase.Label(), r.Message)
		if p := r.Progress; p != nil && p.Total > 0 {
			line += fmt.Sprintf("  %3.0f%%  %s/%s", 100*p.Fraction(), human(p.Done), human(p.Total))
			if p.Rate > 0 {
				line += "  " + human(int64(p.Rate)) + "/s"
			}
		}
		if line != lastLine {
			fmt.Println(line)
			lastLine = line
		}
		switch r.Phase {
		case api.PhaseReady:
			fmt.Printf("\n✔ %s is ready on %s", m.Name, r.GPU)
			if r.Context > 0 {
				fmt.Printf(" (%d-token context)", r.Context)
			}
			fmt.Printf("\n  Base URL:  %s\n  API key:   %s\n  Model id:  %s\n", st.Endpoint.BaseURL, st.Endpoint.APIKey, m.ID)
			if st.OMP.Enabled && st.OMP.Error == "" && st.OMP.Detected {
				fmt.Printf("  OMP:       %s/%s\n", st.OMP.Provider, m.ID)
			}
			return nil
		case api.PhaseFailed:
			return fmt.Errorf("%s failed: %s (see `collaborator logs %s`)", m.Name, r.Error, id)
		case api.PhaseStopped, api.PhaseCanceled:
			return fmt.Errorf("%s stopped: %s", m.Name, r.Message)
		}
	}
}

func openURL(u string) {
	name := "xdg-open"
	if runtime.GOOS == "darwin" {
		name = "open"
	}
	cmd := exec.Command(name, u)
	if cmd.Start() == nil {
		go func() { _ = cmd.Wait() }()
	}
}

func cmdStatus(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	asJSON := fs.Bool("json", false, "print the raw daemon state")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	st, err := c.State(ctx, 0, 0)
	if err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(st)
	}
	acct := st.Auth.State
	if st.Auth.Account != "" {
		acct = st.Auth.Account
	}
	fmt.Printf("Google: %s · Colab tools: %s", acct, st.Setup.State)
	if st.Usage.UpdatedAt.IsZero() {
		fmt.Println()
	} else {
		fmt.Printf(" · %.1f compute units (%.2f/h now)\n", st.Usage.Balance, st.Usage.RatePerHour)
	}
	fmt.Printf("Endpoint: %s", st.Endpoint.BaseURL)
	if st.Endpoint.Error != "" {
		fmt.Printf(" (%s)", st.Endpoint.Error)
	}
	fmt.Println()
	active := st.ActiveRuns()
	if len(active) == 0 {
		fmt.Println("\nNo runtimes running.")
	} else {
		fmt.Println()
		tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
		fmt.Fprintln(tw, "MODEL\tKIND\tGPU\tPHASE\tDETAIL")
		for _, r := range active {
			detail := r.Message
			if p := r.Progress; p != nil && p.Total > 0 {
				detail = fmt.Sprintf("%.0f%% %s", 100*p.Fraction(), detail)
			}
			if r.Phase == api.PhaseReady {
				detail = fmt.Sprintf("%d requests · ctx %d", r.Requests, r.Context)
				if !r.IdleStopAt.IsZero() {
					detail += " · idle stop " + time.Until(r.IdleStopAt).Round(time.Minute).String()
				}
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", r.ModelID, r.Kind, orDash(r.GPU), r.Phase.Label(), detail)
		}
		tw.Flush()
	}
	for _, a := range st.Actions {
		fmt.Printf("\n⚠ %s: %s\n  %s\n", a.Title, a.Message, a.URL)
	}
	return nil
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func cmdModels(ctx context.Context) error {
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	st, err := c.State(ctx, 0, 0)
	if err != nil {
		return err
	}
	if len(st.Models) == 0 {
		fmt.Println("The library is empty. Add one with `collaborator add <org/repo>` or browse in the app.")
		return nil
	}
	tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tNAME\tSIZE\tENGINE\tGPU\tDRIVE\tSTATUS")
	for _, m := range st.Models {
		status := "-"
		if m.Run != nil && m.Run.Active() {
			status = m.Run.Phase.Label()
		}
		gpu := m.GPU
		if gpu == "" {
			gpu = m.Recommended + " (auto)"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", m.ID, m.Name, human(m.SizeBytes), m.Engine, gpu, m.Drive, status)
	}
	return tw.Flush()
}

func cmdAdd(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("add", flag.ContinueOnError)
	variant := fs.String("variant", "", "quantization key (default: recommended)")
	name := fs.String("name", "", "display name")
	id := fs.String("id", "", "served model id")
	gpu := fs.String("gpu", "", "preferred accelerator")
	download := fs.Bool("download", false, "also copy it into Google Drive now")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return errors.New("usage: collaborator add <org/repo or URL> [--variant Q4_K_M] [--name N] [--id ID] [--download]")
	}
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	if *variant == "" {
		d, err := c.Repo(ctx, pos[0], "")
		if err != nil {
			return err
		}
		fmt.Printf("%s — %d variants:\n", d.ID, len(d.Variants))
		for _, v := range d.Variants {
			mark := " "
			if v.Recommended {
				mark = "*"
			}
			var fits []string
			for _, f := range v.Fits {
				if f.Fits {
					fits = append(fits, fmt.Sprintf("%s %dK", f.GPU, f.MaxContext/1024))
				}
			}
			fmt.Printf(" %s %-22s %9s  %s\n", mark, v.Key, human(v.SizeBytes), strings.Join(fits, " · "))
		}
		for _, w := range d.Warnings {
			fmt.Println("  note:", w)
		}
	}
	m, err := c.AddModel(ctx, api.AddModelRequest{Repo: pos[0], Variant: *variant, Name: *name, ID: *id, GPU: *gpu, DownloadNow: *download})
	if err != nil {
		return err
	}
	fmt.Printf("\nAdded %s as %q (%s, %s).\nStart it with: collaborator start %s\n", m.Name, m.ID, m.Quant, human(m.SizeBytes), m.ID)
	return nil
}

func cmdSearch(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	cat := fs.String("category", "", "abliterated, uncensored, coding, reasoning, vision, all")
	all := fs.Bool("all-formats", false, "include non-GGUF repos")
	limit := fs.Int("n", 25, "results")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	res, err := c.Search(ctx, api.SearchRequest{Query: strings.Join(pos, " "), Category: *cat, GGUFOnly: !*all, Limit: *limit})
	if err != nil {
		return err
	}
	tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "REPO\tDOWNLOADS\tLIKES\tUPDATED")
	for _, m := range res {
		lib := ""
		if m.InLibrary {
			lib = " ✓"
		}
		fmt.Fprintf(tw, "%s%s\t%d\t%d\t%s\n", m.ID, lib, m.Downloads, m.Likes, m.LastModified.Format("2006-01-02"))
	}
	return tw.Flush()
}

func cmdLogs(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("logs", flag.ContinueOnError)
	n := fs.Int("n", 200, "lines")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return errors.New("usage: collaborator logs <model> [-n 200]")
	}
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	txt, err := c.Logs(ctx, pos[0], *n)
	if err != nil {
		return err
	}
	fmt.Print(txt)
	return nil
}

func cmdEndpoint(ctx context.Context) error {
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	st, err := c.State(ctx, 0, 0)
	if err != nil {
		return err
	}
	fmt.Printf("OPENAI_BASE_URL=%s\nOPENAI_API_KEY=%s\n", st.Endpoint.BaseURL, st.Endpoint.APIKey)
	var ids []string
	for _, m := range st.Models {
		ids = append(ids, m.ID)
	}
	sort.Strings(ids)
	if len(ids) > 0 {
		fmt.Printf("# model ids: %s\n", strings.Join(ids, ", "))
	}
	if st.OMP.Path != "" {
		fmt.Printf("# OMP provider %q in %s\n", st.OMP.Provider, st.OMP.Path)
	}
	return nil
}

func cmdLogin(ctx context.Context) error {
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	st, err := waitSetup(ctx, c)
	if err != nil {
		return err
	}
	if st.Auth.State == api.AuthSignedIn {
		fmt.Printf("Already signed in%s.\n", map[bool]string{true: " as " + st.Auth.Account, false: ""}[st.Auth.Account != ""])
		return nil
	}
	if err := c.Login(ctx); err != nil {
		return err
	}
	in := bufio.NewReader(os.Stdin)
	version := st.Version
	asked := ""
	for {
		st, err := c.State(ctx, version, 20*time.Second)
		if err != nil {
			return err
		}
		version = st.Version
		switch st.Auth.State {
		case api.AuthSignedIn:
			fmt.Printf("Signed in%s.\n", map[bool]string{true: " as " + st.Auth.Account, false: ""}[st.Auth.Account != ""])
			return nil
		case api.AuthError:
			return errors.New(st.Auth.Error)
		case api.AuthSignedOut:
			if asked != "" {
				return errors.New("sign-in was canceled")
			}
		}
		for _, a := range st.Actions {
			if a.Kind != api.ActionAuthCode || a.ID == asked {
				continue
			}
			asked = a.ID
			fmt.Printf("%s\n\n  %s\n\n%s\nCode: ", a.Title, a.URL, a.Message)
			openURL(a.URL)
			code, _ := in.ReadString('\n')
			if err := c.ResolveAction(ctx, a.ID, api.ResolveRequest{Input: strings.TrimSpace(code)}); err != nil {
				return err
			}
			fmt.Println("Checking…")
		}
	}
}

// ensureSignedIn waits for the toolchain and the daemon's sign-in check (a
// freshly started daemon needs a few seconds) and requires a Google sign-in.
func ensureSignedIn(ctx context.Context, c *api.Client) error {
	st, err := waitSetup(ctx, c)
	if err != nil {
		return err
	}
	switch st.Auth.State {
	case api.AuthSignedIn:
		return nil
	case api.AuthError:
		return fmt.Errorf("Google sign-in check failed: %s", st.Auth.Error)
	}
	return errors.New("not signed in to Google: run `collaborator login` first")
}

// waitSetup waits for the managed toolchain, printing install progress.
func waitSetup(ctx context.Context, c *api.Client) (*api.State, error) {
	var version uint64
	last := ""
	for {
		st, err := c.State(ctx, version, 20*time.Second)
		if err != nil {
			return nil, err
		}
		version = st.Version
		switch st.Setup.State {
		case api.SetupReady:
			if st.Auth.State == api.AuthUnknown {
				continue // auth check still running
			}
			return st, nil
		case api.SetupError:
			return nil, fmt.Errorf("setup failed: %s (retry with `collaborator setup --force`)", st.Setup.Error)
		}
		line := st.Setup.Step
		if p := st.Setup.Progress; p != nil && p.Total > 0 {
			line += fmt.Sprintf(" %.0f%%", 100*p.Fraction())
		}
		if line != "" && line != last {
			fmt.Println(line)
			last = line
		}
	}
}

func cmdSetup(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("setup", flag.ContinueOnError)
	force := fs.Bool("force", false, "reinstall even if present")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	if err := c.Setup(ctx, *force); err != nil {
		return err
	}
	if *force {
		time.Sleep(500 * time.Millisecond)
	}
	st, err := waitSetup(ctx, c)
	if err != nil {
		return err
	}
	fmt.Printf("Google Colab CLI %s ready (%s). Google sign-in: %s\n", st.Setup.ColabVersion, st.Setup.ColabPath, st.Auth.State)
	if st.Auth.State != api.AuthSignedIn {
		fmt.Println("Next: collaborator login")
	}
	return nil
}

func cmdOMP(ctx context.Context, args []string) error {
	sub := "status"
	if len(args) > 0 {
		sub = args[0]
	}
	c, err := connect(ctx)
	if err != nil {
		return err
	}
	if sub == "sync" {
		if err := c.SyncOMP(ctx); err != nil {
			return err
		}
	} else if sub != "status" {
		return errors.New("usage: collaborator omp sync|status")
	}
	st, err := c.State(ctx, 0, 0)
	if err != nil {
		return err
	}
	o := st.OMP
	switch {
	case !o.Enabled:
		fmt.Println("OMP integration is off (turn it on in Settings).")
	case o.Error != "":
		fmt.Println("OMP:", o.Error)
	default:
		fmt.Printf("OMP provider %q in %s\n", o.Provider, o.Path)
		for _, r := range o.ModelRefs {
			fmt.Println("  " + r)
		}
		fmt.Println("Pick one in OMP with /model, or: omp --model " + firstOr(o.ModelRefs, o.Provider+"/<model>"))
	}
	return nil
}

func firstOr(ss []string, def string) string {
	if len(ss) > 0 {
		return ss[0]
	}
	return def
}

func cmdAutostart(args []string) error {
	fs := flag.NewFlagSet("autostart", flag.ContinueOnError)
	noTray := fs.Bool("no-tray", false, "start only the background service at login")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	sub := "status"
	if len(pos) > 0 {
		sub = pos[0]
	}
	switch sub {
	case "enable", "on":
		if err := autostart.Enable(exe(), !*noTray); err != nil {
			return err
		}
	case "disable", "off":
		if err := autostart.Disable(); err != nil {
			return err
		}
	case "status":
	default:
		return errors.New("usage: collaborator autostart enable|disable|status [--no-tray]")
	}
	st, err := autostart.Get()
	if err != nil {
		return err
	}
	fmt.Printf("Autostart: service %s, tray %s", onOff(st.Daemon), onOff(st.Tray))
	if st.Method != "" {
		fmt.Printf(" (%s)", st.Method)
	}
	fmt.Println()
	if st.Detail != "" {
		fmt.Println(st.Detail)
	}
	return nil
}

func onOff(b bool) string {
	if b {
		return "on"
	}
	return "off"
}

func human(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "KMGTPE"[exp])
}
