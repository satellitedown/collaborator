package autostart

import (
	"encoding/xml"
	"strings"
	"testing"
)

func TestSystemdArg(t *testing.T) {
	for in, want := range map[string]string{
		"/usr/bin/collaborator":        "/usr/bin/collaborator",
		"/opt/My Apps/collaborator":    `"/opt/My Apps/collaborator"`,
		"/home/a/100%/collaborator":    "/home/a/100%%/collaborator",
		"/home/$USER/collaborator":     "/home/$$USER/collaborator",
		`/odd "dir"/collaborator`:      `"/odd \"dir\"/collaborator"`,
		`/back\slash dir/collaborator`: `"/back\\slash dir/collaborator"`,
	} {
		if got := systemdArg(in); got != want {
			t.Errorf("systemdArg(%q) = %s, want %s", in, got, want)
		}
	}
}

func TestDesktopExecArg(t *testing.T) {
	for in, want := range map[string]string{
		"/usr/bin/collaborator":     "/usr/bin/collaborator",
		"/opt/My Apps/collaborator": `"/opt/My Apps/collaborator"`,
		// $ is escaped for the Exec quoting rules, then the backslash is
		// escaped again for the string value type.
		"/home/$x/collaborator": `"/home/\\$x/collaborator"`,
		"/a/100%/collaborator":  "/a/100%%/collaborator",
	} {
		if got := desktopExecArg(in); got != want {
			t.Errorf("desktopExecArg(%q) = %s, want %s", in, got, want)
		}
	}
}

func unitKeys(unit string) map[string][]string {
	keys := map[string][]string{}
	section := ""
	for _, line := range strings.Split(unit, "\n") {
		if strings.HasPrefix(line, "[") {
			section = strings.Trim(line, "[]")
			continue
		}
		if k, v, ok := strings.Cut(line, "="); ok {
			keys[section+"."+k] = append(keys[section+"."+k], v)
		}
	}
	return keys
}

func TestSystemdUnits(t *testing.T) {
	d := unitKeys(systemdDaemonUnit("/opt/My Apps/collaborator"))
	for k, want := range map[string]string{
		"Service.ExecStart": `"/opt/My Apps/collaborator" daemon`,
		"Service.Restart":   "on-failure",
		"Install.WantedBy":  "default.target",
	} {
		if got := strings.Join(d[k], ","); got != want {
			t.Errorf("daemon unit %s = %q, want %q", k, got, want)
		}
	}

	tr := unitKeys(systemdTrayUnit("/usr/bin/collaborator"))
	for k, want := range map[string]string{
		"Service.ExecStart": "/usr/bin/collaborator tray",
		"Unit.PartOf":       "graphical-session.target",
		"Install.WantedBy":  "graphical-session.target",
		"Unit.Wants":        daemonUnit,
	} {
		if got := strings.Join(tr[k], ","); got != want {
			t.Errorf("tray unit %s = %q, want %q", k, got, want)
		}
	}
	if after := strings.Join(tr["Unit.After"], " "); !strings.Contains(after, "graphical-session.target") {
		t.Errorf("tray unit After = %q, missing graphical-session.target", after)
	}
}

func TestDesktopEntries(t *testing.T) {
	e := unitKeys(trayDesktopEntry("/opt/My Apps/collaborator"))
	if got := e["Desktop Entry.Exec"]; len(got) != 1 || got[0] != `"/opt/My Apps/collaborator" tray` {
		t.Fatalf("tray Exec = %q", got)
	}
	if got := e["Desktop Entry.Type"]; len(got) != 1 || got[0] != "Application" {
		t.Fatalf("Type = %q", got)
	}
	if got := unitKeys(daemonDesktopEntry("/usr/bin/collaborator"))["Desktop Entry.Exec"]; len(got) != 1 || got[0] != "/usr/bin/collaborator daemon" {
		t.Fatalf("daemon Exec = %q", got)
	}
}

// plist mirrors the subset of the property-list grammar the agents use, so
// the generated XML is parsed rather than string-matched.
type plistValue struct {
	XMLName xml.Name
	Text    string       `xml:",chardata"`
	Items   []plistValue `xml:",any"`
}

func plistDict(t *testing.T, doc string) map[string]plistValue {
	t.Helper()
	var root struct {
		Dict plistValue `xml:"dict"`
	}
	if err := xml.Unmarshal([]byte(doc), &root); err != nil {
		t.Fatalf("plist is not well-formed XML: %v\n%s", err, doc)
	}
	return dictOf(t, root.Dict)
}

func dictOf(t *testing.T, d plistValue) map[string]plistValue {
	t.Helper()
	out := map[string]plistValue{}
	for i := 0; i+1 < len(d.Items); i += 2 {
		if d.Items[i].XMLName.Local != "key" {
			t.Fatalf("expected <key>, got <%s>", d.Items[i].XMLName.Local)
		}
		out[d.Items[i].Text] = d.Items[i+1]
	}
	return out
}

func TestLaunchdPlists(t *testing.T) {
	exe := "/Applications/R&D <tools>/collaborator"
	d := plistDict(t, launchdPlist(daemonLabel, []string{exe, "daemon"}, "/Users/a/Library/Logs/collaborator/daemon.log", false))
	if d["Label"].Text != daemonLabel {
		t.Errorf("Label = %q", d["Label"].Text)
	}
	args := d["ProgramArguments"].Items
	if len(args) != 2 || args[0].Text != exe || args[1].Text != "daemon" {
		t.Errorf("ProgramArguments = %+v", args)
	}
	if d["RunAtLoad"].XMLName.Local != "true" {
		t.Errorf("RunAtLoad = <%s>", d["RunAtLoad"].XMLName.Local)
	}
	if ka := dictOf(t, d["KeepAlive"]); ka["SuccessfulExit"].XMLName.Local != "false" {
		t.Errorf("KeepAlive.SuccessfulExit = <%s>", ka["SuccessfulExit"].XMLName.Local)
	}
	if d["StandardErrorPath"].Text != "/Users/a/Library/Logs/collaborator/daemon.log" {
		t.Errorf("StandardErrorPath = %q", d["StandardErrorPath"].Text)
	}
	if _, ok := d["LimitLoadToSessionType"]; ok {
		t.Error("daemon agent must load outside GUI sessions too")
	}

	tr := plistDict(t, launchdPlist(trayLabel, []string{exe, "tray"}, "/tmp/tray.log", true))
	if tr["LimitLoadToSessionType"].Text != "Aqua" {
		t.Errorf("tray LimitLoadToSessionType = %q", tr["LimitLoadToSessionType"].Text)
	}
}
