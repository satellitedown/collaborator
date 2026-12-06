package daemon

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/colab"
	"github.com/satellitedown/collaborator/internal/remote"
)

// libraryWorker copies models into the Google Drive library, one at a time,
// on a shared CPU runtime that is released when the queue has been empty for
// a couple of minutes.
type libraryWorker struct {
	d        *Daemon
	wake     chan struct{}
	rt       *runtimeConn
	lastUsed time.Time
}

func (w *libraryWorker) poke() {
	select {
	case w.wake <- struct{}{}:
	default:
	}
}

// queueDownload adds a Drive download run for a model.
func (d *Daemon) queueDownload(modelID string) (*run, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.setup.State != api.SetupReady {
		return nil, errConflict("the Colab tools are still being installed")
	}
	if d.auth.State != api.AuthSignedIn {
		return nil, errConflict("sign in to Google first")
	}
	if d.settings.Colab.Storage != api.StorageDrive {
		return nil, errConflict("Google Drive storage is turned off in Settings")
	}
	m := d.modelLocked(modelID)
	if m == nil {
		return nil, errNotFound("model")
	}
	for _, r := range d.runs {
		if r.pub.Kind == api.RunDownload && r.pub.ModelID == modelID && r.pub.Active() {
			return nil, errConflict(m.Name + " is already being downloaded")
		}
	}
	ctx, cancel := context.WithCancel(d.ctx)
	r := &run{model: *m, gpuID: "CPU", candidates: []string{"CPU"}, ctx: ctx, cancel: cancel, done: make(chan struct{})}
	r.pub = api.Run{
		ID: "dl-" + randHex(4), Kind: api.RunDownload, ModelID: m.ID, GPU: "CPU",
		Phase: api.PhaseQueued, Message: "Waiting for the library runtime", CreatedAt: time.Now(),
	}
	d.runs = append(d.runs, r)
	d.trimRunsLocked()
	d.savePersistedLocked()
	d.changedLocked()
	d.lib.poke()
	return r, nil
}

// cancelRun cancels a serve or download run.
func (d *Daemon) cancelRun(r *run) {
	d.mu.Lock()
	if r.pub.Kind == api.RunDownload && r.pub.Phase == api.PhaseQueued && !r.claimed {
		// Not picked up by the worker yet: finish it here, atomically with
		// respect to libraryWorker.next.
		r.claimed = true
		r.stopReason = "user"
		r.cancel()
		now := time.Now()
		r.pub.Phase, r.pub.Message, r.pub.EndedAt = api.PhaseCanceled, "Canceled", now
		r.pub.Steps = append(r.pub.Steps, api.Step{Phase: api.PhaseCanceled, Started: now, Ended: now})
		d.savePersistedLocked()
		d.changedLocked()
		d.mu.Unlock()
		close(r.done)
		return
	}
	d.mu.Unlock()
	d.stopRun(r, "user")
}

// next claims the oldest queued download run.
func (w *libraryWorker) next() *run {
	d := w.d
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, r := range d.runs {
		if r.pub.Kind == api.RunDownload && r.pub.Phase == api.PhaseQueued && !r.claimed && r.ctx.Err() == nil {
			r.claimed = true
			return r
		}
	}
	return nil
}

func (w *libraryWorker) loop() {
	for {
		r := w.next()
		if r == nil {
			if w.rt != nil && time.Since(w.lastUsed) > 2*time.Minute {
				w.release("library downloads finished")
			}
			select {
			case <-w.d.ctx.Done():
				// Downloads are not resumed across restarts, so do not leave
				// the CPU runtime behind.
				w.release("collaborator is shutting down")
				return
			case <-w.wake:
			case <-time.After(15 * time.Second):
			}
			continue
		}
		w.process(r)
		w.lastUsed = time.Now()
	}
}

func (w *libraryWorker) process(r *run) {
	d := w.d
	defer close(r.done)
	runtimeErr, err := w.ensureRuntime(r)
	if err == nil {
		err = w.fetch(r)
	}
	d.mu.Lock()
	reason := r.stopReason
	d.mu.Unlock()
	switch {
	case err == nil:
		d.mu.Lock()
		d.persist.Drive[r.model.ID] = driveObs{State: api.DrivePresent, CheckedAt: time.Now()}
		d.mu.Unlock()
		d.setPhase(r, api.PhaseDone, "Saved to Google Drive")
		d.event("info", r.pub.ModelID, "%s is in your Google Drive library", r.model.Name)
	case reason != "" || errors.Is(err, context.Canceled):
		d.setPhase(r, api.PhaseCanceled, "Canceled")
		if r.rt != nil && !r.rt.allocated {
			w.rt = nil
		}
	default:
		d.mu.Lock()
		r.pub.Error = err.Error()
		d.mu.Unlock()
		d.setPhase(r, api.PhaseFailed, err.Error())
		d.event("error", r.pub.ModelID, "Download of %s failed: %v", r.model.Name, err)
		if runtimeErr {
			w.release("runtime problem")
		}
	}
	if w.rt != nil && w.d.ctx.Err() == nil && w.next() == nil {
		w.lastUsed = time.Now()
	}
}

// ensureRuntime makes the shared CPU runtime ready (agent + Drive + hold).
// The bool reports whether a failure concerns the runtime itself.
func (w *libraryWorker) ensureRuntime(r *run) (bool, error) {
	d := w.d
	ctx := r.ctx
	cli := d.cliFor(r.pub.ModelID)
	if w.rt != nil {
		w.rt.mu.Lock()
		agent := w.rt.agent
		w.rt.mu.Unlock()
		if agent != nil {
			st, err := agent.Heartbeat(ctx, d.orphanSeconds())
			if err == nil && st.Drive.Mounted {
				r.rt = w.rt
				d.mu.Lock()
				r.pub.Session = w.rt.session
				d.mu.Unlock()
				return false, nil
			}
		}
		w.release("library runtime unhealthy")
	}
	rt := &runtimeConn{session: sessionPrefix + "library-" + randHex(2), gpuID: "CPU"}
	w.rt, r.rt = rt, rt
	d.mu.Lock()
	r.pub.Session = rt.session
	d.mu.Unlock()
	if err := d.allocate(ctx, r, cli); err != nil {
		if !rt.allocated {
			w.rt = nil
		}
		return true, err
	}
	st, err := d.attach(ctx, r, cli)
	if err != nil {
		return true, err
	}
	if !st.Drive.Mounted {
		if _, err := d.ensureDrive(ctx, r, cli, true); err != nil {
			return true, err
		}
	}
	d.scanDrive(ctx, rt)
	d.ensureHold(ctx, r, cli, st)
	return false, nil
}

// fetch runs the agent's Drive fetch task with live progress.
func (w *libraryWorker) fetch(r *run) error {
	d := w.d
	ctx := r.ctx
	d.mu.Lock()
	folder, token := d.settings.Colab.DriveFolder, d.settings.HF.Token
	present := d.persist.Drive[r.model.ID].State == api.DrivePresent
	d.mu.Unlock()
	if present {
		d.setMsg(r, "Checking the copy in Google Drive", nil)
	}
	m := r.model
	req := remote.FetchRequest{
		TaskID: "dl-" + randHex(4), ModelID: m.ID, Repo: m.Repo, Revision: m.Revision,
		HFToken: token, DriveDir: driveModelDir(folder, m.ID),
		Meta: map[string]any{"name": m.Name, "format": m.Format, "quant": m.Quant, "model_file": m.ModelFile},
	}
	for _, f := range m.AllFiles() {
		fs := remote.FileSpec{Path: f.Path, Size: f.Size}
		if f.SHA256 != "" {
			sum := f.SHA256
			fs.SHA256 = &sum
		}
		req.Files = append(req.Files, fs)
	}
	r.taskID = req.TaskID
	w.rt.mu.Lock()
	agent := w.rt.agent
	w.rt.mu.Unlock()
	d.setPhase(r, api.PhaseFetching, "Downloading from Hugging Face")
	if err := agent.Fetch(ctx, req); err != nil {
		return err
	}
	lastPhase := ""
	for {
		select {
		case <-ctx.Done():
			cctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			_ = agent.Cancel(cctx, req.TaskID)
			cancel()
			return ctx.Err()
		case <-time.After(time.Second):
		}
		st, err := agent.Heartbeat(ctx, d.orphanSeconds())
		if err != nil {
			if ctx.Err() != nil {
				continue
			}
			if errors.Is(err, colab.ErrSessionGone) {
				return err
			}
			d.setMsg(r, "Lost contact with the runtime; reconnecting…", nil)
			continue
		}
		t := st.Task(req.TaskID)
		if t == nil {
			return errors.New("the runtime agent lost the download task")
		}
		if t.Phase != lastPhase {
			lastPhase = t.Phase
			switch t.Phase {
			case "copy_to_drive":
				d.setPhase(r, api.PhaseSaving, "Copying into Google Drive")
			case "download_direct":
				d.setPhase(r, api.PhaseFetching, "Downloading straight into Google Drive")
			}
		}
		var prog *api.Progress
		if t.Progress != nil {
			prog = &api.Progress{Label: t.Message, Done: t.Progress.Done, Total: t.Progress.Total, Rate: t.Progress.Rate, Unit: "bytes"}
		}
		msg := t.Message
		if msg == "" {
			msg = r.pub.Message
		}
		d.setMsg(r, msg, prog)
		switch t.State {
		case "done":
			return nil
		case "failed":
			return fmt.Errorf("%s", firstNonEmpty(t.Error, "download failed"))
		case "canceled":
			return context.Canceled
		}
	}
}

// release stops the shared library runtime.
func (w *libraryWorker) release(why string) {
	rt := w.rt
	w.rt = nil
	if rt == nil {
		return
	}
	rt.close()
	if !rt.allocated {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	if err := w.d.cli().Stop(ctx, rt.session); err != nil {
		w.d.event("warn", "", "Could not stop library runtime %s: %v", rt.session, err)
		return
	}
	w.d.log.Info("released library runtime", "session", rt.session, "why", why)
	w.d.refreshUsage()
}
