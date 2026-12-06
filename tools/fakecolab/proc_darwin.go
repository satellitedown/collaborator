package main

import (
	"errors"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
)

// vmProcesses lists processes whose environment has COLLAB_ROOT=content.
// macOS has no /proc; `ps -E` appends each process's environment to its
// command line.
func vmProcesses(content string) []int {
	out, err := exec.Command("ps", "-axww", "-E", "-o", "pid=,command=").Output()
	if err != nil {
		return nil
	}
	needle := " COLLAB_ROOT=" + content
	self := os.Getpid()
	var pids []int
	for line := range strings.SplitSeq(string(out), "\n") {
		pidField, rest, ok := strings.Cut(strings.TrimSpace(line), " ")
		if !ok {
			continue
		}
		pid, err := strconv.Atoi(pidField)
		if err != nil || pid == self {
			continue
		}
		rest = " " + rest
		for i := strings.Index(rest, needle); i >= 0; {
			end := i + len(needle)
			if end == len(rest) || rest[end] == ' ' {
				pids = append(pids, pid)
				break
			}
			j := strings.Index(rest[end:], needle)
			if j < 0 {
				break
			}
			i = end + j
		}
	}
	return pids
}

// processAlive reports whether pid exists and is not a zombie.
func processAlive(pid int) bool {
	if err := syscall.Kill(pid, 0); err != nil && !errors.Is(err, syscall.EPERM) {
		return false
	}
	out, err := exec.Command("ps", "-o", "stat=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return false
	}
	s := strings.TrimSpace(string(out))
	return s != "" && s[0] != 'Z'
}
