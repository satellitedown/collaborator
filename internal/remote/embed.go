package remote

import _ "embed"

// AgentSource is the VM-side runtime agent (docs/agent-protocol.md).
//
//go:embed agent.py
var AgentSource []byte

// AgentVersion is the protocol version reported by the embedded agent.
const AgentVersion = "1"
