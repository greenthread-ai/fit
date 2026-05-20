package estimator

// Topology is the parallelism shape under evaluation.
type Topology struct {
	TP            int // tensor parallel
	PP            int // pipeline parallel
	EP            int // expert parallel (MoE only; 1 otherwise)
	DP            int // data-parallel replicas
	TPWithinExpert int // For MoE EP modes: how TP applies *within* each expert. Default 1 unless TP-only.
}

// GPUsPerReplica is the number of GPUs needed for one DP replica.
func (t Topology) GPUsPerReplica() int {
	exp := t.EP
	if exp == 0 {
		exp = 1
	}
	tpw := t.TPWithinExpert
	if tpw == 0 {
		tpw = 1
	}
	if t.EP > 1 {
		return t.TP * t.PP * exp / tpw // EP shares ranks with attention TP if tpw < TP
	}
	return t.TP * t.PP
}

// TotalGPUs is GPUsPerReplica * DP.
func (t Topology) TotalGPUs() int {
	dp := t.DP
	if dp == 0 {
		dp = 1
	}
	return t.GPUsPerReplica() * dp
}
