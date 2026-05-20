// Calibrate is a separate binary that, given a YAML list of (hf_id, gpus,
// vllm_args) jobs, would launch real vLLM servers, scrape the startup-time
// memory log lines, run a short benchmark, and emit an updated
// constants.json plus a calibration report.
//
// v1 ships only the CLI skeleton: actually running vLLM requires a host
// with GPUs attached, which is out of scope for the planner build itself.
// The calibration loop is documented in §9 of SPEC.md.
package main

import (
	"flag"
	"fmt"
	"log/slog"
	"os"
)

func main() {
	jobsPath := flag.String("jobs", "", "path to calibration jobs YAML (required)")
	out := flag.String("out", "constants.json", "path to write updated constants.json")
	flag.Parse()
	logger := slog.New(slog.NewJSONHandler(os.Stdout, nil))

	if *jobsPath == "" {
		flag.Usage()
		os.Exit(2)
	}
	logger.Info("calibrate skeleton invoked",
		"jobs", *jobsPath,
		"out", *out,
	)
	fmt.Fprintln(os.Stderr, "calibrate: not implemented in v1; see SPEC.md §9.2 for design")
	os.Exit(1)
}
