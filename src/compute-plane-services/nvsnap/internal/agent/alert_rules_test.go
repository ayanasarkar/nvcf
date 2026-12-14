// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"os"
	"regexp"
	"strings"
	"testing"

	"sigs.k8s.io/yaml"
)

const (
	alertRulesTestFile = "../../deploy/helm/nvsnap/files/prometheus-rules.test.yaml"
	runbookFile        = "../../docs/operate/RUNBOOK.md"
)

// alertRulesFiles are the rule files the chart renders: the alerts, and
// the health alerts (PrometheusRule nvsnap-health).
var alertRulesFiles = []string{
	"../../deploy/helm/nvsnap/files/prometheus-rules.yaml",
	"../../deploy/helm/nvsnap/files/prometheus-rules-health.yaml",
}

// healthAlertSRE is the placeholder the health alerts carry until NVCF SRE
// sets their severity.
const healthAlertSRE = "<SRE: severity>"

// TestAlertRulesAreTestedAndDocumented: every alert has promtool cases
// (files/test-rules.sh runs them; they need promtool or docker, which this
// test does not), a runbook section its runbook_url names, and every
// runbook alert section is an alert. The rule file is what the chart
// renders, so a renamed or added alert without its runbook or tests fails
// here, in the build.
func TestAlertRulesAreTestedAndDocumented(t *testing.T) {
	type ruleFile struct {
		Groups []struct {
			Rules []struct {
				Alert       string            `json:"alert"`
				Expr        string            `json:"expr"`
				Labels      map[string]string `json:"labels"`
				Annotations map[string]string `json:"annotations"`
			} `json:"rules"`
		} `json:"groups"`
	}
	files := map[string]ruleFile{}
	for _, f := range alertRulesFiles {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var rules ruleFile
		if err := yaml.Unmarshal(raw, &rules); err != nil {
			t.Fatalf("parse %s: %v", f, err)
		}
		files[f] = rules
	}
	tests, err := os.ReadFile(alertRulesTestFile)
	if err != nil {
		t.Fatal(err)
	}
	runbook, err := os.ReadFile(runbookFile)
	if err != nil {
		t.Fatal(err)
	}
	sections := map[string]bool{}
	for _, m := range regexp.MustCompile(`(?m)^## (Nvsnap\w+)$`).FindAllStringSubmatch(string(runbook), -1) {
		sections[m[1]] = true
	}
	alerts := map[string]bool{}
	for f, rules := range files {
		n := 0
		for _, g := range rules.Groups {
			for _, r := range g.Rules {
				if r.Alert != "" {
					n++
				}
			}
		}
		if n == 0 {
			t.Errorf("%s has no alerts", f)
		}
		if !strings.Contains(string(tests), "- "+strings.TrimPrefix(f, "../../deploy/helm/nvsnap/files/")+"\n") {
			t.Errorf("%s is not among the rule_files of %s", f, alertRulesTestFile)
		}
		health := strings.HasSuffix(f, "-health.yaml")
		for _, g := range rules.Groups {
			for _, r := range g.Rules {
				if r.Alert == "" {
					continue
				}
				// Severity and routing of the health alerts are NVCF
				// SRE's: a placeholder until they set it.
				if health && r.Labels["severity"] != healthAlertSRE {
					t.Errorf("%s: severity %q, want the placeholder %q until SRE sets it", r.Alert, r.Labels["severity"], healthAlertSRE)
				}
				checkAlertRule(t, r.Alert, r.Labels, r.Annotations, string(tests), sections, alerts)
			}
		}
	}
	for s := range sections {
		if !alerts[s] {
			t.Errorf("%s has a section for %s, which is no alert", runbookFile, s)
		}
	}
}

// checkAlertRule checks one alert: its labels, a promtool case, a
// runbook section its runbook_url names, a summary and a description.
func checkAlertRule(t *testing.T, alert string, labels, annotations map[string]string, tests string, sections, alerts map[string]bool) {
	t.Helper()
	alerts[alert] = true
	if labels["severity"] == "" || labels["service"] != "nvsnap" {
		t.Errorf("%s: labels %v, want a severity and service nvsnap", alert, labels)
	}
	if !strings.Contains(tests, "alertname: "+alert+"\n") {
		t.Errorf("%s has no promtool case in %s", alert, alertRulesTestFile)
	}
	if !sections[alert] {
		t.Errorf("%s has no section in %s", alert, runbookFile)
	}
	if want := "/docs/operate/RUNBOOK.md#" + strings.ToLower(alert); !strings.HasSuffix(annotations["runbook_url"], want) {
		t.Errorf("%s: runbook_url %q, want it to end %q", alert, annotations["runbook_url"], want)
	}
	if annotations["summary"] == "" || annotations["description"] == "" {
		t.Errorf("%s has no summary or description", alert)
	}
}

// TestAgentRBACCoversTheInventoryLease: the inventory's Lease calls go
// through client-go's resourcelock, which TestAgentRBACCoversItsClientCalls
// cannot see.
func TestAgentRBACCoversTheInventoryLease(t *testing.T) {
	allowed := agentRules(t)[[2]string{"coordination.k8s.io", "leases"}]
	for _, v := range []string{"get", "create", "update"} {
		if !allowed[v] {
			t.Errorf("the agent's ClusterRole does not allow %s on leases; the capture inventory cannot lead", v)
		}
	}
}
