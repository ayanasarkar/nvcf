// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package telemetry

import "testing"

func TestAutoReleaseMetricsPreset(t *testing.T) {
	m, err := NewMemory("fake")
	if err != nil {
		t.Fatal(err)
	}
	for _, status := range []string{"failed", "not_found"} {
		got, ok := m.Value(JobsAutoReleased, Labels{"status": status})
		if !ok || got != 0 {
			t.Errorf("release %s = %v, present %v; want preset zero", status, got, ok)
		}
	}
	if got, ok := m.Value(JobsStrandedNeedsOperator, nil); !ok || got != 0 {
		t.Errorf("needs operator = %v, present %v; want preset zero", got, ok)
	}
}
