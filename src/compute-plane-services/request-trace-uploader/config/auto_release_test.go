// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package config

import (
	"strings"
	"testing"
	"time"
)

func TestAutoReleaseSettings(t *testing.T) {
	for _, tc := range []struct {
		name, count, wait string
		wantCount         int
		wantWait          time.Duration
	}{
		{"defaults", "", "", 3, time.Hour},
		{"off", "0", "1m", 0, time.Minute},
		{"maximum", "10", "24h", 10, 24 * time.Hour},
		{"trimmed", " 2 ", " 90m ", 2, 90 * time.Minute},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := requiredEnv(map[string]string{EnvStrandedAutoReleases: tc.count, EnvStrandedAutoReleaseWait: tc.wait})
			cfg, err := LoadStrict(mapLookup(env), []string{EnvStrandedAutoReleases + "=" + tc.count, EnvStrandedAutoReleaseWait + "=" + tc.wait})
			if err != nil {
				t.Fatal(err)
			}
			if cfg.StrandedAutoReleases == nil || *cfg.StrandedAutoReleases != tc.wantCount || cfg.StrandedAutoReleaseWait != tc.wantWait {
				t.Fatalf("auto releases = %v, wait = %v; want %d, %v", cfg.StrandedAutoReleases, cfg.StrandedAutoReleaseWait, tc.wantCount, tc.wantWait)
			}
		})
	}
}

func TestAutoReleaseSettingsRejectBadValues(t *testing.T) {
	for name, values := range map[string][]string{
		EnvStrandedAutoReleases:    {"-1", "11", "1.5", "three"},
		EnvStrandedAutoReleaseWait: {"0s", "59s", "24h1s", "3600", "-1h", "forever"},
	} {
		for _, value := range values {
			t.Run(name+"/"+value, func(t *testing.T) {
				_, _, err := Load(mapLookup(requiredEnv(map[string]string{name: value})))
				if err == nil || !strings.Contains(err.Error(), name) {
					t.Fatalf("error = %v, want rejection naming %s", err, name)
				}
			})
		}
	}
}
