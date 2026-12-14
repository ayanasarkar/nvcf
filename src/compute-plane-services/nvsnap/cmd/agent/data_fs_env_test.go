/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/

package main

import "testing"

// The chart passes the data filesystem guard's settings as env (an older
// image ignores env it does not know, where it would exit on an unknown
// flag); the flags default from it.
func TestDataFSEnvDefaults(t *testing.T) {
	t.Setenv("NVSNAP_IMAGE_STORAGE_DIR", "")
	t.Setenv("NVSNAP_KUBELET_ROOT_DIR", "")
	t.Setenv("NVSNAP_ALLOW_DATA_ON_IMAGE_FS", "")
	if d := dataFSEnvDefaults(); d.imageStorage != "/var/lib/containerd" || d.kubeletRoot != "/var/lib/kubelet" || d.allow {
		t.Errorf("unset: %+v", d)
	}
	t.Setenv("NVSNAP_IMAGE_STORAGE_DIR", "/var/lib/containers/storage")
	t.Setenv("NVSNAP_KUBELET_ROOT_DIR", "/data/kubelet")
	t.Setenv("NVSNAP_ALLOW_DATA_ON_IMAGE_FS", "true")
	if d := dataFSEnvDefaults(); d.imageStorage != "/var/lib/containers/storage" || d.kubeletRoot != "/data/kubelet" || !d.allow {
		t.Errorf("set: %+v", d)
	}
	// The chart renders the bool as "false"; anything but "true" is off.
	for _, v := range []string{"false", "1", "yes", "TRUE "} {
		t.Setenv("NVSNAP_ALLOW_DATA_ON_IMAGE_FS", v)
		if dataFSEnvDefaults().allow {
			t.Errorf("NVSNAP_ALLOW_DATA_ON_IMAGE_FS=%q turned the escape hatch on", v)
		}
	}
}
