// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package reval

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"helm.sh/helm/v3/pkg/chart"
	"helm.sh/helm/v3/pkg/chartutil"
	"helm.sh/helm/v3/pkg/engine"
)

// ReVal renders charts it does not control. A template that calls
// .Files.Lines on a zero-length file must render, not panic the service.
func TestHelmFilesLinesOnEmptyFileDoesNotPanic(t *testing.T) {
	ch := &chart.Chart{
		Metadata: &chart.Metadata{APIVersion: chart.APIVersionV2, Name: "empty-file", Version: "0.1.0"},
		Templates: []*chart.File{{
			Name: "templates/lines.yaml",
			Data: []byte(`lines: {{ len (.Files.Lines "files/empty.txt") }}`),
		}},
		Files: []*chart.File{{Name: "files/empty.txt", Data: []byte{}}},
	}
	vals, err := chartutil.ToRenderValues(ch, map[string]interface{}{},
		chartutil.ReleaseOptions{Name: "r", Namespace: "ns"}, nil)
	require.NoError(t, err)

	var out map[string]string
	require.NotPanics(t, func() { out, err = engine.Render(ch, vals) })
	require.NoError(t, err)
	assert.Equal(t, "lines: 0", out["empty-file/templates/lines.yaml"])
}
