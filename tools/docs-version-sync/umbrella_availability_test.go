// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

const availabilityTestKey = "customer-secret-key"

// fakeCustomerCatalog serves nvcr.io, the NGC Helm repository and the NGC
// resource API from one local server. Every path it does not know fails the
// test, so a check that requests the wrong URL cannot pass.
type fakeCustomerCatalog struct {
	t      *testing.T
	mu     sync.Mutex
	grants map[string]bool
	// responses maps a request path to the statuses it returns in order; the
	// last status repeats. A 200 serves body when one is set.
	responses map[string][]int
	bodies    map[string]string
	requests  map[string]int
	badKey    bool
	// grantOther grants pull on another repository instead of the one asked.
	grantOther map[string]bool
	// rawToken replaces the token for a repository, to serve malformed tokens.
	rawToken map[string]string
}

func newFakeCustomerCatalog(t *testing.T) *fakeCustomerCatalog {
	return &fakeCustomerCatalog{
		t: t, grants: map[string]bool{}, responses: map[string][]int{},
		bodies: map[string]string{}, requests: map[string]int{},
		grantOther: map[string]bool{}, rawToken: map[string]string{},
	}
}

func fakeRegistryToken(claims any) string {
	payload, _ := json.Marshal(claims)
	return "header." + base64.RawURLEncoding.EncodeToString(payload) + ".signature"
}

func (fake *fakeCustomerCatalog) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	fake.mu.Lock()
	defer fake.mu.Unlock()
	if r.Method != http.MethodGet {
		fake.t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	fake.requests[r.URL.Path]++
	if statuses := fake.responses["/proxy_auth"]; r.URL.Path == "/proxy_auth" && len(statuses) > 0 {
		if len(statuses) > 1 {
			fake.responses["/proxy_auth"] = statuses[1:]
		}
		if statuses[0] != http.StatusOK {
			w.WriteHeader(statuses[0])
			return
		}
	}
	if r.URL.Path == "/proxy_auth" {
		user, key, ok := r.BasicAuth()
		if !ok || user != "$oauthtoken" || key != availabilityTestKey || fake.badKey {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		repository := strings.TrimSuffix(strings.TrimPrefix(r.URL.Query().Get("scope"), "repository:"), ":pull")
		access := []any{}
		if fake.grants[repository] {
			access = append(access, map[string]any{"type": "repository", "name": repository, "actions": []string{"pull"}})
		}
		if fake.grantOther[repository] {
			access = append(access, map[string]any{"type": "repository", "name": "nvidia/nvcf/other", "actions": []string{"pull"}})
		}
		token := fakeRegistryToken(map[string]any{"access": access})
		if raw, ok := fake.rawToken[repository]; ok {
			token = raw
		}
		_ = json.NewEncoder(w).Encode(map[string]string{"token": token})
		return
	}
	switch {
	case strings.HasPrefix(r.URL.Path, "/v2/org/"):
		if r.Header.Get("Authorization") != "Bearer "+availabilityTestKey {
			fake.t.Errorf("bundle lookup %s has the wrong credential", r.URL.Path)
		}
	case strings.HasPrefix(r.URL.Path, "/v2/"):
		if !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer header.") {
			fake.t.Errorf("manifest read %s has no registry token", r.URL.Path)
		}
	default:
		if user, key, ok := r.BasicAuth(); !ok || user != "$oauthtoken" || key != availabilityTestKey {
			fake.t.Errorf("chart download %s has the wrong credential", r.URL.Path)
		}
	}
	statuses, ok := fake.responses[r.URL.Path]
	if !ok {
		fake.t.Errorf("unexpected request %s", r.URL.Path)
		w.WriteHeader(http.StatusTeapot)
		return
	}
	status := statuses[0]
	if len(statuses) > 1 {
		fake.responses[r.URL.Path] = statuses[1:]
	}
	if status == http.StatusTooManyRequests {
		w.Header().Set("Retry-After", "7")
	}
	w.WriteHeader(status)
	if status == http.StatusOK {
		_, _ = w.Write([]byte(fake.bodies[r.URL.Path]))
	}
}

func fakeDigest(seed string) string {
	return "sha256:" + strings.Repeat(seed, 64)[:64]
}

// fakeIndex is an image index with one child per platform, such as
// "linux/arm64/v8". Each child digest is fakeDigest of its seed.
func fakeIndex(children ...[2]string) string {
	entries := []string{}
	for _, child := range children {
		parts := strings.SplitN(child[0], "/", 3)
		platform := fmt.Sprintf(`{"os":%q,"architecture":%q`, parts[0], parts[1])
		if len(parts) == 3 {
			platform += fmt.Sprintf(`,"variant":%q`, parts[2])
		}
		entries = append(entries, fmt.Sprintf(`{"digest":%q,"platform":%s}}`, fakeDigest(child[1]), platform))
	}
	return `{"schemaVersion":2,"manifests":[` + strings.Join(entries, ",") + `]}`
}

var (
	fakeAMD64       = [2]string{"linux/amd64", "1"}
	fakeARM64       = [2]string{"linux/arm64/v8", "2"}
	fakeAttestation = [2]string{"unknown/unknown", "3"}
)

// publishImage serves a two-platform index plus an attestation entry, which
// must never be requested.
func (fake *fakeCustomerCatalog) publishImage(repository, version string) {
	path := strings.TrimPrefix(repository, "nvcr.io/")
	fake.grants[path] = true
	base := "/v2/" + path + "/manifests/"
	fake.serve(base+version, fakeIndex(fakeAMD64, fakeARM64, fakeAttestation), http.StatusOK)
	fake.serve(base+fakeDigest(fakeAMD64[1]), `{"schemaVersion":2}`, http.StatusOK)
	fake.serve(base+fakeDigest(fakeARM64[1]), `{"schemaVersion":2}`, http.StatusOK)
}

func (fake *fakeCustomerCatalog) serve(path, body string, statuses ...int) {
	fake.responses[path] = statuses
	fake.bodies[path] = body
}

func fakeChartPath(name, version string) string {
	return "/nvidia/nvcf/charts/" + name + "-" + version + ".tgz"
}

func fakeBundlePath(resource, version string) string {
	return "/v2/org/nvidia/team/nvcf/resources/" + resource + "/versions/" + version
}

// fakeBundleBody is an NGC resource version response with the given upload
// status, trimmed to the fields the NGC CLI reads plus one it ignores.
func fakeBundleBody(status string) string {
	return fmt.Sprintf(`{"requestStatus":{"statusCode":"SUCCESS"},`+
		`"recipeVersion":{"versionId":"1.0.0","status":%q,"totalFileCount":12}}`, status)
}

// availabilityFixture is a selected umbrella with its inventories on disk and
// a catalog where every artifact and bundle is published.
type availabilityFixture struct {
	dir          string
	manifestPath string
	catalog      *fakeCustomerCatalog
	server       *httptest.Server
	sleeps       []time.Duration
	getenv       func(string) string
}

var availabilityFixtureVersions = map[string]string{
	releaseSetStackControlPlane: "1.1.9", releaseSetStackComputePlane: "1.1.1", releaseSetStackObservability: "1.1.0",
}

func newAvailabilityFixture(t *testing.T, stacks map[string][]resolvedInventoryArtifact) *availabilityFixture {
	t.Helper()
	fixture := &availabilityFixture{dir: t.TempDir(), catalog: newFakeCustomerCatalog(t)}
	fixture.server = httptest.NewServer(fixture.catalog)
	t.Cleanup(fixture.server.Close)
	fixture.getenv = func(name string) string {
		if name == customerAccessKeyVariable {
			return availabilityTestKey
		}
		return ""
	}
	manifest := &umbrellaManifest{
		SchemaVersion: 2, Version: "1.1.2", Change: "initial", Status: ReleaseSetDevelopment,
		SourceCommit: strings.Repeat("d", 40), Toolchain: umbrellaToolchain{Helm: "3.21.4", Helmfile: "1.1.9"},
		Stacks: map[string]umbrellaStack{},
	}
	for _, name := range releaseSetStackNames {
		key, _ := stackKeyForPlane(name)
		spec, _ := stackInventorySpecByKey(key)
		version := availabilityFixtureVersions[name]
		artifacts := stacks[name]
		if len(artifacts) == 0 {
			artifacts = []resolvedInventoryArtifact{umbrellaFixtureImage("quay.io/example/upstream:1.0.0",
				umbrellaFixtureSource(name, "upstream", ManifestRequired))}
		}
		_, data := umbrellaInventoryFixture{stack: key, version: version, artifacts: artifacts}.write(t, fixture.dir)
		compatible := map[string]string{}
		for _, peer := range releaseSetStackNames {
			if peer != name {
				compatible[peer] = availabilityFixtureVersions[peer]
			}
		}
		manifest.Stacks[name] = umbrellaStack{
			Version: version, SourceTag: spec.TagPrefix + version, SourceCommit: strings.Repeat("a", 40),
			InventoryAsset: spec.AssetName, InventorySHA256: umbrellaDigest(data), CompatibleWith: compatible,
		}
		fixture.catalog.serve(fakeBundlePath(spec.ResourceName, version), fakeBundleBody("UPLOAD_COMPLETE"), http.StatusOK)
		for _, artifact := range artifacts {
			switch {
			case !isNVCFPublicationRepository(artifact.Repository):
			case artifact.Type == "container-image":
				fixture.catalog.publishImage(artifact.Repository, artifact.Version)
			case artifact.Type == "helm-chart":
				fixture.catalog.serve(fakeChartPath(artifact.Name, artifact.Version), "chart-bytes", http.StatusOK)
			}
		}
	}
	data, err := marshalUmbrellaManifest(manifest)
	if err != nil {
		t.Fatal(err)
	}
	fixture.manifestPath = filepath.Join(fixture.dir, "manifest.json")
	writeFile(t, fixture.manifestPath, string(data))
	return fixture
}

func (fixture *availabilityFixture) run(mode string) (string, error) {
	var out bytes.Buffer
	runtime := umbrellaAvailabilityRuntime{
		getenv: fixture.getenv,
		client: fixture.server.Client(),
		endpoints: customerCatalogEndpoints{
			Registry: fixture.server.URL, Charts: fixture.server.URL, API: fixture.server.URL,
		},
		sleep: func(delay time.Duration) { fixture.sleeps = append(fixture.sleeps, delay) },
	}
	err := umbrellaAvailabilityCommand([]string{
		"--manifest", fixture.manifestPath, "--inventories", fixture.dir, "--mode", mode,
	}, runtime, &out)
	return out.String(), err
}

func requireNoKey(t *testing.T, output string, err error) {
	t.Helper()
	if strings.Contains(output, availabilityTestKey) || (err != nil && strings.Contains(err.Error(), availabilityTestKey)) {
		t.Fatal("the customer key leaked into output or errors")
	}
}

const (
	testAPIImage   = "nvcr.io/nvidia/nvcf/nvcf-api:1.0.0"
	testUIImage    = "nvcr.io/nvidia/nvcf/nvcf-ui:1.1.2"
	testSharedRef  = "nvcr.io/nvidia/nvcf/shared:2.0.0"
	testChartRef   = "https://helm.ngc.nvidia.com/nvidia/nvcf/helm-nvcf-api@1.35.0"
	testChartPath  = "/nvidia/nvcf/charts/helm-nvcf-api-1.35.0.tgz"
	testAPIImageV2 = "/v2/nvidia/nvcf/nvcf-api/manifests/1.0.0"
)

func defaultAvailabilityStacks() map[string][]resolvedInventoryArtifact {
	control, compute := releaseSetStackControlPlane, releaseSetStackComputePlane
	return map[string][]resolvedInventoryArtifact{
		control: {
			umbrellaFixtureImage(testAPIImage, umbrellaFixtureSource(control, "api", ManifestRequired)),
			umbrellaFixtureImage(testUIImage, umbrellaFixtureSource(control, "ui", ManifestOptional)),
			umbrellaFixtureImage(testSharedRef, umbrellaFixtureSource(control, "ui", ManifestOptional)),
			umbrellaFixtureChart("https://helm.ngc.nvidia.com/nvidia/nvcf", "helm-nvcf-api", "1.35.0",
				umbrellaFixtureSource(control, "api", ManifestRequired)),
			umbrellaFixtureImage("quay.io/jetstack/cert-manager-controller:v1.20.5", umbrellaFixtureSource(control, "api", ManifestRequired)),
		},
		compute: {
			// Shared with the control plane, where it is optional; required here.
			umbrellaFixtureImage(testSharedRef, umbrellaFixtureSource(compute, "nvca-operator", ManifestRequired)),
		},
	}
}

func TestUmbrellaAvailabilityPassesWhenEverythingIsPublished(t *testing.T) {
	fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
	output, err := fixture.run("enforce")
	requireNoKey(t, output, err)
	if err != nil {
		t.Fatalf("enforce failed: %v\n%s", err, output)
	}
	for _, want := range []string{
		"## Umbrella 1.1.2 customer availability",
		"### Images\n\n3 items: 3 available, 0 missing, 0 could not check\n",
		"### Charts\n\n1 items: 1 available, 0 missing, 0 could not check\n",
		"### Deployment bundles\n\n3 items: 3 available, 0 missing, 0 could not check\n",
	} {
		if !strings.Contains(output, want) {
			t.Errorf("report lacks %q:\n%s", want, output)
		}
	}
	if strings.Contains(output, "| Artifact |") {
		t.Errorf("a passing report lists no rows:\n%s", output)
	}
	// The shared image is checked once for both stacks.
	if got := fixture.catalog.requests["/v2/nvidia/nvcf/shared/manifests/2.0.0"]; got != 1 {
		t.Errorf("shared image index read %d times, want 1", got)
	}
}

func TestUmbrellaAvailabilityReportListsUnavailableArtifacts(t *testing.T) {
	const (
		imageMissing    = "### Images\n\n3 items: 2 available, 1 missing, 0 could not check\n"
		imageUnchecked  = "### Images\n\n3 items: 2 available, 0 missing, 1 could not check\n"
		chartMissing    = "### Charts\n\n1 items: 0 available, 1 missing, 0 could not check\n"
		chartUnchecked  = "### Charts\n\n1 items: 0 available, 0 missing, 1 could not check\n"
		bundleMissing   = "### Deployment bundles\n\n3 items: 2 available, 1 missing, 0 could not check\n"
		bundleUnchecked = "### Deployment bundles\n\n3 items: 2 available, 0 missing, 1 could not check\n"
		bundleRow       = "| `nvidia/nvcf/nvcf-compute-plane-stack:1.1.1` | required | compute-plane | "
	)
	for _, test := range []struct {
		name        string
		mutate      func(*fakeCustomerCatalog)
		summary     string
		row         string
		enforceFail bool
	}{
		{
			name:    "empty pull grant means customers cannot pull",
			mutate:  func(c *fakeCustomerCatalog) { c.grants["nvidia/nvcf/nvcf-api"] = false },
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: no pull grant |", enforceFail: true,
		},
		{
			name:    "missing tag",
			mutate:  func(c *fakeCustomerCatalog) { c.serve(testAPIImageV2, "", http.StatusNotFound) },
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: HTTP 404 |", enforceFail: true,
		},
		{
			name: "missing platform manifest",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve("/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest(fakeARM64[1]), "", http.StatusNotFound)
			},
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: linux/arm64/v8: HTTP 404 |", enforceFail: true,
		},
		{
			name:    "denied read after a pull grant is not an answer",
			mutate:  func(c *fakeCustomerCatalog) { c.serve(testAPIImageV2, "", http.StatusForbidden) },
			summary: imageUnchecked, row: "| `" + testAPIImage + "` | required | self-managed | could not check: HTTP 403 |", enforceFail: true,
		},
		{
			name: "rate limit outlasting the retries",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(testAPIImageV2, "", http.StatusTooManyRequests)
			},
			summary: imageUnchecked, row: "| `" + testAPIImage + "` | required | self-managed | could not check: HTTP 429 after 3 retries |", enforceFail: true,
		},
		{
			name:    "missing chart",
			mutate:  func(c *fakeCustomerCatalog) { c.serve(testChartPath, "", http.StatusNotFound) },
			summary: chartMissing, row: "| `" + testChartRef + "` | required | self-managed | missing: HTTP 404 |", enforceFail: true,
		},
		{
			name: "missing bundle",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(fakeBundlePath(computeStackResourceName, "1.1.1"), "", http.StatusNotFound)
			},
			summary: bundleMissing, row: bundleRow + "missing: HTTP 404 |", enforceFail: true,
		},
		{
			name:    "an index without arm64 is missing that platform",
			mutate:  func(c *fakeCustomerCatalog) { c.serve(testAPIImageV2, fakeIndex(fakeAMD64), http.StatusOK) },
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: missing platforms: linux/arm64/v8 |", enforceFail: true,
		},
		{
			// The platform pair is decided before any child read, so a broken
			// child does not hide which platform is absent.
			name: "a missing platform is reported before child reads",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(testAPIImageV2, fakeIndex(fakeAMD64), http.StatusOK)
				c.serve("/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest(fakeAMD64[1]), "", http.StatusNotFound)
			},
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: missing platforms: linux/arm64/v8 |", enforceFail: true,
		},
		{
			// A bare arm64 entry satisfies linux/arm64/v8, but its child is
			// reported under the platform the index lists.
			name: "a bare arm64 child keeps its listed platform in the reason",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(testAPIImageV2, fakeIndex(fakeAMD64, [2]string{"linux/arm64", fakeARM64[1]}), http.StatusOK)
				c.serve("/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest(fakeARM64[1]), "", http.StatusNotFound)
			},
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: linux/arm64: HTTP 404 |", enforceFail: true,
		},
		{
			name: "linux/arm64/v7 is not linux/arm64/v8",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(testAPIImageV2, fakeIndex(fakeAMD64, [2]string{"linux/arm64/v7", "2"}), http.StatusOK)
			},
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: missing platforms: linux/arm64/v8 |", enforceFail: true,
		},
		{
			name:    "an attestation-only index is missing both platforms",
			mutate:  func(c *fakeCustomerCatalog) { c.serve(testAPIImageV2, fakeIndex(fakeAttestation), http.StatusOK) },
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: missing platforms: linux/amd64, linux/arm64/v8 |", enforceFail: true,
		},
		{
			name: "a bundle still uploading is missing",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(fakeBundlePath(computeStackResourceName, "1.1.1"), fakeBundleBody("UPLOAD_PENDING"), http.StatusOK)
			},
			summary: bundleMissing, row: bundleRow + "missing: upload status UPLOAD_PENDING |", enforceFail: true,
		},
		{
			name: "a bundle with an empty body cannot be checked",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(fakeBundlePath(computeStackResourceName, "1.1.1"), "", http.StatusOK)
			},
			summary: bundleUnchecked, row: bundleRow + "could not check: response has no upload status |", enforceFail: true,
		},
		{
			name: "a bundle with a malformed body cannot be checked",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(fakeBundlePath(computeStackResourceName, "1.1.1"), "<html>", http.StatusOK)
			},
			summary: bundleUnchecked, row: bundleRow + "could not check: response has no upload status |", enforceFail: true,
		},
		{
			name: "a bundle response without recipeVersion cannot be checked",
			mutate: func(c *fakeCustomerCatalog) {
				c.serve(fakeBundlePath(computeStackResourceName, "1.1.1"), `{"requestStatus":{"statusCode":"SUCCESS"}}`, http.StatusOK)
			},
			summary: bundleUnchecked, row: bundleRow + "could not check: response has no upload status |", enforceFail: true,
		},
		{
			name:    "missing optional image is a warning",
			mutate:  func(c *fakeCustomerCatalog) { c.grants["nvidia/nvcf/nvcf-ui"] = false },
			summary: imageMissing, row: "| `" + testUIImage + "` | optional (warning) | self-managed | missing: no pull grant |",
		},
		{
			name:    "an artifact optional in one stack and required in another is required",
			mutate:  func(c *fakeCustomerCatalog) { c.grants["nvidia/nvcf/shared"] = false },
			summary: imageMissing, row: "| `" + testSharedRef + "` | required | self-managed, compute-plane | missing: no pull grant |", enforceFail: true,
		},
		{
			name: "a pull grant for another repository is no grant",
			mutate: func(c *fakeCustomerCatalog) {
				c.grants["nvidia/nvcf/nvcf-api"] = false
				c.grantOther["nvidia/nvcf/nvcf-api"] = true
			},
			summary: imageMissing, row: "| `" + testAPIImage + "` | required | self-managed | missing: no pull grant |", enforceFail: true,
		},
		{
			name:    "malformed token",
			mutate:  func(c *fakeCustomerCatalog) { c.rawToken["nvidia/nvcf/nvcf-api"] = "not-a-jwt" },
			summary: imageUnchecked, row: "| `" + testAPIImage + "` | required | self-managed | could not check: token: token is not a JWT |", enforceFail: true,
		},
		{
			name:    "token server errors outlasting the retries",
			mutate:  func(c *fakeCustomerCatalog) { c.responses["/proxy_auth"] = []int{http.StatusServiceUnavailable} },
			summary: "### Images\n\n3 items: 0 available, 0 missing, 3 could not check\n",
			row:     "| `" + testAPIImage + "` | required | self-managed | could not check: token: HTTP 503 after 3 retries |", enforceFail: true,
		},
		{
			name:    "denied manifest read after a pull grant",
			mutate:  func(c *fakeCustomerCatalog) { c.serve(testAPIImageV2, "", http.StatusUnauthorized) },
			summary: imageUnchecked, row: "| `" + testAPIImage + "` | required | self-managed | could not check: HTTP 401 |", enforceFail: true,
		},
		{
			name:    "denied chart download",
			mutate:  func(c *fakeCustomerCatalog) { c.serve(testChartPath, "", http.StatusForbidden) },
			summary: chartUnchecked, row: "| `" + testChartRef + "` | required | self-managed | could not check: HTTP 403 |", enforceFail: true,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			for _, mode := range []string{"report", "enforce"} {
				fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
				test.mutate(fixture.catalog)
				output, err := fixture.run(mode)
				requireNoKey(t, output, err)
				if !strings.Contains(output, test.summary) {
					t.Fatalf("%s report lacks summary %q:\n%s", mode, test.summary, output)
				}
				if !strings.Contains(output, test.row) {
					t.Fatalf("%s report lacks row %q:\n%s", mode, test.row, output)
				}
				// Only unavailable items are listed; the token outage case
				// lists all three images.
				wantRows := 1
				if strings.Contains(test.summary, " 3 could not check") {
					wantRows = 3
				}
				if rows := strings.Count(output, "\n| `"); rows != wantRows {
					t.Fatalf("%s report lists %d rows, want %d:\n%s", mode, rows, wantRows, output)
				}
				wantFail := mode == "enforce" && test.enforceFail
				if (err != nil) != wantFail {
					t.Fatalf("%s error = %v, want failure %v", mode, err, wantFail)
				}
				if wantFail && !strings.Contains(err.Error(), strings.Split(test.row, "`")[1]) {
					t.Fatalf("enforce error does not name the artifact: %v", err)
				}
			}
		})
	}
}

func TestUmbrellaAvailabilityRetriesTransientFailures(t *testing.T) {
	fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
	fixture.catalog.serve(testAPIImageV2, fixture.catalog.bodies[testAPIImageV2],
		http.StatusTooManyRequests, http.StatusServiceUnavailable, http.StatusOK)
	output, err := fixture.run("enforce")
	if err != nil {
		t.Fatalf("enforce failed after a recovered rate limit: %v\n%s", err, output)
	}
	// Retry-After is honoured; otherwise backoff doubles from one second.
	want := []time.Duration{7 * time.Second, 2 * time.Second}
	if fmt.Sprint(fixture.sleeps) != fmt.Sprint(want) {
		t.Fatalf("sleeps = %v, want %v", fixture.sleeps, want)
	}
}

func TestUmbrellaAvailabilityRejectedKeyCannotCheckImages(t *testing.T) {
	fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
	fixture.catalog.badKey = true
	output, err := fixture.run("enforce")
	requireNoKey(t, output, err)
	if err == nil || !strings.Contains(output, "| `"+testAPIImage+"` | required | self-managed | could not check: token: HTTP 401 |") {
		t.Fatalf("error = %v\n%s", err, output)
	}
}

func TestUmbrellaAvailabilityChecksSinglePlatformManifest(t *testing.T) {
	fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
	fixture.catalog.serve(testAPIImageV2, `{"schemaVersion":2,"config":{"digest":"`+fakeDigest("4")+`"}}`, http.StatusOK)
	output, err := fixture.run("enforce")
	if err == nil || !strings.Contains(output, "| `"+testAPIImage+"` | required | self-managed | missing: not a multi-platform index |") {
		t.Fatalf("a single-platform image passed: %v\n%s", err, output)
	}
	if got := fixture.catalog.requests["/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest(fakeAMD64[1])]; got != 0 {
		t.Fatal("a single-platform manifest has no children to read")
	}
}

func TestUmbrellaAvailabilityTreatsBareARM64AsV8(t *testing.T) {
	fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
	// By convention an arm64 entry without a variant is arm64/v8, and
	// containerd and Docker select it for linux/arm64/v8 pulls.
	fixture.catalog.serve(testAPIImageV2, fakeIndex(fakeAMD64, [2]string{"linux/arm64", fakeARM64[1]}), http.StatusOK)
	if output, err := fixture.run("enforce"); err != nil {
		t.Fatalf("enforce failed for a bare linux/arm64 entry: %v\n%s", err, output)
	}
	if got := fixture.catalog.requests["/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest(fakeARM64[1])]; got != 1 {
		t.Fatalf("arm64 manifest read %d times, want 1", got)
	}
}

func TestUmbrellaAvailabilityReadsExtraPlatforms(t *testing.T) {
	fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
	ppc := [2]string{"linux/ppc64le", "5"}
	fixture.catalog.serve(testAPIImageV2, fakeIndex(fakeAMD64, fakeARM64, ppc, fakeAttestation), http.StatusOK)
	fixture.catalog.serve("/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest("5"), `{"schemaVersion":2}`, http.StatusOK)
	if output, err := fixture.run("enforce"); err != nil {
		t.Fatalf("enforce failed with an extra platform: %v\n%s", err, output)
	}
	if got := fixture.catalog.requests["/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest("5")]; got != 1 {
		t.Fatalf("extra platform manifest read %d times, want 1", got)
	}
	if got := fixture.catalog.requests["/v2/nvidia/nvcf/nvcf-api/manifests/"+fakeDigest("3")]; got != 0 {
		t.Fatal("the attestation manifest was read")
	}
}

func TestUmbrellaAvailabilityRejectsInvalidInput(t *testing.T) {
	for _, test := range []struct {
		name   string
		mutate func(*testing.T, *availabilityFixture) []string
		want   string
	}{
		{"missing credential", func(t *testing.T, f *availabilityFixture) []string {
			f.getenv = func(string) string { return "" }
			return nil
		}, customerAccessKeyVariable},
		{"unknown mode", func(t *testing.T, f *availabilityFixture) []string {
			return []string{"--manifest", f.manifestPath, "--inventories", f.dir, "--mode", "warn"}
		}, "--mode report or enforce"},
		{"changed inventory", func(t *testing.T, f *availabilityFixture) []string {
			umbrellaInventoryFixture{stack: computePlaneStackKey, version: "1.1.1", artifacts: []resolvedInventoryArtifact{
				umbrellaFixtureImage("quay.io/example/other:1.0.0", umbrellaFixtureSource(releaseSetStackComputePlane, "other", ManifestRequired)),
			}}.write(t, f.dir)
			return nil
		}, "compute-plane inventory checksum mismatch"},
		{"inventory from another release", func(t *testing.T, f *availabilityFixture) []string {
			// A valid inventory of another version, with the manifest checksum
			// updated to match, is still not the selected release.
			_, data := umbrellaInventoryFixture{stack: computePlaneStackKey, version: "1.1.0", artifacts: []resolvedInventoryArtifact{
				umbrellaFixtureImage("quay.io/example/upstream:1.0.0", umbrellaFixtureSource(releaseSetStackComputePlane, "upstream", ManifestRequired)),
			}}.write(t, f.dir)
			manifest, _, err := loadUmbrellaManifest(f.manifestPath)
			if err != nil {
				t.Fatal(err)
			}
			stack := manifest.Stacks[releaseSetStackComputePlane]
			stack.InventorySHA256 = umbrellaDigest(data)
			manifest.Stacks[releaseSetStackComputePlane] = stack
			raw, err := marshalUmbrellaManifest(manifest)
			if err != nil {
				t.Fatal(err)
			}
			writeFile(t, f.manifestPath, string(raw))
			return nil
		}, "compute-plane inventory source differs from the selected release"},
		{"missing inventory", func(t *testing.T, f *availabilityFixture) []string {
			return []string{"--manifest", f.manifestPath, "--inventories", t.TempDir(), "--mode", "report"}
		}, "no such file"},
		{"OCI NVCF chart", func(t *testing.T, f *availabilityFixture) []string {
			*f = *newAvailabilityFixture(t, map[string][]resolvedInventoryArtifact{
				releaseSetStackControlPlane: {umbrellaFixtureChart("oci://nvcr.io/nvidia/nvcf", "helm-nvcf-api", "1.35.0",
					umbrellaFixtureSource(releaseSetStackControlPlane, "api", ManifestRequired))},
			})
			return nil
		}, "unsupported helm-chart location"},
	} {
		t.Run(test.name, func(t *testing.T) {
			for _, mode := range []string{"report", "enforce"} {
				fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
				args := test.mutate(t, fixture)
				var err error
				var output string
				if args == nil {
					output, err = fixture.run(mode)
				} else {
					var out bytes.Buffer
					err = umbrellaAvailabilityCommand(args, umbrellaAvailabilityRuntime{getenv: fixture.getenv}, &out)
					output = out.String()
				}
				if err == nil || !strings.Contains(err.Error(), test.want) {
					t.Fatalf("%s error = %v, want %q", mode, err, test.want)
				}
				if output != "" {
					t.Fatalf("%s printed a report for invalid input:\n%s", mode, output)
				}
			}
		})
	}
}

func TestUmbrellaAvailabilityReadsPinnedDigest(t *testing.T) {
	digest := fakeDigest("e")
	stacks := defaultAvailabilityStacks()
	control := releaseSetStackControlPlane
	stacks[control][0] = umbrellaFixtureImage(testAPIImage+"@"+digest, umbrellaFixtureSource(control, "api", ManifestRequired))
	fixture := newAvailabilityFixture(t, stacks)
	// Customers pull the pinned digest, so the digest, not the tag, must resolve.
	fixture.catalog.serve("/v2/nvidia/nvcf/nvcf-api/manifests/"+digest, fakeIndex(fakeAMD64, fakeARM64), http.StatusOK)
	delete(fixture.catalog.responses, testAPIImageV2)
	if output, err := fixture.run("enforce"); err != nil {
		t.Fatalf("enforce failed: %v\n%s", err, output)
	}
	if fixture.catalog.requests["/v2/nvidia/nvcf/nvcf-api/manifests/"+digest] != 1 {
		t.Fatal("the pinned digest was not read")
	}
}

func TestUmbrellaAvailabilityUnreachableCatalogCannotCheck(t *testing.T) {
	fixture := newAvailabilityFixture(t, defaultAvailabilityStacks())
	fixture.server.Close()
	output, err := fixture.run("enforce")
	requireNoKey(t, output, err)
	if err == nil {
		t.Fatalf("enforce passed with no catalog:\n%s", output)
	}
	for _, want := range []string{
		"3 items: 0 available, 0 missing, 3 could not check",
		"| `" + testAPIImage + "` | required | self-managed | could not check: token: network error: ",
		" after 3 retries |",
	} {
		if !strings.Contains(output, want) {
			t.Fatalf("report lacks %q:\n%s", want, output)
		}
	}
	// Seven items, each retried three times with doubling backoff.
	if len(fixture.sleeps) != 21 || fixture.sleeps[2] != 4*time.Second {
		t.Fatalf("sleeps = %v", fixture.sleeps)
	}
}

func TestUmbrellaAvailabilityReportKeepsReasonsInOneCell(t *testing.T) {
	var out bytes.Buffer
	items := []umbrellaAvailabilityItem{{
		kind: availabilityImages, reference: "nvcr.io/nvidia/nvcf/x:1", required: true, stacks: []string{"self-managed"},
		result: customerCheck{customerCouldNotCheck, "network error: a | b\nc"},
	}}
	if err := writeUmbrellaAvailabilityReport(&out, "1.0.0", items); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "could not check: network error: a \\| b c |\n") {
		t.Fatalf("reason escaped wrongly:\n%s", out.String())
	}
}

func TestUmbrellaCommandDispatchesArtifactsAndAvailability(t *testing.T) {
	for command, want := range map[string]string{
		"artifacts":    "umbrella artifacts requires --inventory",
		"availability": "umbrella availability requires --manifest and --inventories",
	} {
		if err := runUmbrella([]string{command}); err == nil || err.Error() != want {
			t.Errorf("umbrella %s error = %v, want %q", command, err, want)
		}
	}
}

func TestRetryAfterDelay(t *testing.T) {
	response := func(status int, value string) *http.Response {
		return &http.Response{StatusCode: status, Header: http.Header{"Retry-After": {value}}}
	}
	for _, test := range []struct {
		name     string
		response *http.Response
		want     time.Duration
	}{
		{"delay seconds", response(http.StatusTooManyRequests, "7"), 7 * time.Second},
		{"seconds above the cap", response(http.StatusTooManyRequests, "120"), customerRetryAfterCap},
		{"date beyond the cap", response(http.StatusTooManyRequests, time.Now().Add(time.Hour).UTC().Format(http.TimeFormat)), customerRetryAfterCap},
		{"past date uses backoff", response(http.StatusTooManyRequests, "Mon, 02 Jan 2006 15:04:05 GMT"), 0},
		{"garbage uses backoff", response(http.StatusTooManyRequests, "soon"), 0},
		{"only honoured on a 429", response(http.StatusServiceUnavailable, "7"), 0},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := retryAfterDelay(test.response); got != test.want {
				t.Errorf("delay = %v, want %v", got, test.want)
			}
		})
	}
	t.Run("near date", func(t *testing.T) {
		// HTTP dates have whole-second resolution, so the delay is just under 30s.
		near := retryAfterDelay(response(http.StatusTooManyRequests, time.Now().Add(30*time.Second).UTC().Format(http.TimeFormat)))
		if near < 25*time.Second || near > 30*time.Second {
			t.Errorf("delay = %v, want about 30s", near)
		}
	})
}

func TestUmbrellaAvailabilityChartRepositoryWithTrailingSlash(t *testing.T) {
	control := releaseSetStackControlPlane
	stacks := defaultAvailabilityStacks()
	stacks[control][3] = umbrellaFixtureChart("https://helm.ngc.nvidia.com/nvidia/nvcf/", "helm-nvcf-api", "1.35.0",
		umbrellaFixtureSource(control, "api", ManifestRequired))
	fixture := newAvailabilityFixture(t, stacks)
	if output, err := fixture.run("enforce"); err != nil {
		t.Fatalf("enforce failed: %v\n%s", err, output)
	}
	if fixture.catalog.requests[testChartPath] != 1 {
		t.Fatalf("chart not downloaded from %s", testChartPath)
	}
}
