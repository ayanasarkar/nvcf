// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// umbrellaInventoryFixture builds a valid stack inventory from short artifact
// descriptions. Each release named by an artifact source is declared with the
// given requirement, and gets a matching chart artifact when none is listed.
type umbrellaInventoryFixture struct {
	stack     string
	version   string
	artifacts []resolvedInventoryArtifact
}

func umbrellaFixturePlane(stack string) string {
	return map[string]string{
		selfManagedStackKey:   releaseSetStackControlPlane,
		computePlaneStackKey:  releaseSetStackComputePlane,
		observabilityStackKey: releaseSetStackObservability,
	}[stack]
}

func umbrellaFixtureImage(reference string, sources ...resolvedArtifactSource) resolvedInventoryArtifact {
	image, err := parseResolvedImageReference(reference)
	if err != nil {
		panic(err)
	}
	return resolvedInventoryArtifact{
		Type: "container-image", Name: image.Name, Repository: image.Repository,
		Version: image.Version, Digest: image.Digest, Reference: reference, Sources: sources,
	}
}

func umbrellaFixtureChart(repository, name, version string, sources ...resolvedArtifactSource) resolvedInventoryArtifact {
	return resolvedInventoryArtifact{
		Type: "helm-chart", Name: name, Repository: repository, Version: version,
		Reference: repository + "/" + name + "@" + version, Sources: sources,
	}
}

func umbrellaFixtureSource(plane, release string, requirement ManifestRequirement) resolvedArtifactSource {
	return resolvedArtifactSource{Plane: plane, Release: release, Requirement: requirement}
}

func (fixture umbrellaInventoryFixture) inventory(t *testing.T) resolvedStackInventory {
	t.Helper()
	spec, err := stackInventorySpecByKey(fixture.stack)
	if err != nil {
		t.Fatal(err)
	}
	plane := umbrellaFixturePlane(fixture.stack)
	inventory := resolvedStackInventory{
		SchemaVersion: resolvedStackInventorySchemaVersion,
		Source: stackSourceRelease{
			Version: fixture.version, Tag: spec.TagPrefix + fixture.version,
			Commit: strings.Repeat("a", 40),
		},
	}
	required := map[string]bool{}
	for _, artifact := range fixture.artifacts {
		for _, source := range artifact.Sources {
			required[source.Release] = required[source.Release] || source.Requirement == ManifestRequired
		}
	}
	artifacts := append([]resolvedInventoryArtifact(nil), fixture.artifacts...)
	for release, isRequired := range required {
		requirement := ManifestOptional
		if isRequired {
			requirement = ManifestRequired
		}
		chart := umbrellaFixtureChart("https://charts.example.com/stable", "chart-"+release, "1.0.0",
			umbrellaFixtureSource(plane, release, requirement))
		inventory.Releases = append(inventory.Releases, resolvedInventoryRelease{
			Plane: plane, Name: release, Required: isRequired, Chart: chart.Repository + "/" + chart.Name, Version: chart.Version,
		})
		artifacts = append(artifacts, chart)
	}
	slices.SortFunc(inventory.Releases, compareResolvedInventoryReleases)
	slices.SortFunc(artifacts, compareResolvedInventoryArtifacts)
	inventory.Artifacts = artifacts
	return inventory
}

func (fixture umbrellaInventoryFixture) write(t *testing.T, dir string) (string, []byte) {
	t.Helper()
	spec, err := stackInventorySpecByKey(fixture.stack)
	if err != nil {
		t.Fatal(err)
	}
	data, err := marshalResolvedStackInventory(fixture.inventory(t))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, spec.AssetName)
	writeFile(t, path, string(data))
	return path, data
}

func runUmbrellaArtifactsForTest(t *testing.T, path string) umbrellaArtifactListing {
	t.Helper()
	var out bytes.Buffer
	if err := umbrellaArtifactsCommand([]string{"--inventory", path}, &out); err != nil {
		t.Fatal(err)
	}
	var listing umbrellaArtifactListing
	decoder := json.NewDecoder(&out)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&listing); err != nil {
		t.Fatalf("decode %s: %v", out.String(), err)
	}
	return listing
}

func TestUmbrellaArtifactsListsOnlyNVCFPublishedArtifacts(t *testing.T) {
	plane := releaseSetStackControlPlane
	required := umbrellaFixtureSource(plane, "api", ManifestRequired)
	fixture := umbrellaInventoryFixture{stack: selfManagedStackKey, version: "1.1.9", artifacts: []resolvedInventoryArtifact{
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/nvcf-api:1.0.0", required),
		umbrellaFixtureChart("https://helm.ngc.nvidia.com/nvidia/nvcf", "helm-nvcf-api", "1.35.0", required),
		// ai-dynamo shares the nvcr.io/nvidia prefix but is not published by NVCF.
		umbrellaFixtureImage("nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.4.0", required),
		// A host-less reference resolves to Docker Hub.
		umbrellaFixtureImage("envoyproxy/envoy:v1.40.1", required),
		umbrellaFixtureImage("quay.io/jetstack/cert-manager-controller:v1.20.5", required),
		// A bundled chart ships inside the stack deployment bundle, not the catalog.
		umbrellaFixtureChart("https://github.com/NVIDIA/nvcf/tree/"+strings.Repeat("b", 40)+"/deploy/stacks/self-managed/charts",
			"nvcf-upgrade-receipt", "0.1.0", required),
	}}
	listing := runUmbrellaArtifactsForTest(t, fixture.writeTemp(t))

	var references []string
	for _, artifact := range listing.Artifacts {
		references = append(references, artifact.Reference)
	}
	want := []string{
		"nvcr.io/nvidia/nvcf/nvcf-api:1.0.0",
		"https://helm.ngc.nvidia.com/nvidia/nvcf/helm-nvcf-api@1.35.0",
	}
	slices.Sort(references)
	slices.Sort(want)
	if !slices.Equal(references, want) {
		t.Fatalf("NVCF artifacts = %v, want %v", references, want)
	}
}

func (fixture umbrellaInventoryFixture) writeTemp(t *testing.T) string {
	t.Helper()
	path, _ := fixture.write(t, t.TempDir())
	return path
}

func TestUmbrellaArtifactsRequiredFollowsInventorySources(t *testing.T) {
	plane := releaseSetStackComputePlane
	fixture := umbrellaInventoryFixture{stack: computePlaneStackKey, version: "1.1.1", artifacts: []resolvedInventoryArtifact{
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/nvca:3.18.10", umbrellaFixtureSource(plane, "nvca-operator", ManifestRequired)),
		// An indirect image in a required release is optional because the
		// inventory marks that source optional.
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/nvcf-otel-collector:0.160.0", umbrellaFixtureSource(plane, "nvca-operator", ManifestOptional)),
		// One required source makes the artifact required.
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/shared:1.0.0",
			umbrellaFixtureSource(plane, "extras", ManifestOptional),
			umbrellaFixtureSource(plane, "nvca-operator", ManifestRequired)),
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/extras:1.0.0", umbrellaFixtureSource(plane, "extras", ManifestOptional)),
	}}
	listing := runUmbrellaArtifactsForTest(t, fixture.writeTemp(t))

	got := map[string]bool{}
	for _, artifact := range listing.Artifacts {
		got[artifact.Name] = artifact.Required
	}
	want := map[string]bool{"nvca": true, "nvcf-otel-collector": false, "shared": true, "extras": false}
	for name, required := range want {
		if value, ok := got[name]; !ok || value != required {
			t.Errorf("%s required = %v (listed %v), want %v", name, value, ok, required)
		}
	}
}

func TestUmbrellaArtifactsRequiredFallsBackToReleaseWithoutSourceRequirement(t *testing.T) {
	plane := releaseSetStackControlPlane
	fixture := umbrellaInventoryFixture{stack: selfManagedStackKey, version: "1.1.9", artifacts: []resolvedInventoryArtifact{
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/legacy:1.0.0", umbrellaFixtureSource(plane, "api", "")),
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/nvcf-api:1.0.0", umbrellaFixtureSource(plane, "api", ManifestRequired)),
	}}
	listing := runUmbrellaArtifactsForTest(t, fixture.writeTemp(t))
	index := slices.IndexFunc(listing.Artifacts, func(artifact umbrellaNVCFArtifact) bool { return artifact.Name == "legacy" })
	if index < 0 || !listing.Artifacts[index].Required {
		t.Fatalf("a source without a requirement must follow its required release: %+v", listing.Artifacts)
	}
}

func TestUmbrellaArtifactsNamesStackAndDeploymentBundle(t *testing.T) {
	for _, stack := range []string{selfManagedStackKey, computePlaneStackKey, observabilityStackKey} {
		t.Run(stack, func(t *testing.T) {
			spec, err := stackInventorySpecByKey(stack)
			if err != nil {
				t.Fatal(err)
			}
			fixture := umbrellaInventoryFixture{stack: stack, version: "1.2.3", artifacts: []resolvedInventoryArtifact{
				umbrellaFixtureImage("quay.io/example/upstream:1.0.0", umbrellaFixtureSource(umbrellaFixturePlane(stack), "only", ManifestRequired)),
			}}
			listing := runUmbrellaArtifactsForTest(t, fixture.writeTemp(t))
			if listing.SchemaVersion != 1 || listing.Stack != stack || listing.Version != "1.2.3" ||
				listing.SourceTag != spec.TagPrefix+"1.2.3" {
				t.Fatalf("listing header = %+v", listing)
			}
			if listing.Bundle.Resource != "nvidia/nvcf/"+spec.ResourceName || listing.Bundle.Version != "1.2.3" {
				t.Fatalf("bundle = %+v", listing.Bundle)
			}
			if listing.Artifacts == nil || len(listing.Artifacts) != 0 {
				t.Fatalf("artifacts = %#v, want an empty list", listing.Artifacts)
			}
		})
	}
}

func TestUmbrellaArtifactsRejectsInvalidInput(t *testing.T) {
	invalid := filepath.Join(t.TempDir(), "inventory.json")
	writeFile(t, invalid, `{"schema_version": 1}`)
	for name, args := range map[string][]string{
		"missing flag":      {},
		"unknown flag":      {"--inventory", invalid, "--mode", "report"},
		"invalid inventory": {"--inventory", invalid},
		"missing file":      {"--inventory", filepath.Join(t.TempDir(), "absent.json")},
	} {
		t.Run(name, func(t *testing.T) {
			if err := umbrellaArtifactsCommand(args, &bytes.Buffer{}); err == nil {
				t.Fatal("expected an error")
			}
		})
	}
}

func TestUmbrellaArtifactsJSONKeys(t *testing.T) {
	plane := releaseSetStackControlPlane
	fixture := umbrellaInventoryFixture{stack: selfManagedStackKey, version: "1.1.9", artifacts: []resolvedInventoryArtifact{
		umbrellaFixtureImage("nvcr.io/nvidia/nvcf/nvcf-api:1.0.0", umbrellaFixtureSource(plane, "api", ManifestRequired)),
	}}
	var out bytes.Buffer
	if err := umbrellaArtifactsCommand([]string{"--inventory", fixture.writeTemp(t)}, &out); err != nil {
		t.Fatal(err)
	}
	// Release automation in another repository reads these keys; renaming one
	// needs a schema_version bump.
	var top, bundle map[string]json.RawMessage
	var artifacts []map[string]json.RawMessage
	if err := json.Unmarshal(out.Bytes(), &top); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(top["bundle"], &bundle); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(top["artifacts"], &artifacts); err != nil || len(artifacts) != 1 {
		t.Fatalf("artifacts: %v", err)
	}
	for want, got := range map[string]map[string]json.RawMessage{
		"artifacts bundle schema_version source_tag stack version": top,
		"resource version": bundle,
		"digest name reference repository required sources type version": artifacts[0],
	} {
		var keys []string
		for key := range got {
			keys = append(keys, key)
		}
		slices.Sort(keys)
		if strings.Join(keys, " ") != want {
			t.Errorf("keys = %v, want %s", keys, want)
		}
	}
}
