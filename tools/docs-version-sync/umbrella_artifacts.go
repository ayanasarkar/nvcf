// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
)

// umbrellaArtifactsSchemaVersion versions the JSON that release automation
// outside this repository reads. Add fields freely; bump it before changing
// or removing one.
const umbrellaArtifactsSchemaVersion = 1

// nvcfCustomerNamespace is the NGC org and team customers pull NVCF
// artifacts and stack deployment bundles from.
const nvcfCustomerNamespace = "nvidia/nvcf"

// umbrellaArtifactListing is the NVCF-published content of one stack inventory.
type umbrellaArtifactListing struct {
	SchemaVersion int                    `json:"schema_version"`
	Stack         string                 `json:"stack"`
	Version       string                 `json:"version"`
	SourceTag     string                 `json:"source_tag"`
	Bundle        umbrellaStackBundle    `json:"bundle"`
	Artifacts     []umbrellaNVCFArtifact `json:"artifacts"`
}

// umbrellaStackBundle is the NGC resource version that packages one stack
// version's deployment files.
type umbrellaStackBundle struct {
	Resource string `json:"resource"`
	Version  string `json:"version"`
}

// umbrellaNVCFArtifact is one image or chart that NVCF publishes to the
// customer catalog.
type umbrellaNVCFArtifact struct {
	Type       string                   `json:"type"`
	Reference  string                   `json:"reference"`
	Repository string                   `json:"repository"`
	Name       string                   `json:"name"`
	Version    string                   `json:"version"`
	Digest     string                   `json:"digest"`
	Required   bool                     `json:"required"`
	Sources    []resolvedArtifactSource `json:"sources"`
}

func umbrellaArtifactsCommand(args []string, out io.Writer) error {
	flags := flag.NewFlagSet("umbrella artifacts", flag.ContinueOnError)
	inventoryPath := flags.String("inventory", "", "released stack inventory JSON file")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return fmt.Errorf("unexpected umbrella artifacts arguments")
	}
	if *inventoryPath == "" {
		return fmt.Errorf("umbrella artifacts requires --inventory")
	}
	data, err := os.ReadFile(*inventoryPath)
	if err != nil {
		return err
	}
	inventory, err := parseResolvedStackInventory(data)
	if err != nil {
		return fmt.Errorf("inventory %s: %w", *inventoryPath, err)
	}
	listing, err := listUmbrellaArtifacts(inventory)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(out)
	encoder.SetIndent("", "  ")
	return encoder.Encode(listing)
}

// listUmbrellaArtifacts classifies one stack inventory. An artifact is
// NVCF-published when its repository is in the customer catalog namespace,
// and required when any source is required, by the same rules the
// documentation catalog uses.
func listUmbrellaArtifacts(inventory resolvedStackInventory) (umbrellaArtifactListing, error) {
	spec, err := stackInventorySpecByTag(inventory.Source.Tag)
	if err != nil {
		return umbrellaArtifactListing{}, err
	}
	listing := umbrellaArtifactListing{
		SchemaVersion: umbrellaArtifactsSchemaVersion,
		Stack:         spec.Key,
		Version:       inventory.Source.Version,
		SourceTag:     inventory.Source.Tag,
		Bundle: umbrellaStackBundle{
			Resource: nvcfCustomerNamespace + "/" + spec.ResourceName,
			Version:  inventory.Source.Version,
		},
		Artifacts: []umbrellaNVCFArtifact{},
	}
	releaseRequirements := make(map[string]bool, len(inventory.Releases))
	for _, release := range inventory.Releases {
		releaseRequirements[resolvedReleaseKey(release.Plane, release.Name)] = release.Required
	}
	for _, artifact := range inventory.Artifacts {
		if !isNVCFPublicationRepository(artifact.Repository) {
			continue
		}
		required := false
		for _, source := range artifact.Sources {
			required = required || resolvedArtifactSourceIsRequired(source, releaseRequirements)
		}
		listing.Artifacts = append(listing.Artifacts, umbrellaNVCFArtifact{
			Type: artifact.Type, Reference: artifact.Reference, Repository: artifact.Repository,
			Name: artifact.Name, Version: artifact.Version, Digest: artifact.Digest,
			Required: required, Sources: artifact.Sources,
		})
	}
	return listing, nil
}
