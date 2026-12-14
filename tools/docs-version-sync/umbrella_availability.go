// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// customerAccessKeyVariable holds the NGC API key of a pull-only account
// outside the NVCF org. It is read from the environment only, so the key
// never appears in a command line.
const customerAccessKeyVariable = "NGC_EXTERNAL_API_KEY"

// umbrellaAvailabilityRuntime is everything availability reaches outside its
// arguments. Tests replace it with a local registry and a no-op sleep.
type umbrellaAvailabilityRuntime struct {
	getenv    func(string) string
	client    *http.Client
	endpoints customerCatalogEndpoints
	sleep     func(time.Duration)
}

func defaultUmbrellaAvailabilityRuntime() umbrellaAvailabilityRuntime {
	return umbrellaAvailabilityRuntime{
		getenv:    os.Getenv,
		client:    &http.Client{Timeout: 2 * time.Minute},
		endpoints: defaultCustomerCatalogEndpoints,
		sleep:     time.Sleep,
	}
}

// umbrellaAvailabilityItem is one artifact or bundle checked once for the
// whole umbrella, with every stack that uses it.
type umbrellaAvailabilityItem struct {
	kind      string
	reference string
	required  bool
	stacks    []string
	check     func(*customerCatalogClient) customerCheck
	result    customerCheck
}

const (
	availabilityImages  = "Images"
	availabilityCharts  = "Charts"
	availabilityBundles = "Deployment bundles"
)

var availabilityKinds = []string{availabilityImages, availabilityCharts, availabilityBundles}

func umbrellaAvailabilityCommand(args []string, runtime umbrellaAvailabilityRuntime, out io.Writer) error {
	flags := flag.NewFlagSet("umbrella availability", flag.ContinueOnError)
	manifestPath := flags.String("manifest", "", "umbrella manifest that selects the three stack releases")
	inventoryDir := flags.String("inventories", "", "directory containing the three selected inventory JSON files")
	mode := flags.String("mode", "", "report lists unavailable artifacts and exits zero; enforce also fails on required ones")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return fmt.Errorf("unexpected umbrella availability arguments")
	}
	if *manifestPath == "" || *inventoryDir == "" {
		return fmt.Errorf("umbrella availability requires --manifest and --inventories")
	}
	if *mode != "report" && *mode != "enforce" {
		return fmt.Errorf("umbrella availability requires --mode report or enforce")
	}
	key := runtime.getenv(customerAccessKeyVariable)
	if key == "" {
		return fmt.Errorf("umbrella availability requires %s with a pull-only customer account key", customerAccessKeyVariable)
	}
	manifest, _, err := loadUmbrellaManifest(*manifestPath)
	if err != nil {
		return err
	}
	inventories, err := loadUmbrellaInventories(manifest, func(name string) ([]byte, error) {
		return os.ReadFile(filepath.Join(*inventoryDir, name))
	})
	if err != nil {
		return err
	}
	items, err := umbrellaAvailabilityItems(inventories)
	if err != nil {
		return err
	}
	client := &customerCatalogClient{client: runtime.client, endpoints: runtime.endpoints, key: key, sleep: runtime.sleep}
	for index := range items {
		items[index].result = items[index].check(client)
	}
	if err := writeUmbrellaAvailabilityReport(out, manifest.Version, items); err != nil {
		return err
	}
	if *mode == "enforce" {
		var blocking []string
		for _, item := range items {
			if item.required && item.result.Status != customerAvailable {
				blocking = append(blocking, item.reference)
			}
		}
		if len(blocking) > 0 {
			return fmt.Errorf("umbrella %s has required artifacts customers cannot pull or that could not be checked: %s",
				manifest.Version, strings.Join(blocking, ", "))
		}
	}
	return nil
}

// umbrellaAvailabilityItems lists each NVCF artifact once across the three
// stacks, required when any stack requires it, followed by the three stack
// deployment bundles.
func umbrellaAvailabilityItems(inventories map[string]resolvedStackInventory) ([]umbrellaAvailabilityItem, error) {
	var items []umbrellaAvailabilityItem
	positions := map[string]int{}
	var bundles []umbrellaAvailabilityItem
	for _, spec := range stackInventorySpecs {
		listing, err := listUmbrellaArtifacts(inventories[spec.Key])
		if err != nil {
			return nil, err
		}
		for _, artifact := range listing.Artifacts {
			key := artifact.Type + "\x00" + artifact.Reference
			if position, ok := positions[key]; ok {
				items[position].required = items[position].required || artifact.Required
				items[position].stacks = append(items[position].stacks, listing.Stack)
				continue
			}
			item, err := umbrellaArtifactAvailabilityItem(artifact)
			if err != nil {
				return nil, err
			}
			item.stacks = []string{listing.Stack}
			positions[key] = len(items)
			items = append(items, item)
		}
		bundle, err := umbrellaBundleAvailabilityItem(listing.Stack, listing.Bundle)
		if err != nil {
			return nil, err
		}
		bundles = append(bundles, bundle)
	}
	return append(items, bundles...), nil
}

// umbrellaArtifactAvailabilityItem maps an NVCF artifact to its customer
// location. An NVCF artifact in any other location is an input error.
func umbrellaArtifactAvailabilityItem(artifact umbrellaNVCFArtifact) (umbrellaAvailabilityItem, error) {
	item := umbrellaAvailabilityItem{reference: artifact.Reference, required: artifact.Required}
	if path, ok := strings.CutPrefix(artifact.Repository, "nvcr.io/"); ok && artifact.Type == "container-image" {
		// Customers pull the pinned digest when the inventory has one, so
		// that is what must resolve; otherwise the tag.
		reference := artifact.Version
		if artifact.Digest != "" {
			reference = artifact.Digest
		}
		item.kind = availabilityImages
		item.check = func(client *customerCatalogClient) customerCheck { return client.checkImage(path, reference) }
		return item, nil
	}
	if path, ok := strings.CutPrefix(artifact.Repository, "https://helm.ngc.nvidia.com/"); ok && artifact.Type == "helm-chart" {
		// A release chart written with a double slash, such as
		// .../nvidia/nvcf//name, still validates and leaves a trailing slash
		// on the repository; the download path must not repeat it.
		path = strings.TrimSuffix(path, "/")
		item.kind = availabilityCharts
		item.check = func(client *customerCatalogClient) customerCheck {
			return client.checkChart(path, artifact.Name, artifact.Version)
		}
		return item, nil
	}
	// No stack ships an NVCF artifact elsewhere, such as an OCI chart, whose
	// customer location may differ from the classic Helm repository. Stop
	// rather than guess or report a registry problem. Add a check when a
	// stack ships one.
	return umbrellaAvailabilityItem{}, fmt.Errorf("umbrella availability cannot check %s: unsupported %s location", artifact.Reference, artifact.Type)
}

// umbrellaBundleAvailabilityItem maps a stack deployment bundle to its NGC
// resource in the customer org and team.
func umbrellaBundleAvailabilityItem(stack string, bundle umbrellaStackBundle) (umbrellaAvailabilityItem, error) {
	parts := strings.Split(bundle.Resource, "/")
	if len(parts) != 3 {
		return umbrellaAvailabilityItem{}, fmt.Errorf("umbrella availability cannot check bundle %s: want org/team/name", bundle.Resource)
	}
	return umbrellaAvailabilityItem{
		kind: availabilityBundles, reference: bundle.Resource + ":" + bundle.Version, required: true,
		stacks: []string{stack},
		check: func(client *customerCatalogClient) customerCheck {
			return client.checkBundle(parts[0], parts[1], parts[2], bundle.Version)
		},
	}, nil
}

func writeUmbrellaAvailabilityReport(out io.Writer, version string, items []umbrellaAvailabilityItem) error {
	var report strings.Builder
	fmt.Fprintf(&report, "## Umbrella %s customer availability\n", version)
	for _, kind := range availabilityKinds {
		counts := map[customerAvailability]int{}
		var rows []umbrellaAvailabilityItem
		for _, item := range items {
			if item.kind != kind {
				continue
			}
			counts[item.result.Status]++
			if item.result.Status != customerAvailable {
				rows = append(rows, item)
			}
		}
		total := counts[customerAvailable] + counts[customerMissing] + counts[customerCouldNotCheck]
		fmt.Fprintf(&report, "\n### %s\n\n%d items: %d available, %d missing, %d could not check\n",
			kind, total, counts[customerAvailable], counts[customerMissing], counts[customerCouldNotCheck])
		if len(rows) == 0 {
			continue
		}
		report.WriteString("\n| Artifact | Requirement | Stacks | Result |\n| --- | --- | --- | --- |\n")
		for _, item := range rows {
			requirement := "optional (warning)"
			if item.required {
				requirement = "required"
			}
			fmt.Fprintf(&report, "| `%s` | %s | %s | %s: %s |\n", markdownCell(item.reference), requirement,
				strings.Join(item.stacks, ", "), item.result.Status, markdownCell(item.result.Reason))
		}
	}
	_, err := io.WriteString(out, report.String())
	return err
}

// markdownCell keeps a value inside one table cell. Reasons can carry network
// error text, which may contain a pipe or a line break.
func markdownCell(value string) string {
	value = strings.NewReplacer("\r\n", " ", "\n", " ", "\r", " ").Replace(value)
	return strings.ReplaceAll(value, "|", "\\|")
}
