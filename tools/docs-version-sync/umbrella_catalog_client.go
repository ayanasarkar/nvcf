// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// customerAvailability is the outcome of one customer catalog check.
type customerAvailability string

const (
	customerAvailable     customerAvailability = "available"
	customerMissing       customerAvailability = "missing"
	customerCouldNotCheck customerAvailability = "could not check"
)

type customerCheck struct {
	Status customerAvailability
	Reason string
}

// customerCatalogEndpoints are the customer-facing NGC services. Tests point
// all three at one local server.
//
// At run time the defaults reach live NGC hosts. That is the purpose of the
// check; an outage or a blocked host shows up as could-not-check items, which
// enforce mode treats as failures for required artifacts.
type customerCatalogEndpoints struct {
	Registry string
	Charts   string
	API      string
}

var defaultCustomerCatalogEndpoints = customerCatalogEndpoints{
	Registry: "https://nvcr.io",
	Charts:   "https://helm.ngc.nvidia.com",
	API:      "https://api.ngc.nvidia.com",
}

// customerCatalogMaxRetries bounds retries of rate-limited, server and network
// failures. NGC rate-limits per account, and one transient 429 must not fail
// an umbrella promotion; persistent failures still surface as could not check.
const customerCatalogMaxRetries = 3

// customerCatalogMaxJSONBytes bounds token, manifest, and resource bodies.
// Real ones are a few kilobytes; a larger body is cut off, fails to parse,
// and is reported as could not check rather than read without limit.
const customerCatalogMaxJSONBytes = 4 << 20

// customerRetryAfterCap bounds a server-requested wait so that a long
// Retry-After cannot stall a release workflow; the retry budget still ends
// in could not check.
const customerRetryAfterCap = time.Minute

const registryManifestAccept = "application/vnd.oci.image.index.v1+json," +
	"application/vnd.docker.distribution.manifest.list.v2+json," +
	"application/vnd.oci.image.manifest.v1+json," +
	"application/vnd.docker.distribution.manifest.v2+json"

// customerCatalogClient reads the customer catalog with a pull-only account.
// It only sends GET requests.
type customerCatalogClient struct {
	client    *http.Client
	endpoints customerCatalogEndpoints
	key       string
	sleep     func(time.Duration)
}

type customerResponse struct {
	status int
	header http.Header
	body   []byte
}

// get sends one GET, retrying 429, 5xx and network failures. It returns the
// response, or a non-empty reason when no usable answer arrived after every
// retry. A response with any other status is returned for the caller to
// classify.
func (c *customerCatalogClient) get(target, authorization, accept string, keepBody bool) (customerResponse, string) {
	for attempt := 0; ; attempt++ {
		response, retryAfter, err := c.send(target, authorization, accept, keepBody)
		var failure string
		switch {
		case err != nil:
			failure = "network error: " + err.Error()
		case response.status == http.StatusTooManyRequests || response.status >= 500:
			failure = fmt.Sprintf("HTTP %d", response.status)
		default:
			return response, ""
		}
		if attempt == customerCatalogMaxRetries {
			return customerResponse{}, fmt.Sprintf("%s after %d retries", failure, customerCatalogMaxRetries)
		}
		delay := time.Duration(1<<attempt) * time.Second
		if retryAfter > 0 {
			delay = retryAfter
		}
		c.sleep(delay)
	}
}

func (c *customerCatalogClient) send(target, authorization, accept string, keepBody bool) (customerResponse, time.Duration, error) {
	request, err := http.NewRequest(http.MethodGet, target, nil)
	if err != nil {
		return customerResponse{}, 0, err
	}
	if authorization != "" {
		request.Header.Set("Authorization", authorization)
	}
	if accept != "" {
		request.Header.Set("Accept", accept)
	}
	response, err := c.client.Do(request)
	if err != nil {
		var urlError *url.Error
		if errors.As(err, &urlError) {
			// The URL carries no credential; drop it to keep reports short.
			err = urlError.Err
		}
		return customerResponse{}, 0, err
	}
	defer response.Body.Close()
	result := customerResponse{status: response.StatusCode, header: response.Header}
	if keepBody {
		result.body, err = io.ReadAll(io.LimitReader(response.Body, customerCatalogMaxJSONBytes))
	} else {
		// Reading the whole body proves the artifact downloads, not only
		// that its metadata exists.
		_, err = io.Copy(io.Discard, response.Body)
	}
	if err != nil {
		return customerResponse{}, 0, err
	}
	return result, retryAfterDelay(response), nil
}

// retryAfterDelay reads Retry-After on a 429 in either of its forms, delay
// seconds or an HTTP date. Zero means use the default backoff.
func retryAfterDelay(response *http.Response) time.Duration {
	if response.StatusCode != http.StatusTooManyRequests {
		return 0
	}
	value := strings.TrimSpace(response.Header.Get("Retry-After"))
	delay := time.Duration(0)
	if seconds, err := strconv.Atoi(value); err == nil {
		delay = time.Duration(seconds) * time.Second
	} else if date, err := http.ParseTime(value); err == nil {
		delay = time.Until(date)
	}
	if delay <= 0 {
		return 0
	}
	return min(delay, customerRetryAfterCap)
}

func (c *customerCatalogClient) basicAuthorization() string {
	return "Basic " + base64.StdEncoding.EncodeToString([]byte("$oauthtoken:"+c.key))
}

// customerImagePlatforms are the platforms NVCF self-managed images are
// published for, the pair the multi-platform oci.pull base images in
// MODULE.bazel declare.
// Stack inventories carry no platform data, so the pair applies to every NVCF
// image. Matching is exact except that an arm64 entry without a variant
// counts as arm64/v8 (see checkImage). tools/ci/check-oci-pins
// missing_platforms stays fully exact because rules_oci compares platform
// strings at pin time; this check follows how customers pull.
var customerImagePlatforms = []string{"linux/amd64", "linux/arm64/v8"}

// checkImage confirms that customers can pull an image for every platform in
// customerImagePlatforms and that every listed platform manifest is readable.
// path is the repository under nvcr.io, such as nvidia/nvcf/nvca, and
// reference is the tag or digest customers pull.
func (c *customerCatalogClient) checkImage(path, reference string) customerCheck {
	token, check := c.registryToken(path)
	if check.Status != "" {
		return check
	}
	base := c.endpoints.Registry + "/v2/" + path + "/manifests/"
	response, check := c.readManifest(base+reference, token, "")
	if check.Status != "" {
		return check
	}
	var document struct {
		Manifests []struct {
			Digest   string `json:"digest"`
			Platform struct {
				OS           string `json:"os"`
				Architecture string `json:"architecture"`
				Variant      string `json:"variant"`
			} `json:"platform"`
		} `json:"manifests"`
	}
	if err := json.Unmarshal(response.body, &document); err != nil {
		return customerCheck{customerCouldNotCheck, "manifest is not valid JSON"}
	}
	// A single-platform manifest has no manifests list, so it cannot serve
	// both required platforms.
	if document.Manifests == nil {
		return customerCheck{customerMissing, "not a multi-platform index"}
	}
	type platformManifest struct{ platform, digest string }
	var children []platformManifest
	listed := map[string]bool{}
	for _, child := range document.Manifests {
		platform := child.Platform.OS + "/" + child.Platform.Architecture
		if child.Platform.Variant != "" {
			platform += "/" + child.Platform.Variant
		}
		// Build attestations are listed with an unknown platform. They are
		// not runnable images, and customers never pull them directly.
		if platform == "unknown/unknown" {
			continue
		}
		// By convention an arm64 entry without a variant is arm64/v8, and
		// containerd and Docker select it for linux/arm64/v8 pulls, so it
		// serves those customers. Every other platform matches exactly. The
		// child label below keeps the platform as the index lists it.
		if child.Platform.Architecture == "arm64" && child.Platform.Variant == "" {
			listed[platform+"/v8"] = true
		} else {
			listed[platform] = true
		}
		children = append(children, platformManifest{platform, child.Digest})
	}
	var missing []string
	for _, platform := range customerImagePlatforms {
		if !listed[platform] {
			missing = append(missing, platform)
		}
	}
	if len(missing) > 0 {
		return customerCheck{customerMissing, "missing platforms: " + strings.Join(missing, ", ")}
	}
	for _, child := range children {
		if _, check := c.readManifest(base+child.digest, token, child.platform+": "); check.Status != "" {
			return check
		}
	}
	return customerCheck{Status: customerAvailable}
}

// readManifest returns the manifest body, or a non-empty check when it is not
// available. label prefixes the reason, such as the platform of a child.
func (c *customerCatalogClient) readManifest(target, token, label string) (customerResponse, customerCheck) {
	response, reason := c.get(target, "Bearer "+token, registryManifestAccept, true)
	check := classifyCustomerResponse(response, reason)
	if check.Status == customerAvailable {
		return response, customerCheck{}
	}
	check.Reason = label + check.Reason
	return response, check
}

// registryToken asks nvcr.io for a pull token. nvcr.io answers HTTP 200 for
// a valid key even when the account cannot pull the repository, whether the
// repository does not exist or has no external pull grant; the token then
// carries no pull access. Both mean customers cannot pull, so an empty grant
// counts as missing. Only a rejected key is a could-not-check answer.
func (c *customerCatalogClient) registryToken(path string) (string, customerCheck) {
	query := url.Values{"service": {"nvcr.io"}, "scope": {"repository:" + path + ":pull"}}
	response, reason := c.get(c.endpoints.Registry+"/proxy_auth?"+query.Encode(), c.basicAuthorization(), "", true)
	switch {
	case reason != "":
		return "", customerCheck{customerCouldNotCheck, "token: " + reason}
	case response.status != http.StatusOK:
		return "", customerCheck{customerCouldNotCheck, fmt.Sprintf("token: HTTP %d", response.status)}
	}
	var body struct {
		Token string `json:"token"`
	}
	if err := json.Unmarshal(response.body, &body); err != nil || body.Token == "" {
		return "", customerCheck{customerCouldNotCheck, "token: response has no token"}
	}
	granted, err := registryTokenGrantsPull(body.Token, path)
	if err != nil {
		return "", customerCheck{customerCouldNotCheck, "token: " + err.Error()}
	}
	if !granted {
		return "", customerCheck{customerMissing, "no pull grant"}
	}
	return body.Token, customerCheck{}
}

func registryTokenGrantsPull(token, repository string) (bool, error) {
	parts := strings.Split(token, ".")
	if len(parts) != 3 {
		return false, fmt.Errorf("token is not a JWT")
	}
	payload, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return false, fmt.Errorf("token payload is not base64url")
	}
	var claims struct {
		Access []struct {
			Type    string   `json:"type"`
			Name    string   `json:"name"`
			Actions []string `json:"actions"`
		} `json:"access"`
	}
	if err := json.Unmarshal(payload, &claims); err != nil {
		return false, fmt.Errorf("token payload is not JSON")
	}
	for _, access := range claims.Access {
		if access.Type == "repository" && access.Name == repository {
			for _, action := range access.Actions {
				if action == "pull" {
					return true, nil
				}
			}
		}
	}
	return false, nil
}

// checkChart downloads a chart package from the classic NGC Helm repository.
// path is the repository under helm.ngc.nvidia.com, such as nvidia/nvcf.
func (c *customerCatalogClient) checkChart(path, name, version string) customerCheck {
	target := c.endpoints.Charts + "/" + path + "/charts/" + name + "-" + version + ".tgz"
	return classifyCustomerResponse(c.get(target, c.basicAuthorization(), "", false))
}

// bundleUploadComplete is the NGC resource version status once every file is
// uploaded. A version exists, and its lookup answers 200, from the moment it
// is created; the NGC CLI refuses `ngc registry resource download-version`
// until the status reaches this value, so customers cannot use it before.
const bundleUploadComplete = "UPLOAD_COMPLETE"

// checkBundle looks up a stack deployment bundle as an NGC resource version
// and requires its upload to be complete. Only recipeVersion.status is read;
// malware scan state and file counts are not checked.
func (c *customerCatalogClient) checkBundle(org, team, name, version string) customerCheck {
	target := fmt.Sprintf("%s/v2/org/%s/team/%s/resources/%s/versions/%s", c.endpoints.API, org, team, name, version)
	response, reason := c.get(target, "Bearer "+c.key, "application/json", true)
	check := classifyCustomerResponse(response, reason)
	if check.Status != customerAvailable {
		return check
	}
	var body struct {
		RecipeVersion struct {
			Status string `json:"status"`
		} `json:"recipeVersion"`
	}
	if err := json.Unmarshal(response.body, &body); err != nil || body.RecipeVersion.Status == "" {
		return customerCheck{customerCouldNotCheck, "response has no upload status"}
	}
	if body.RecipeVersion.Status != bundleUploadComplete {
		return customerCheck{customerMissing, "upload status " + body.RecipeVersion.Status}
	}
	return check
}

func classifyCustomerResponse(response customerResponse, reason string) customerCheck {
	switch {
	case reason != "":
		return customerCheck{customerCouldNotCheck, reason}
	case response.status == http.StatusOK:
		return customerCheck{Status: customerAvailable}
	case response.status == http.StatusNotFound:
		return customerCheck{customerMissing, "HTTP 404"}
	default:
		// Other statuses, including 401 or 403 after the registry granted
		// pull, are not an answer about the artifact.
		return customerCheck{customerCouldNotCheck, fmt.Sprintf("HTTP %d", response.status)}
	}
}
