/**
 * SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { beforeEach, describe, expect, it } from "vitest";
import { getGetClustersMockHandler } from "~/generated/api/clusters/clusters.msw";
import { getGetAllFunctionDeploymentsMockHandler } from "~/generated/api/function-deployment/function-deployment.msw";
import { getGetAllFunctionsMockHandler } from "~/generated/api/function-management/function-management.msw";
import { FunctionDtoStatus } from "~/generated/model/functionDtoStatus";
import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";
import { server } from "~/mocks/server";
import { mockReactFlow } from "~/testing/mockReactFlow";
import { renderWithRouter } from "~/testing/render";

const baseFn = {
	ncaId: "nca-1",
	versionId: "v-1",
	healthUri: "https://example.com/health",
	createdAt: "2026-01-01T00:00:00Z",
	functionType: "DEFAULT" as const,
	status: FunctionDtoStatus.ACTIVE,
};

function render() {
	return renderWithRouter({ initialLocation: "/" });
}

describe("Dashboard", () => {
	beforeEach(mockReactFlow);

	it("isolates a failed request to its panels and recovers on retry", async () => {
		const user = userEvent.setup();
		server.use(
			http.get(
				"/v1/si/accounts/:ncaId/clusters",
				() => new HttpResponse(null, { status: 500 }),
			),
		);
		render();

		expect(await screen.findByText("Failed to load data.")).toBeInTheDocument();
		expect(
			await screen.findByText("Failed to load clusters."),
		).toBeInTheDocument();
		expect(
			await screen.findByRole("link", { name: "Active deployments" }),
		).toBeInTheDocument();

		server.use(
			getGetClustersMockHandler([
				{
					clusterId: "gamma-ridge",
					clusterName: "gamma-ridge",
					status: GetClusterResponseStatus.READY,
				},
			]),
		);
		for (const retry of screen.getAllByRole("button", { name: "Retry" })) {
			await user.click(retry);
		}

		expect(
			await screen.findByRole("link", { name: /gamma-ridge/ }),
		).toBeInTheDocument();
		expect(
			screen.getByRole("link", { name: "Clusters need attention" }),
		).toBeInTheDocument();
	});

	describe("Stat panels", () => {
		it("counts clusters that need attention out of every cluster", async () => {
			server.use(
				getGetClustersMockHandler([
					{
						clusterName: "gamma-ridge",
						status: GetClusterResponseStatus.READY,
					},
					{
						clusterName: "kilo-reach",
						status: GetClusterResponseStatus.CORDON,
					},
					{
						clusterName: "tango-mesa",
						status: GetClusterResponseStatus.UNHEALTHY,
					},
					{
						clusterName: "sierra-lock",
						status: GetClusterResponseStatus.ABANDONED,
					},
				]),
			);
			render();

			const link = await screen.findByRole("link", {
				name: "Clusters need attention",
			});
			expect(link.previousElementSibling).toHaveTextContent(/^2\s*of 4$/);
			expect(decodeURIComponent(link.getAttribute("href") ?? "")).toContain(
				'{"id":"status","value":{"group":"issues"}}',
			);
		});

		it("counts active deployments", async () => {
			server.use(
				getGetAllFunctionsMockHandler({
					functions: [
						{
							...baseFn,
							id: "f1",
							name: "fn-1",
							status: FunctionDtoStatus.ACTIVE,
						},
						{
							...baseFn,
							id: "f2",
							name: "fn-2",
							status: FunctionDtoStatus.ACTIVE,
						},
						{
							...baseFn,
							id: "f3",
							name: "fn-3",
							status: FunctionDtoStatus.INACTIVE,
						},
					],
				}),
			);
			render();

			const link = await screen.findByRole("link", {
				name: "Active deployments",
			});
			expect(link.previousElementSibling).toHaveTextContent(/^2$/);
			expect(decodeURIComponent(link.getAttribute("href") ?? "")).toContain(
				`{"id":"status","value":["${FunctionDtoStatus.ACTIVE}"]}`,
			);
		});
	});

	describe("Compute Clusters", () => {
		it("shows every cluster in the topology", async () => {
			server.use(
				getGetClustersMockHandler([
					{
						clusterId: "gamma-ridge",
						clusterName: "gamma-ridge",
						region: "us-east-1",
					},
					{
						clusterId: "tango-mesa",
						clusterName: "tango-mesa",
						region: "us-west-1",
					},
				]),
			);
			render();

			expect(
				await screen.findByRole("link", { name: /gamma-ridge/ }),
			).toBeInTheDocument();
			expect(
				screen.getByRole("link", { name: /tango-mesa/ }),
			).toBeInTheDocument();
		});

		it("still shows control plane health when there are no clusters", async () => {
			server.use(getGetClustersMockHandler([]));
			render();

			expect(
				await screen.findByRole("button", { name: /components healthy/ }),
			).toBeInTheDocument();
			expect(
				screen.getByRole("link", { name: "Clusters need attention" }),
			).toBeInTheDocument();
		});
	});

	describe("RecentFunctionsList", () => {
		const baseDeployment = {
			deploymentId: "d-1",
			ncaId: "nca-1",
			functionStatus: FunctionDtoStatus.ACTIVE,
			createdAt: "2026-01-01T00:00:00Z",
			lastUpdatedAt: "2026-01-01T00:00:00Z",
			deploymentSpecifications: [],
		};

		it("shows empty state when there are no functions", async () => {
			server.use(
				getGetAllFunctionsMockHandler({ functions: [] }),
				getGetAllFunctionDeploymentsMockHandler({ deployments: [] }),
			);
			render();
			expect(
				await screen.findByText("No deployed functions yet"),
			).toBeInTheDocument();
		});

		it("shows only the 5 most recently updated functions", async () => {
			server.use(
				getGetAllFunctionsMockHandler({
					functions: [
						{ ...baseFn, id: "f1", name: "fn-oldest", versionId: "v-1" },
						{ ...baseFn, id: "f2", name: "fn-2", versionId: "v-2" },
						{ ...baseFn, id: "f3", name: "fn-3", versionId: "v-3" },
						{ ...baseFn, id: "f4", name: "fn-4", versionId: "v-4" },
						{ ...baseFn, id: "f5", name: "fn-5", versionId: "v-5" },
						{ ...baseFn, id: "f6", name: "fn-newest", versionId: "v-6" },
					],
				}),
				getGetAllFunctionDeploymentsMockHandler({
					deployments: [
						{
							...baseDeployment,
							functionId: "f1",
							functionVersionId: "v-1",
							functionName: "fn-oldest",
							lastUpdatedAt: "2026-01-01T00:00:00Z",
						},
						{
							...baseDeployment,
							functionId: "f2",
							functionVersionId: "v-2",
							functionName: "fn-2",
							lastUpdatedAt: "2026-01-02T00:00:00Z",
						},
						{
							...baseDeployment,
							functionId: "f3",
							functionVersionId: "v-3",
							functionName: "fn-3",
							lastUpdatedAt: "2026-01-03T00:00:00Z",
						},
						{
							...baseDeployment,
							functionId: "f4",
							functionVersionId: "v-4",
							functionName: "fn-4",
							lastUpdatedAt: "2026-01-04T00:00:00Z",
						},
						{
							...baseDeployment,
							functionId: "f5",
							functionVersionId: "v-5",
							functionName: "fn-5",
							lastUpdatedAt: "2026-01-05T00:00:00Z",
						},
						{
							...baseDeployment,
							functionId: "f6",
							functionVersionId: "v-6",
							functionName: "fn-newest",
							lastUpdatedAt: "2026-01-06T00:00:00Z",
						},
					],
				}),
			);
			render();
			expect(await screen.findByText("fn-newest")).toBeInTheDocument();
			expect(screen.queryByText("fn-oldest")).not.toBeInTheDocument();
		});

		it("renders function name as a link to the function detail page", async () => {
			server.use(
				getGetAllFunctionsMockHandler({
					functions: [
						{ ...baseFn, id: "f1", name: "my-function", versionId: "v-1" },
					],
				}),
				getGetAllFunctionDeploymentsMockHandler({
					deployments: [
						{
							...baseDeployment,
							functionId: "f1",
							functionVersionId: "v-1",
							functionName: "my-function",
							lastUpdatedAt: "2026-01-01T00:00:00Z",
						},
					],
				}),
			);
			render();
			const link = await screen.findByRole("link", { name: "my-function" });
			expect(link).toHaveAttribute("href", "/functions/f1/versions/v-1");
		});

		it("shows instance types from deployment specifications", async () => {
			server.use(
				getGetAllFunctionsMockHandler({
					functions: [
						{ ...baseFn, id: "f1", name: "fn-with-gpu", versionId: "v-1" },
					],
				}),
				getGetAllFunctionDeploymentsMockHandler({
					deployments: [
						{
							...baseDeployment,
							functionId: "f1",
							functionVersionId: "v-1",
							functionName: "fn-with-gpu",
							deploymentSpecifications: [
								{
									gpu: "A100",
									backend: "AWS",
									instanceType: "A100.80GB.1x",
									maxInstances: 1,
									minInstances: 1,
								},
								{
									gpu: "H100",
									backend: "AWS",
									instanceType: "H100.80GB.2x",
									maxInstances: 1,
									minInstances: 1,
								},
							],
						},
					],
				}),
			);
			render();
			expect(await screen.findByText("A100.80GB.1x")).toBeInTheDocument();
			expect(screen.getByText("H100.80GB.2x")).toBeInTheDocument();
		});

		it("deduplicates repeated instance types", async () => {
			server.use(
				getGetAllFunctionsMockHandler({
					functions: [
						{ ...baseFn, id: "f1", name: "fn-dup", versionId: "v-1" },
					],
				}),
				getGetAllFunctionDeploymentsMockHandler({
					deployments: [
						{
							...baseDeployment,
							functionId: "f1",
							functionVersionId: "v-1",
							functionName: "fn-dup",
							deploymentSpecifications: [
								{
									gpu: "A100",
									backend: "AWS",
									instanceType: "A100.80GB.1x",
									maxInstances: 1,
									minInstances: 1,
								},
								{
									gpu: "A100",
									backend: "GCP",
									instanceType: "A100.80GB.1x",
									maxInstances: 1,
									minInstances: 1,
								},
							],
						},
					],
				}),
			);
			render();
			await screen.findByText("fn-dup");
			expect(screen.getAllByText("A100.80GB.1x")).toHaveLength(1);
		});

		it("shows function tags", async () => {
			server.use(
				getGetAllFunctionsMockHandler({
					functions: [
						{
							...baseFn,
							id: "f1",
							name: "fn-tagged",
							versionId: "v-1",
							tags: ["llm", "inference"],
						},
					],
				}),
				getGetAllFunctionDeploymentsMockHandler({
					deployments: [
						{
							...baseDeployment,
							functionId: "f1",
							functionVersionId: "v-1",
							functionName: "fn-tagged",
							lastUpdatedAt: "2026-01-01T00:00:00Z",
						},
					],
				}),
			);
			render();
			expect(await screen.findByText("llm")).toBeInTheDocument();
			expect(screen.getByText("inference")).toBeInTheDocument();
		});
	});
});
