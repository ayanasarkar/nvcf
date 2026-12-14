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

import type { QueryClient } from "@tanstack/react-query";
import { createRootRouteWithContext } from "@tanstack/react-router";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";
import { ClusterTopology } from "~/features/clusters/components/topology/ClusterTopology";
import {
	getGetClusterForNcaIdAndClusterIdResponseMock,
	getGetClustersMockHandler,
} from "~/generated/api/clusters/clusters.msw";
import { getGetControlPlaneStatusMockHandler } from "~/generated/api/control-plane/control-plane.msw";
import type { GetClusterResponse } from "~/generated/model/getClusterResponse";
import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";
import { server } from "~/mocks/server";
import { mockReactFlow } from "~/testing/mockReactFlow";
import { renderWithRouter } from "~/testing/render";

const { READY, CORDON, NOT_READY, UNHEALTHY, ABANDONED } =
	GetClusterResponseStatus;

function renderTopology(clusters: GetClusterResponse[]) {
	const routeTree = createRootRouteWithContext<{
		queryClient: QueryClient;
	}>()({
		component: () => (
			<div style={{ height: 800, width: 1200 }}>
				<ClusterTopology clusters={clusters} ncaId="nca-1" />
			</div>
		),
	});
	renderWithRouter({ routeTree });
}

describe("ClusterTopology", () => {
	beforeEach(mockReactFlow);

	it("shows regions alphabetically", async () => {
		renderTopology([
			getGetClusterForNcaIdAndClusterIdResponseMock({ region: "us-west-1" }),
			getGetClusterForNcaIdAndClusterIdResponseMock({ region: "ap-south-1" }),
			getGetClusterForNcaIdAndClusterIdResponseMock({ region: "us-east-1" }),
		]);
		await waitFor(() => {
			expect(screen.getAllByRole("heading", { level: 3 })).toEqual([
				screen.getByRole("heading", { name: "ap-south-1" }),
				screen.getByRole("heading", { name: "us-east-1" }),
				screen.getByRole("heading", { name: "us-west-1" }),
			]);
		});
	});

	it("splits a region into needs attention and no issues, most severe first", async () => {
		const region = "us-west-1";
		renderTopology([
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "india-pulse",
				region,
				status: READY,
			}),
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "tango-mesa",
				region,
				status: UNHEALTHY,
			}),
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "gamma-ridge",
				region,
				status: READY,
			}),
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "kilo-reach",
				region,
				status: CORDON,
			}),
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "sierra-lock",
				region,
				status: ABANDONED,
			}),
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "cascade-prime",
				region,
				status: NOT_READY,
			}),
		]);
		expect(await screen.findAllByRole("heading", { level: 4 })).toEqual([
			screen.getByRole("heading", { name: "Needs attention" }),
			screen.getByRole("heading", { name: "No issues" }),
		]);
		const link = (name: string) =>
			screen.getByRole("link", { name: new RegExp(name) });
		const [needsAttention, noIssues] = screen.getAllByRole("list");
		expect(within(needsAttention).getAllByRole("link")).toEqual([
			link("sierra-lock"),
			link("tango-mesa"),
		]);
		expect(within(noIssues).getAllByRole("link")).toEqual([
			link("cascade-prime"),
			link("kilo-reach"),
			link("india-pulse"),
			link("gamma-ridge"),
		]);
	});

	it("links each cluster to its detail page", async () => {
		renderTopology([
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterId: "sierra-lock",
				clusterName: "sierra-lock",
			}),
		]);
		expect(
			await screen.findByRole("link", { name: /sierra-lock/ }),
		).toHaveAttribute("href", "/clusters/sierra-lock");
	});

	it("shows control plane health on its card and in its details", async () => {
		const user = userEvent.setup();
		server.use(
			getGetControlPlaneStatusMockHandler([
				{
					componentName: "nats",
					namespace: "nats-system",
					status: "healthy",
					timestamp: "2026-12-08T00:00:00Z",
				},
				{
					componentName: "ess-api",
					namespace: "ess",
					status: "unhealthy",
					timestamp: "2026-12-08T00:00:00Z",
				},
			]),
		);
		renderTopology([getGetClusterForNcaIdAndClusterIdResponseMock()]);

		const card = await screen.findByRole("button", {
			name: /1\/2 components healthy/,
		});
		await user.tab();
		expect(card).toHaveFocus();
		await user.keyboard("{Enter}");
		const panel = await screen.findByRole("dialog", { name: "Control Plane" });

		expect(within(panel).getByText("1 of 2 healthy")).toBeInTheDocument();
		const [nats, essApi] = within(panel).getAllByRole("listitem");
		expect(nats).toHaveTextContent(/nats, healthy/);
		expect(essApi).toHaveTextContent(/ess-api, unhealthy/);
	});

	it("counts every cluster and region the control plane serves, not only the ones shown", async () => {
		const user = userEvent.setup();
		const clusters = [
			getGetClusterForNcaIdAndClusterIdResponseMock({ region: "us-east-1" }),
			getGetClusterForNcaIdAndClusterIdResponseMock({ region: "us-east-1" }),
			getGetClusterForNcaIdAndClusterIdResponseMock({ region: "us-west-1" }),
		];
		server.use(getGetClustersMockHandler(clusters));
		renderTopology(clusters.slice(0, 1));

		await screen.findByRole("button", { name: /components healthy/ });
		await user.tab();
		await user.keyboard("{Enter}");

		expect(
			within(
				await screen.findByRole("dialog", { name: "Control Plane" }),
			).getByText("3 clusters across 2 regions"),
		).toBeInTheDocument();
	});

	it("previews each cluster's GPU usage", async () => {
		renderTopology([
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "gamma-ridge",
				gpuUsage: { H100: { capacity: 8, available: 3 } },
			}),
		]);
		expect(await screen.findByText("5/8 GPUs")).toBeInTheDocument();
	});

	it("summarizes GPUs for ready and maintenance clusters", async () => {
		renderTopology([
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "gamma-ridge",
				status: READY,
				gpuUsage: {
					H100: { capacity: 8, available: 3 },
					A100: { capacity: 2, available: 0 },
				},
			}),
			getGetClusterForNcaIdAndClusterIdResponseMock({
				clusterName: "kilo-reach",
				status: CORDON,
				gpuUsage: { H100: { capacity: 2, available: 2 } },
			}),
		]);
		expect(
			await screen.findByRole("link", { name: /gamma-ridge/ }),
		).toHaveAccessibleName(/Ready, 10 GPUs • 3 available/);
		expect(
			screen.getByRole("link", { name: /kilo-reach/ }),
		).toHaveAccessibleName(/Maintenance • 2 GPUs/);
	});
});
