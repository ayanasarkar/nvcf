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

import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { delay, HttpResponse, http } from "msw";
import { beforeEach, describe, expect, it } from "vitest";
import {
	getGetClusterForNcaIdAndClusterIdResponseMock,
	getGetClustersMockHandler,
} from "~/generated/api/clusters/clusters.msw";
import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";
import { server } from "~/mocks/server";
import { mockReactFlow } from "~/testing/mockReactFlow";
import { renderWithRouter } from "~/testing/render";

describe("ClustersList", () => {
	beforeEach(mockReactFlow);

	it("renders a list of clusters", async () => {
		server.use(
			getGetClustersMockHandler([
				{
					clusterName: "cluster-1",
					status: GetClusterResponseStatus.READY,
					region: "us-east-1",
					gpus: [{ name: "NVIDIA A100" }],
				},
			]),
		);

		renderWithRouter({
			initialLocation: "/clusters",
		});

		expect(
			await screen.findByRole("link", { name: /cluster-1/ }),
		).toBeInTheDocument();
	});

	it("shows empty state when no clusters are returned", async () => {
		server.use(getGetClustersMockHandler([]));

		renderWithRouter({
			initialLocation: "/clusters",
		});

		expect(await screen.findByText("No data")).toBeInTheDocument();
	});

	describe("status groups", () => {
		const clusters = [
			{ clusterName: "gamma-ridge", status: GetClusterResponseStatus.READY },
			{ clusterName: "kilo-reach", status: GetClusterResponseStatus.CORDON },
			{ clusterName: "tango-mesa", status: GetClusterResponseStatus.UNHEALTHY },
			{
				clusterName: "sierra-lock",
				status: GetClusterResponseStatus.ABANDONED,
			},
		];
		const link = (name: string) =>
			screen.queryByRole("link", { name: new RegExp(name) });

		it("narrows to No Contact and Unavailable clusters under Issues", async () => {
			const user = userEvent.setup();
			server.use(getGetClustersMockHandler(clusters));
			renderWithRouter({ initialLocation: "/clusters" });

			await user.click(
				await screen.findByRole("button", { name: /Issues\s*2/ }),
			);

			expect(
				await screen.findByRole("link", { name: /tango-mesa/ }),
			).toBeInTheDocument();
			expect(link("sierra-lock")).toBeInTheDocument();
			expect(link("gamma-ridge")).not.toBeInTheDocument();
			expect(link("kilo-reach")).not.toBeInTheDocument();
			expect(
				screen.getByRole("menuitemcheckbox", { name: /^No Contact/ }),
			).toBeInTheDocument();
			expect(
				screen.getByRole("menuitemcheckbox", { name: /^Unavailable/ }),
			).toBeInTheDocument();
			expect(
				screen.queryByRole("menuitemcheckbox", { name: /^Ready/ }),
			).not.toBeInTheDocument();
		});

		it("applies a status filter from a dashboard link", async () => {
			server.use(getGetClustersMockHandler(clusters));
			const filters = encodeURIComponent(
				JSON.stringify([{ id: "status", value: ["Ready"] }]),
			);
			renderWithRouter({ initialLocation: `/clusters?filters=${filters}` });

			expect(
				await screen.findByRole("link", { name: /gamma-ridge/ }),
			).toBeInTheDocument();
			expect(link("tango-mesa")).not.toBeInTheDocument();
			expect(screen.getByRole("button", { name: /All/ })).toHaveAttribute(
				"aria-pressed",
				"true",
			);
		});
	});

	describe("topology view", () => {
		it("shows every cluster in the topology and one page in the list", async () => {
			const user = userEvent.setup();
			server.use(
				getGetClustersMockHandler(
					Array.from({ length: 12 }, (_, i) =>
						getGetClusterForNcaIdAndClusterIdResponseMock({
							clusterId: `cluster-${i + 1}`,
							clusterName: `cluster-${i + 1}`,
							region: "us-east-1",
							status: GetClusterResponseStatus.READY,
						}),
					),
				),
			);
			renderWithRouter({ initialLocation: "/clusters" });

			await waitFor(() =>
				expect(screen.getAllByRole("link", { name: /^cluster-/ })).toHaveLength(
					12,
				),
			);
			await user.click(screen.getByRole("radio", { name: "List View" }));

			expect(await screen.findByRole("table")).toBeInTheDocument();
			expect(screen.getAllByRole("link", { name: /^cluster-/ })).toHaveLength(
				10,
			);
		});
	});

	it("keeps the page usable when the control plane fails", async () => {
		const user = userEvent.setup();
		server.use(
			http.get(
				"/v1/control-plane",
				() => new HttpResponse(null, { status: 500 }),
			),
		);
		renderWithRouter({ initialLocation: "/clusters" });

		expect(
			await screen.findByText("Failed to load topology."),
		).toBeInTheDocument();

		await user.click(screen.getByRole("radio", { name: "List View" }));

		expect(await screen.findByRole("table")).toBeInTheDocument();
	});

	it("shows the page while the control plane is still loading", async () => {
		const user = userEvent.setup();
		server.use(http.get("/v1/control-plane", () => delay("infinite")));
		renderWithRouter({ initialLocation: "/clusters" });

		await user.click(await screen.findByRole("radio", { name: "List View" }));

		expect(await screen.findByRole("table")).toBeInTheDocument();
	});

	it("shows error state when the API fails", async () => {
		server.use(
			http.get(
				"/v1/si/accounts/:ncaId/clusters",
				() => new HttpResponse(null, { status: 500 }),
			),
		);

		renderWithRouter({
			initialLocation: "/clusters",
		});

		expect(
			await screen.findByRole("button", { name: /try again/i }),
		).toBeInTheDocument();
	});
});
