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

import { render, screen, within } from "@testing-library/react";
import { ReactFlow, type ReactFlowProps } from "@xyflow/react";
import { beforeEach, describe, expect, it } from "vitest";
import { mockReactFlow } from "~/testing/mockReactFlow";
import { TopologyControls } from "./TopologyControls";

function renderControls(props: ReactFlowProps) {
	render(
		<div style={{ height: 400, width: 400 }}>
			<ReactFlow {...props}>
				<TopologyControls />
			</ReactFlow>
		</div>,
	);
	const controls = screen.getByRole("group", { name: "Zoom controls" });
	return {
		zoomOut: within(controls).getByRole("button", { name: "Zoom out" }),
		zoomIn: within(controls).getByRole("button", { name: "Zoom in" }),
	};
}

describe("TopologyControls", () => {
	beforeEach(mockReactFlow);

	it("stops zooming out at the minimum zoom", () => {
		const { zoomOut, zoomIn } = renderControls({ minZoom: 1 });
		expect(zoomOut).toBeDisabled();
		expect(zoomIn).toBeEnabled();
	});

	it("stops zooming in at the maximum zoom", () => {
		const { zoomOut, zoomIn } = renderControls({ maxZoom: 1 });
		expect(zoomIn).toBeDisabled();
		expect(zoomOut).toBeEnabled();
	});
});
