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

import { ButtonGroup } from "@nvidia/foundations-react-core";
import {
	type FitViewOptions,
	Panel,
	useOptionsStore,
	useReactFlow,
	useViewportStore,
} from "@xyflow/react";
import { Maximize, Minus, Plus } from "lucide-react";

type TopologyControlsProps = {
	fitViewOptions?: FitViewOptions;
};

export function TopologyControls({ fitViewOptions }: TopologyControlsProps) {
	const { zoomIn, zoomOut, fitView } = useReactFlow();
	const minZoom = useOptionsStore((s) => s.minZoom);
	const maxZoom = useOptionsStore((s) => s.maxZoom);
	const minZoomReached = useViewportStore((s) => s.transform[2] <= minZoom);
	const maxZoomReached = useViewportStore((s) => s.transform[2] >= maxZoom);

	return (
		<Panel position="bottom-right">
			<ButtonGroup
				aria-label="Zoom controls"
				items={[
					{
						"aria-label": "Zoom out",
						children: <Minus size="1em" />,
						disabled: minZoomReached,
						key: "zoom-out",
						onClick: () => zoomOut(),
					},
					{
						"aria-label": "Zoom in",
						children: <Plus size="1em" />,
						disabled: maxZoomReached,
						key: "zoom-in",
						onClick: () => zoomIn(),
					},
					{
						"aria-label": "Fit view",
						children: <Maximize size="1em" />,
						key: "fit-view",
						onClick: () => fitView(fitViewOptions),
					},
				]}
				kind="secondary"
				role="group"
				size="small"
			/>
		</Panel>
	);
}
