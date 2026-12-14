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

import { Legend } from "@nvidia/foundations-react-core";
import {
	type Edge,
	type EdgeTypes,
	type NodeTypes,
	Panel,
	Position,
	ReactFlow,
} from "@xyflow/react";
import { groupBy, sortBy } from "lodash-es";
import { useMemo, useState } from "react";
import { TopologyControls } from "~/components/Topology/TopologyControls";
import { WaypointEdge } from "~/components/Topology/WaypointEdge";
import { getStatusDisplay } from "~/features/clusters/components/StatusBadge";
import {
	clusterIssueStatuses,
	clusterStatuses,
} from "~/features/clusters/constants";
import type { GetClusterResponse } from "~/generated/model/getClusterResponse";
import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";
import { ControlPlaneCard, type ControlPlaneNode } from "./ControlPlaneCard";
import { RegionCard, type RegionNode } from "./RegionCard";
import { SelectClusterContext } from "./SelectClusterContext";

const CONTROL_PLANE_WIDTH = 250;
const REGION_WIDTH = 298;
const REGION_GAP = 32;
const REGION_Y = 147;

const fitViewOptions = { maxZoom: 1 };

const nodeTypes = {
	controlPlane: ControlPlaneCard,
	region: RegionCard,
} satisfies NodeTypes;

const edgeTypes = { waypoint: WaypointEdge } satisfies EdgeTypes;

const legendItems = [
	GetClusterResponseStatus.ABANDONED,
	GetClusterResponseStatus.UNHEALTHY,
	GetClusterResponseStatus.NOT_READY,
	GetClusterResponseStatus.CORDON,
	GetClusterResponseStatus.READY,
].map((status) => {
	const { color, icon: Icon, label } = getStatusDisplay(status);
	return {
		children: label,
		color: `var(--text-color-accent-${color})`,
		slotIndicator: <Icon size={12} />,
	};
});

export function ClusterTopology({
	ncaId,
	clusters,
}: {
	ncaId: string;
	clusters: GetClusterResponse[];
}) {
	const [selectedClusterId, setSelectedClusterId] = useState<string>();
	const { nodes, controlPlane, regions } = useMemo(() => {
		const sorted = sortBy(clusters, [
			(c) => c.region,
			(c) =>
				-clusterStatuses.findIndex(
					(s) => s === (c.status ?? GetClusterResponseStatus.NOT_READY),
				),
		]);
		const groups = Object.entries(groupBy(sorted, (c) => c.region ?? ""));
		const centerX =
			(groups.length * (REGION_WIDTH + REGION_GAP) - REGION_GAP) / 2;
		const regions = groups.map(([region, regionClusters], i): RegionNode => {
			const x = i * (REGION_WIDTH + REGION_GAP);
			return {
				id: `region-${region}`,
				type: "region",
				position: { x, y: REGION_Y },
				style: { width: REGION_WIDTH },
				data: {
					name: region,
					clusters: regionClusters,
					color: getStatusDisplay(
						regionClusters[0]?.status ?? GetClusterResponseStatus.NOT_READY,
					).color,
					handleSide:
						x + REGION_WIDTH / 2 <= centerX ? Position.Right : Position.Left,
				},
			};
		});
		const controlPlane: ControlPlaneNode = {
			id: "control-plane",
			type: "controlPlane",
			position: { x: centerX, y: 0 },
			origin: [0.5, 0],
			style: { width: CONTROL_PLANE_WIDTH },
			data: { ncaId },
		};
		return { nodes: [controlPlane, ...regions], controlPlane, regions };
	}, [clusters, ncaId]);

	const edges = useMemo(() => {
		const selectedRegion =
			selectedClusterId === undefined
				? undefined
				: regions.find(({ data }) =>
						data.clusters.some((c) => c.clusterId === selectedClusterId),
					);
		const selectedCluster = selectedRegion?.data.clusters.find(
			(c) => c.clusterId === selectedClusterId,
		);
		return regions.map(
			({
				id,
				position,
				data: { clusters, handleSide },
			}): Edge | WaypointEdge => {
				const isSelected = id === selectedRegion?.id;
				const shown =
					isSelected && selectedCluster ? [selectedCluster] : clusters;
				return {
					id: `control-plane-${id}`,
					source: controlPlane.id,
					target: id,
					targetHandle: isSelected ? selectedClusterId : "region",
					hidden: selectedRegion !== undefined && !isSelected,
					...(isSelected && {
						type: "waypoint",
						zIndex: 1,
						data: {
							waypoint: {
								x:
									handleSide === Position.Right
										? position.x + REGION_WIDTH + REGION_GAP / 2
										: position.x - REGION_GAP / 2,
								y: REGION_Y - REGION_GAP / 2,
							},
						},
					}),
					style: {
						stroke: `var(--border-color-accent-${
							getStatusDisplay(
								shown[0]?.status ?? GetClusterResponseStatus.NOT_READY,
							).color
						})`,
						strokeDasharray: shown.some((c) =>
							clusterIssueStatuses.some((s) => s === c.status),
						)
							? "4 4"
							: undefined,
					},
				};
			},
		);
	}, [regions, controlPlane, selectedClusterId]);

	return (
		<SelectClusterContext value={setSelectedClusterId}>
			<ReactFlow
				edges={edges}
				edgesFocusable={false}
				edgeTypes={edgeTypes}
				elementsSelectable={false}
				fitView
				fitViewOptions={fitViewOptions}
				nodes={nodes}
				nodesConnectable={false}
				nodesDraggable={false}
				nodesFocusable={false}
				nodeTypes={nodeTypes}
			>
				<TopologyControls fitViewOptions={fitViewOptions} />
				<Panel position="bottom-left">
					<Legend items={legendItems} orientation="horizontal" />
				</Panel>
			</ReactFlow>
		</SelectClusterContext>
	);
}
