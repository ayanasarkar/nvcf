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

import {
	type BadgeProps,
	Card,
	Divider,
	Flex,
	HoverCard,
	Stack,
	Text,
} from "@nvidia/foundations-react-core";
import { Link } from "@tanstack/react-router";
import {
	Handle,
	type Node,
	type NodeProps,
	Position,
	useUpdateNodeInternals,
} from "@xyflow/react";
import { partition, sumBy } from "lodash-es";
import { useContext, useEffect } from "react";
import { DetailList } from "~/components/DetailList";
import { GpuUtilization } from "~/features/clusters/components/GpuUtilization";
import {
	getStatusDisplay,
	StatusBadge,
} from "~/features/clusters/components/StatusBadge";
import { clusterIssueStatuses } from "~/features/clusters/constants";
import type { GetClusterResponse } from "~/generated/model/getClusterResponse";
import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";
import { formatDateTime } from "~/utils/formatters";
import { SelectClusterContext } from "./SelectClusterContext";

const OPEN_DELAY = 150;

export type RegionNode = Node<
	{
		name: string;
		clusters: GetClusterResponse[];
		color: BadgeProps["color"];
		handleSide: Position;
	},
	"region"
>;

export function RegionCard({
	id,
	data: { name, clusters, color, handleSide },
}: NodeProps<RegionNode>) {
	const updateNodeInternals = useUpdateNodeInternals();
	// biome-ignore lint/correctness/useExhaustiveDependencies: clusters sets this region's handles, which React Flow re-measures when they change
	useEffect(() => {
		updateNodeInternals(id);
	}, [id, clusters, updateNodeInternals]);

	const [needsAttention, noIssues] = partition(clusters, (c) =>
		clusterIssueStatuses.some((s) => s === c.status),
	);

	return (
		<>
			<Handle id="region" position={Position.Top} type="target" />
			<Card
				attributes={{ CardContent: { className: "pt-4" } }}
				className="border-t-2 bg-surface-base"
				style={{ borderTopColor: `var(--border-color-accent-${color})` }}
			>
				<Stack>
					<Text asChild kind="body/bold/lg">
						<h3>{name}</h3>
					</Text>
					<Text className="text-secondary" kind="label/regular/sm">
						{clusters.length} {clusters.length === 1 ? "cluster" : "clusters"}
					</Text>
				</Stack>
				{needsAttention.length > 0 && (
					<ClusterSection
						clusters={needsAttention}
						handleSide={handleSide}
						title="Needs attention"
					/>
				)}
				{noIssues.length > 0 && (
					<ClusterSection
						clusters={noIssues}
						handleSide={handleSide}
						title="No issues"
					/>
				)}
			</Card>
		</>
	);
}

function ClusterSection({
	title,
	clusters,
	handleSide,
}: {
	title: string;
	clusters: GetClusterResponse[];
	handleSide: Position;
}) {
	return (
		<Stack gap="density-md">
			<Flex align="center" gap="density-md">
				<Text asChild className="text-secondary uppercase" kind="label/bold/xs">
					<h4>{title}</h4>
				</Text>
				<Divider decorative />
			</Flex>
			<Stack asChild gap="density-md">
				<ul>
					{clusters.map((cluster) => (
						<li className="relative" key={cluster.clusterId}>
							<ClusterRow cluster={cluster} handleSide={handleSide} />
							<Handle
								id={cluster.clusterId ?? ""}
								position={handleSide}
								type="target"
							/>
						</li>
					))}
				</ul>
			</Stack>
		</Stack>
	);
}

function ClusterRow({
	cluster,
	handleSide,
}: {
	cluster: GetClusterResponse;
	handleSide: Position;
}) {
	const {
		color,
		icon: Icon,
		label,
	} = getStatusDisplay(cluster.status ?? GetClusterResponseStatus.NOT_READY);
	const gpus = Object.values(cluster.gpuUsage ?? {});
	const total = `${sumBy(gpus, (g) => g.capacity ?? 0)} GPUs`;
	const isReady = cluster.status === GetClusterResponseStatus.READY;
	const selectCluster = useContext(SelectClusterContext);

	const details = isReady
		? [total, `${sumBy(gpus, (g) => g.available ?? 0)} available`]
		: cluster.status === GetClusterResponseStatus.CORDON ||
				cluster.status === GetClusterResponseStatus.CORDON_AND_DRAIN
			? [label, total]
			: [label];

	return (
		<HoverCard
			className="pointer-events-auto w-72"
			closeDelayDuration={OPEN_DELAY * 2}
			onOpenChange={(open) =>
				selectCluster((current) =>
					open
						? cluster.clusterId
						: current === cluster.clusterId
							? undefined
							: current,
				)
			}
			openDelayDuration={OPEN_DELAY}
			side={handleSide === Position.Right ? "left" : "right"}
			slotContent={
				<Stack gap="density-xl">
					<Text kind="body/semibold/lg">{cluster.clusterName}</Text>
					<DetailList
						items={[
							{
								label: "Status",
								value: <StatusBadge status={cluster.status} />,
							},
							{
								label: "GPU Utilization",
								value:
									gpus.length > 0 ? (
										<Stack className="w-full" gap="density-xl">
											{Object.entries(cluster.gpuUsage ?? {}).map(
												([name, usage]) => (
													<GpuUtilization
														key={name}
														name={name}
														usage={usage}
													/>
												),
											)}
										</Stack>
									) : undefined,
							},
							{
								label: "Last Updated",
								value: formatDateTime(cluster.nvcaLastConnected),
							},
						]}
					/>
				</Stack>
			}
		>
			<Card
				asChild
				attributes={{ CardContent: { className: "px-4 py-1.5" } }}
				className="pointer-events-auto"
				interactive
			>
				<Link
					params={{ clusterId: cluster.clusterId ?? "" }}
					to="/clusters/$clusterId"
					viewTransition
				>
					<Flex align="center" gap="density-xl">
						<Icon color={`var(--text-color-accent-${color})`} size={12} />
						<Stack gap="density-xs">
							<Text kind="label/bold/sm">{cluster.clusterName}</Text>
							<Text className="text-secondary" kind="label/regular/xs">
								{isReady && <span className="sr-only">{label}, </span>}
								{details.join(" • ")}
							</Text>
						</Stack>
					</Flex>
				</Link>
			</Card>
		</HoverCard>
	);
}
