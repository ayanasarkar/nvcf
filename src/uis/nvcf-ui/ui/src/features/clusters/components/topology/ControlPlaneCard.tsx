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
	Card,
	Flex,
	KeyValueGroup,
	SidePanel,
	Stack,
	Text,
} from "@nvidia/foundations-react-core";
import { Handle, type Node, type NodeProps, Position } from "@xyflow/react";
import { uniqBy } from "lodash-es";
import { CircleCheck, TriangleAlert } from "lucide-react";
import { useGetClustersSuspense } from "~/generated/api/clusters/clusters";
import { useGetControlPlaneStatusSuspense } from "~/generated/api/control-plane/control-plane";
import type { ControlPlaneComponentStatus } from "~/generated/model/controlPlaneComponentStatus";
import { ControlPlaneComponentStatusStatus } from "~/generated/model/controlPlaneComponentStatusStatus";
import type { GetClusterResponse } from "~/generated/model/getClusterResponse";
import { LIST_REFETCH_INTERVAL } from "~/lib/queryClient";
import { formatDateTime } from "~/utils/formatters";

export type ControlPlaneNode = Node<{ ncaId: string }, "controlPlane">;

const selectHealthyComponents = (
	components: ControlPlaneComponentStatus[],
) => ({
	components,
	healthy: components.filter(
		(c) => c.status === ControlPlaneComponentStatusStatus.healthy,
	).length,
	total: components.length,
});

const selectServing = (clusters: GetClusterResponse[]) => ({
	clusterCount: clusters.length,
	regionCount: uniqBy(clusters, (c) => c.region).length,
});

function StatusIcon({ healthy }: { healthy: boolean }) {
	const Icon = healthy ? CircleCheck : TriangleAlert;
	return (
		<Icon
			className={healthy ? "text-feedback-success" : "text-feedback-warning"}
			size={14}
		/>
	);
}

export function ControlPlaneCard({
	data: { ncaId },
}: NodeProps<ControlPlaneNode>) {
	const { data: health } = useGetControlPlaneStatusSuspense({
		query: {
			refetchInterval: LIST_REFETCH_INTERVAL,
			select: selectHealthyComponents,
		},
	});
	const { data: serving } = useGetClustersSuspense(ncaId, undefined, {
		query: { select: selectServing },
	});

	return (
		<>
			<SidePanel
				className="[--side-panel-width:440px]"
				mobileSheet
				portal
				slotHeading="Control Plane"
				slotTrigger={
					<Card
						asChild
						attributes={{ CardContent: { className: "px-4 py-2" } }}
						className="pointer-events-auto not-hover:not-focus-visible:bg-surface-base"
						interactive
					>
						<button type="button">
							<Stack gap="density-xs">
								<Flex align="center" gap="density-md">
									<StatusIcon
										healthy={
											health.total > 0 && health.healthy === health.total
										}
									/>
									<Text
										className="text-secondary uppercase"
										kind="label/bold/xs"
									>
										Control plane
									</Text>
								</Flex>
								<Text className="text-secondary" kind="label/regular/sm">
									{health.healthy}/{health.total} components healthy
								</Text>
							</Stack>
						</button>
					</Card>
				}
			>
				<ControlPlaneDetails {...serving} {...health} />
			</SidePanel>
			<Handle position={Position.Bottom} type="source" />
		</>
	);
}

function ControlPlaneDetails({
	clusterCount,
	regionCount,
	components,
	healthy,
	total,
}: ReturnType<typeof selectServing> &
	ReturnType<typeof selectHealthyComponents>) {
	return (
		<Stack gap="density-xl">
			<KeyValueGroup
				items={[
					{
						slotLabel: "Serving",
						slotValue: `${clusterCount} ${clusterCount === 1 ? "cluster" : "clusters"} across ${regionCount} ${regionCount === 1 ? "region" : "regions"}`,
					},
				]}
			/>
			<KeyValueGroup
				items={[
					{
						slotLabel: "Components",
						slotValue: `${healthy} of ${total} healthy`,
					},
				]}
			/>
			<Stack asChild gap="density-md">
				<ul>
					{components.map((component) => (
						<Flex
							align="center"
							asChild
							gap="density-md"
							key={`${component.namespace}/${component.componentName}`}
						>
							<li>
								<StatusIcon
									healthy={
										component.status ===
										ControlPlaneComponentStatusStatus.healthy
									}
								/>
								<Stack>
									<Text kind="body/regular/sm">
										{component.componentName}
										<span className="sr-only">
											,{" "}
											{component.status ===
											ControlPlaneComponentStatusStatus.healthy
												? "healthy"
												: "unhealthy"}
										</span>
									</Text>
									<Text className="text-secondary" kind="body/regular/xs">
										{component.namespace}
									</Text>
								</Stack>
								<Text
									className="ml-auto self-end text-secondary"
									kind="body/regular/xs"
								>
									Since {formatDateTime(component.timestamp)}
								</Text>
							</li>
						</Flex>
					))}
				</ul>
			</Stack>
		</Stack>
	);
}
