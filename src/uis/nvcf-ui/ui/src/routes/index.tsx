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
	Button,
	Flex,
	PageHeader,
	Panel,
	Spinner,
	StatusMessage,
} from "@nvidia/foundations-react-core";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
	AlertTriangleIcon,
	BoxesIcon,
	ChevronRight,
	ExternalLinkIcon,
	FunctionSquareIcon,
	LayoutDashboardIcon,
} from "lucide-react";
import { AsyncBoundary } from "~/components/AsyncBoundary";
import { getActiveNcaId } from "~/features/accounts/getActiveNcaId";
import { NeedAttentionStatPanel } from "~/features/clusters/components/NeedAttentionStatPanel";
import { ClusterTopology } from "~/features/clusters/components/topology/ClusterTopology";
import { ActiveDeploymentsStatPanel } from "~/features/functions/components/ActiveDeploymentsStatPanel";
import { RecentFunctionsList } from "~/features/functions/components/RecentFunctionsList";
import {
	getGetClustersQueryOptions,
	useGetClustersSuspense,
} from "~/generated/api/clusters/clusters";
import { getGetControlPlaneStatusQueryOptions } from "~/generated/api/control-plane/control-plane";
import { getGetAllFunctionDeploymentsQueryOptions } from "~/generated/api/function-deployment/function-deployment";
import { getGetAllFunctionsQueryOptions } from "~/generated/api/function-management/function-management";

export const Route = createFileRoute("/")({
	head: () => ({ meta: [{ title: "Dashboard · NVCF" }] }),
	loader: async ({ context: { queryClient } }) => {
		const ncaId = await getActiveNcaId(queryClient);

		// Fire-and-forget: warm the cache so panels resolve faster without
		// blocking navigation. prefetchQuery never rejects; each panel's boundary
		// shows its own loading and error state.
		void queryClient.prefetchQuery(getGetClustersQueryOptions(ncaId));
		void queryClient.prefetchQuery(getGetControlPlaneStatusQueryOptions());
		void queryClient.prefetchQuery(getGetAllFunctionsQueryOptions(ncaId));
		void queryClient.prefetchQuery(
			getGetAllFunctionDeploymentsQueryOptions(ncaId),
		);

		return { ncaId };
	},
	component: Dashboard,
});

function PageHeading() {
	return (
		<PageHeader
			kind="flat"
			slotActions={
				<Button asChild kind="tertiary" size="small">
					<a
						href="https://docs.nvidia.com/nvcf/overview"
						rel="noreferrer"
						target="_blank"
					>
						<ExternalLinkIcon size="1em" /> View Documentation
					</a>
				</Button>
			}
			slotHeading={
				<div className="flex items-center gap-2">
					<LayoutDashboardIcon className="text-base" size="1em" />
					Dashboard
				</div>
			}
		/>
	);
}

function ComputeClustersTopology({ ncaId }: { ncaId: string }) {
	const { data: clusters } = useGetClustersSuspense(ncaId);
	return <ClusterTopology clusters={clusters} key={ncaId} ncaId={ncaId} />;
}

function Dashboard() {
	const { ncaId } = Route.useLoaderData();

	return (
		<div className="flex flex-col gap-6">
			<PageHeading />
			<div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
				<NeedAttentionStatPanel ncaId={ncaId} />
				<ActiveDeploymentsStatPanel ncaId={ncaId} />
			</div>
			<Panel
				attributes={{
					PanelHeader: {
						className: "-mx-6 px-6 pb-4 border-b border-base",
					},
				}}
				slotHeading={
					<div className="flex items-center justify-between">
						<h2>Compute Clusters</h2>
						<Button asChild kind="tertiary" size="small">
							<Link to="/clusters" viewTransition>
								View All <ChevronRight size="1em" />
							</Link>
						</Button>
					</div>
				}
				slotIcon={<BoxesIcon />}
			>
				<div className="h-150">
					<AsyncBoundary
						errorFallback={({ resetErrorBoundary }) => (
							<Flex align="center" className="h-full" justify="center">
								<StatusMessage
									slotFooter={
										<Button kind="secondary" onClick={resetErrorBoundary}>
											Retry
										</Button>
									}
									slotHeading="Failed to load clusters."
									slotMedia={<AlertTriangleIcon />}
								/>
							</Flex>
						)}
						fallback={
							<Flex align="center" className="h-full" justify="center">
								<Spinner slotDescription="Loading clusters..." />
							</Flex>
						}
					>
						<ComputeClustersTopology ncaId={ncaId} />
					</AsyncBoundary>
				</div>
			</Panel>
			<Panel
				attributes={{
					PanelHeader: {
						className: "-mx-6 px-6 pb-4 border-b border-base",
					},
				}}
				slotHeading={
					<div className="flex items-center justify-between">
						<h2>Recent Functions</h2>
						<Button asChild kind="tertiary" size="small">
							<Link to="/functions" viewTransition>
								View All <ChevronRight size="1em" />
							</Link>
						</Button>
					</div>
				}
				slotIcon={<FunctionSquareIcon />}
			>
				<RecentFunctionsList ncaId={ncaId} />
			</Panel>
		</div>
	);
}
