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
	Anchor,
	Button,
	Flex,
	PageHeader,
	Panel,
	SegmentedControl,
	Skeleton,
	Spinner,
	StatusMessage,
	Tag,
} from "@nvidia/foundations-react-core";
import { createFileRoute, Link } from "@tanstack/react-router";
import { createColumnHelper } from "@tanstack/react-table";
import { uniq } from "lodash-es";
import { AlertTriangleIcon, Boxes } from "lucide-react";
import { z } from "zod";
import { AsyncBoundary } from "~/components/AsyncBoundary";
import { DataTable } from "~/components/DataTable";
import { baseTableSearchSchema } from "~/components/DataTable/utils/tableSearchSchema";
import { OverflowGroup } from "~/components/OverflowGroup";
import { getActiveNcaId } from "~/features/accounts/getActiveNcaId";
import {
	getStatusLabel,
	StatusBadge,
} from "~/features/clusters/components/StatusBadge";
import { ClusterTopology } from "~/features/clusters/components/topology/ClusterTopology";
import {
	clusterIssueStatuses,
	clusterStatuses,
} from "~/features/clusters/constants";
import {
	getGetClustersQueryOptions,
	useGetClustersSuspense,
} from "~/generated/api/clusters/clusters";
import { getGetControlPlaneStatusQueryOptions } from "~/generated/api/control-plane/control-plane";
import type { GetClusterResponse } from "~/generated/model/getClusterResponse";
import { GetClusterResponseStatus } from "~/generated/model/getClusterResponseStatus";
import { useTableUrlSync } from "~/hooks/useTableUrlSync";
import { LIST_REFETCH_INTERVAL } from "~/lib/queryClient";
import { formatDateTime } from "~/utils/formatters";

const viewSchema = z.enum(["list", "topology"]);

const clustersSearchSchema = baseTableSearchSchema.extend({
	view: viewSchema.default("topology").catch("topology"),
	sort: baseTableSearchSchema.shape.sort.default([
		{ id: "lastUpdated", desc: true },
	]),
});

export const Route = createFileRoute("/clusters/")({
	head: () => ({ meta: [{ title: "Compute Clusters · NVCF" }] }),
	validateSearch: clustersSearchSchema,
	pendingComponent: ClustersListPending,
	loaderDeps: ({ search: { view } }) => ({ view }),
	loader: async ({ context: { queryClient }, deps: { view } }) => {
		const ncaId = await getActiveNcaId(queryClient);
		if (view === "topology") {
			void queryClient.prefetchQuery(getGetControlPlaneStatusQueryOptions());
		}
		await queryClient.ensureQueryData({
			...getGetClustersQueryOptions(ncaId),
			revalidateIfStale: true,
		});
		return { ncaId };
	},
	component: ClustersList,
});

function ClustersPageHeading() {
	return (
		<PageHeader
			kind="flat"
			slotHeading={
				<div className="flex items-center gap-2">
					<Boxes className="text-base" size="1em" />
					Compute Clusters
				</div>
			}
		/>
	);
}

function ClustersListPending() {
	const { view } = Route.useSearch();

	return (
		<div className="flex flex-col gap-4">
			<ClustersPageHeading />
			<DataTable.Toolbar>
				<div className="flex items-center gap-6">
					<Skeleton className="h-10 w-64" />
					<Skeleton className="h-10 w-36" kind="pill" />
				</div>
				<Skeleton className="h-10 w-64" kind="pill" />
			</DataTable.Toolbar>
			<DataTable.Toolbar>
				<div className="flex items-center gap-4">
					<Skeleton className="h-10 w-28" kind="pill" />
					<Skeleton className="h-10 w-28" kind="pill" />
					<Skeleton className="h-10 w-28" kind="pill" />
				</div>
				<Skeleton className="h-4 w-24" />
			</DataTable.Toolbar>
			{view === "topology" ? (
				<Panel className="h-[70dvh] min-h-96">
					<Flex align="center" className="h-full" justify="center">
						<Spinner slotDescription="Loading clusters..." />
					</Flex>
				</Panel>
			) : (
				<DataTable.SkeletonContent />
			)}
		</div>
	);
}

const columnHelper = createColumnHelper<GetClusterResponse>();

const getGpuTypes = (cluster: GetClusterResponse) =>
	uniq(cluster.gpus?.flatMap((gpu) => gpu.name) ?? []);

const columns = [
	columnHelper.accessor("clusterName", {
		header: "Name",
		cell: ({ row, getValue }) =>
			row.original.clusterId ? (
				<Anchor asChild>
					<Link
						params={{ clusterId: row.original.clusterId }}
						to="/clusters/$clusterId"
						viewTransition
					>
						{getValue() ?? row.original.clusterId}
					</Link>
				</Anchor>
			) : (
				(getValue() ?? "—")
			),
	}),
	columnHelper.accessor(
		(cluster) =>
			getStatusLabel(cluster.status || GetClusterResponseStatus.NOT_READY),
		{
			id: "status",
			cell: ({ row }) => <StatusBadge status={row.original.status} />,
			header: "Status",
			meta: {
				sortType: "text",
				filterVariant: "multi-select",
				filterOptions: uniq(clusterStatuses.map(getStatusLabel)).map(
					(label) => ({ label, value: label }),
				),
				groups: [
					{ id: "all", label: "All" },
					{
						id: "issues",
						label: "Issues",
						values: clusterIssueStatuses.map(getStatusLabel),
					},
				],
			},
		},
	),
	columnHelper.accessor("region", {
		header: "Region",
		filterFn: "multiSelect",
		meta: { filterVariant: "multi-select" },
	}),
	columnHelper.accessor(getGpuTypes, {
		header: "GPU Type",
		id: "gpuTypes",
		filterFn: "multiSelect",
		getUniqueValues: getGpuTypes,
		meta: { filterVariant: "multi-select" },
		cell: ({ getValue }) => (
			<OverflowGroup kind="popover">
				{getValue().map((gpu) => (
					<Tag color="gray" key={gpu} kind="outline" readOnly>
						{gpu}
					</Tag>
				))}
			</OverflowGroup>
		),
		enableSorting: false,
	}),
	columnHelper.accessor("nvcaVersion", {
		header: "Agent Version",
	}),
	columnHelper.accessor("nvcaLastConnected", {
		id: "lastUpdated",
		header: "Last Updated",
		meta: { sortType: "date" },
		cell: ({ getValue }) => formatDateTime(getValue()),
	}),
];

function ClustersList() {
	const { ncaId } = Route.useLoaderData();
	const { data: clusters } = useGetClustersSuspense(ncaId, undefined, {
		query: { refetchInterval: LIST_REFETCH_INTERVAL },
	});
	const search = Route.useSearch();
	const navigate = Route.useNavigate();
	const tableUrlState = useTableUrlSync(search, navigate);
	const isTopology = search.view === "topology";
	return (
		<div className="flex flex-col gap-4">
			<ClustersPageHeading />
			<DataTable
				columns={columns}
				data={clusters ?? []}
				reactTableOptions={{ ...tableUrlState, manualPagination: isTopology }}
			>
				<DataTable.Toolbar>
					<div className="flex items-center gap-6">
						<DataTable.Search
							className="w-64"
							placeholder="Search clusters..."
						/>
						<DataTable.GroupFilter />
					</div>
					<SegmentedControl
						aria-label="View"
						items={[
							{ value: "topology", children: "Topology View" },
							{ value: "list", children: "List View" },
						]}
						onValueChange={(value) =>
							navigate({
								search: (old) => ({ ...old, view: viewSchema.parse(value) }),
							})
						}
						value={search.view}
					/>
				</DataTable.Toolbar>
				<DataTable.Toolbar>
					<div className="flex items-center gap-4">
						<DataTable.Filters />
					</div>
					<div className="flex items-center gap-4">
						<DataTable.ItemCount label="Cluster" />
						{!isTopology && <DataTable.ColumnVisibility />}
					</div>
				</DataTable.Toolbar>
				<DataTable.ActiveFilters />
				{isTopology ? (
					<DataTable.Content<GetClusterResponse>
						renderContent={({ data }) => (
							<Panel className="h-[70dvh] min-h-96">
								<AsyncBoundary
									errorFallback={({ resetErrorBoundary }) => (
										<Flex align="center" className="h-full" justify="center">
											<StatusMessage
												slotFooter={
													<Button kind="secondary" onClick={resetErrorBoundary}>
														Retry
													</Button>
												}
												slotHeading="Failed to load topology."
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
									<ClusterTopology
										clusters={data}
										key={JSON.stringify([ncaId, search.search, search.filters])}
										ncaId={ncaId}
									/>
								</AsyncBoundary>
							</Panel>
						)}
					/>
				) : (
					<>
						<DataTable.Content />
						<DataTable.Pagination />
					</>
				)}
			</DataTable>
		</div>
	);
}
