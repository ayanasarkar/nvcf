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
	BaseEdge,
	BezierEdge,
	type Edge,
	type EdgeProps,
	getBezierPath,
	Position,
	type XYPosition,
} from "@xyflow/react";

/**
 * Curves from the source down to `waypoint`, then curves on into the target.
 * Put the waypoint above an empty gap beside the target to keep the edge off
 * other nodes.
 */
export type WaypointEdge = Edge<{ waypoint: XYPosition }, "waypoint">;

export function WaypointEdge(props: EdgeProps<WaypointEdge>) {
	const {
		id,
		data,
		sourceX,
		sourceY,
		sourcePosition,
		targetX,
		targetY,
		targetPosition,
		style,
	} = props;
	if (!data) return <BezierEdge {...props} />;

	const { x, y } = data.waypoint;
	const [toWaypoint] = getBezierPath({
		sourceX,
		sourceY,
		sourcePosition,
		targetX: x,
		targetY: y,
		targetPosition: Position.Top,
	});
	const [fromWaypoint] = getBezierPath({
		sourceX: x,
		sourceY: y,
		sourcePosition: Position.Bottom,
		targetX,
		targetY,
		targetPosition,
	});

	return (
		<BaseEdge id={id} path={`${toWaypoint} ${fromWaypoint}`} style={style} />
	);
}
