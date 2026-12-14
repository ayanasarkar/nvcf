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
import { describe, expect, it } from "vitest";
import { DetailList } from "./DetailList";

describe("DetailList", () => {
	it("pairs each label with its value", () => {
		render(<DetailList items={[{ label: "Port", value: 8080 }]} />);
		expect(screen.getByRole("term")).toHaveTextContent("Port");
		expect(screen.getByRole("definition")).toHaveTextContent("8080");
	});

	it.each([
		["undefined", undefined],
		["null", null],
		["an empty string", ""],
		["an empty list", []],
	])("shows Not provided when the value is %s", (_, value) => {
		render(<DetailList items={[{ label: "Description", value }]} />);
		expect(
			within(screen.getByRole("definition")).getByText("Not provided"),
		).toBeInTheDocument();
	});

	it("lists each value of a multi-value field separately", () => {
		render(
			<DetailList
				items={[{ label: "Regions", value: ["us-east-1", "eu-west-1"] }]}
			/>,
		);
		const definition = within(screen.getByRole("definition"));
		expect(definition.getByText("us-east-1")).toBeInTheDocument();
		expect(definition.getByText("eu-west-1")).toBeInTheDocument();
	});

	it("explains a field when it has a tooltip", () => {
		render(
			<DetailList
				items={[
					{
						label: "Rate Limit",
						value: "100/min",
						tooltip: "Requests per minute",
					},
				]}
			/>,
		);
		expect(
			screen.getByRole("button", { name: "More information about Rate Limit" }),
		).toBeInTheDocument();
	});
});
