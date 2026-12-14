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

import { Button } from "@nvidia/foundations-react-core";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { CodeSnippet } from "./CodeSnippet";

describe("CodeSnippet", () => {
	it("copies the code from one copy button in the header", async () => {
		const user = userEvent.setup();
		render(<CodeSnippet value="echo hi" />);

		const copyButtons = screen.getAllByRole("button", { name: "Copy code" });
		expect(copyButtons).toHaveLength(1);

		await user.click(copyButtons[0]);

		expect(await navigator.clipboard.readText()).toBe("echo hi");
	});

	it("copies the code from one inline copy button beside header actions", async () => {
		const user = userEvent.setup();
		render(
			<CodeSnippet
				copyButton="inline"
				slotActions={<Button>Download</Button>}
				value="echo hi"
			/>,
		);

		expect(
			screen.getByRole("button", { name: "Download" }),
		).toBeInTheDocument();
		const copyButtons = screen.getAllByRole("button", { name: "Copy code" });
		expect(copyButtons).toHaveLength(1);

		await user.click(copyButtons[0]);

		expect(await navigator.clipboard.readText()).toBe("echo hi");
	});
});
