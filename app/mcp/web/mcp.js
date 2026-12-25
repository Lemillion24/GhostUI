import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

async function answer({ action, name, workflow, api_workflow }) {
    if (action === "open") {
        await app.refreshComboInNodes(); // the workflow may use files added since the page was loaded
        if (api_workflow) {
            await app.loadApiJson(api_workflow, name);
            await app.extensionManager.command.execute("Comfy.Canvas.FitView");
        } else {
            await app.loadGraphData(workflow, true, true, name);
        }
    }
    const { output } = await app.graphToPrompt();
    return { name: app.extensionManager.workflow.activeWorkflow?.filename ?? "", workflow: output };
}

app.registerExtension({
    name: "GhostUI.MCP",
    setup() {
        api.addEventListener("mcp_request", async ({ detail }) => {
            const reply = await answer(detail).catch((error) => ({ error: String(error) }));
            await api.fetchApi("/mcp/reply", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ request_id: detail.request_id, ...reply }),
            });
        });
    },
});
