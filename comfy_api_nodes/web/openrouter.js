import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

const API_KEY_SETTING = "GhostUI.OpenRouter.ApiKey";
let hasKey = false;
let pricedPrompt = "";
let priceTexts = new Map();
let updateTimer;
let nextRun = "";
let lastRun = "";
let spent = 0;
const totals = document.createElement("div");
totals.className = "flex items-center px-2 text-xs whitespace-nowrap";
totals.title = "OpenRouter prices in US dollars. The next run is an estimate, the last run is what OpenRouter charged.";

function dollars(amount) {
    return "$" + amount.toFixed(amount > 0 && amount < 0.1 ? 4 : 2);
}

function showLastRun() {
    lastRun = `Last run: ${dollars(spent)}`;
    showTotals();
}

function showTotals() {
    totals.textContent = [nextRun, lastRun].filter(Boolean).join("  |  ");
}

// Nodes inside subgraphs have ids such as "15:11".
function findNode(id) {
    let graph = app.graph.rootGraph ?? app.graph;
    let node;
    for (const part of id.split(":")) {
        node = graph?.getNodeById(Number(part));
        graph = node?.subgraph;
    }
    return node;
}

function priceBadge(node) {
    void api.serverFeatureFlags.value; // see redrawBadges
    return new LGraphBadge({ text: priceTexts.get(node) ?? "", fgColor: "#fff", bgColor: "#3b5bdb" });
}

function redrawBadges() {
    app.graph.setDirtyCanvas(true, true);
    // Nodes 2.0 only draws a badge again when a Vue ref read by the badge changes. Extensions can reach this one.
    api.serverFeatureFlags.value = { ...api.serverFeatureFlags.value };
}

async function updatePrices() {
    const nodes = app.graph.rootGraph?.nodes ?? app.graph.nodes;
    const { output } = nodes.length ? await app.graphToPrompt() : { output: {} };
    const prompt = JSON.stringify(output);
    if (prompt === pricedPrompt) {
        return;
    }
    pricedPrompt = prompt;
    const response = await api.fetchApi("/openrouter/prices", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: prompt,
    });
    if (!response.ok || prompt !== pricedPrompt) {
        return;
    }
    const prices = Object.entries(await response.json());
    priceTexts = new Map(prices.map(([id, price]) => [findNode(id), price.text]));
    redrawBadges();
    let min = 0;
    let max = 0;
    for (const [, price] of prices) {
        min += price.min ?? 0;
        max += price.max ?? 0;
    }
    const known = min === max ? dollars(min) : `${dollars(min)}-${dollars(max)}`;
    const partial = prices.some(([, price]) => price.min === undefined) ? " + usage" : "";
    nextRun = max ? `Next run: ~${known}${partial}` : "";
    showTotals();
}

function schedulePrices() {
    if (hasKey) {
        clearTimeout(updateTimer);
        updateTimer = setTimeout(updatePrices, 500);
    }
}

app.registerExtension({
    name: "GhostUI.OpenRouter",
    settings: [
        {
            id: API_KEY_SETTING,
            category: ["OpenRouter", "Account", "ApiKey"],
            name: "API key",
            tooltip: "Runs the partner nodes with your own OpenRouter account. Create a key at https://openrouter.ai/settings/keys",
            type: "text",
            attrs: { type: "password", autocomplete: "off" },
            defaultValue: "",
        },
        {
            id: "GhostUI.OpenRouter.DailyBudget",
            category: ["OpenRouter", "Spending", "DailyBudget"],
            name: "Daily budget in US dollars",
            tooltip: "Partner nodes stop when the requests of the day would cost more. 0 means no limit.",
            type: "number",
            attrs: { min: 0, step: 0.5, maxFractionDigits: 2 },
            defaultValue: 0,
        },
        {
            id: "GhostUI.OpenRouter.AgentMaxCost",
            category: ["OpenRouter", "Spending", "AgentMaxCost"],
            name: "Highest cost of a workflow started by an agent, in US dollars",
            tooltip: "Applies to the agents connected with MCP. 0 means that they cannot run partner nodes.",
            type: "number",
            attrs: { min: 0, step: 0.5, maxFractionDigits: 2 },
            defaultValue: 0,
        },
    ],
    async init() {
        const features = await (await api.fetchApi("/features")).json();
        hasKey = features.openrouter_key_in_environment || !!app.extensionManager.setting.get(API_KEY_SETTING);
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        // These badges show prices in Comfy credits, which OpenRouter does not charge.
        if (hasKey) {
            delete nodeData.price_badge;
        }
    },
    nodeCreated(node) {
        if (hasKey && node.constructor.nodeData?.api_node) {
            node.badges.push(() => priceBadge(node));
        }
    },
    setup() {
        app.menu.element.append(totals);
        api.addEventListener("graphChanged", schedulePrices);
        api.addEventListener("execution_start", () => {
            spent = 0;
        });
        api.addEventListener("openrouter_cost", ({ detail }) => {
            spent += detail.cost;
            showLastRun();
        });
        api.addEventListener("execution_success", () => {
            if (priceTexts.size) {
                showLastRun(); // a run that reuses every result is free
            }
            pricedPrompt = ""; // the run may have revealed the price of a model billed by token
            schedulePrices();
        });
    },
    afterConfigureGraph: schedulePrices,
});
