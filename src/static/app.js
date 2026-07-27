// Global App State
const state = {
    activeView: 'dashboard',
    dataset: [],
    prompts: [],
    selectedPrompt: null,
    config: {
        dry_run: true,
        model_name: '',
        api_key_set: false
    },
    status: {
        is_running: false,
        current_task: '',
        logs: ''
    },
    logsData: {
        baseline: null,
        variance: null,
        optimizer: null,
        judge: null,
        optimized_prompt: ''
    },
    pollIntervalId: null
};

// SVG Namespace
const SVG_NS = "http://www.w3.org/2000/svg";

// --- Initialization ---
document.addEventListener("DOMContentLoaded", () => {
    initViews();
    fetchConfig();
    fetchDataset();
    fetchPrompts();
    fetchLogs();
    startPollingStatus();
    setupEventListeners();
});

// --- View Router ---
function initViews() {
    const menuItems = document.querySelectorAll(".menu-item");
    menuItems.forEach(item => {
        item.addEventListener("click", () => {
            const target = item.getAttribute("data-target");
            switchView(target);
        });
    });
    
    document.getElementById("btn-show-console").addEventListener("click", () => {
        switchView("controls");
        // Scroll console body to bottom
        setTimeout(() => {
            const consoleBody = document.getElementById("console-output");
            consoleBody.scrollTop = consoleBody.scrollHeight;
        }, 100);
    });
}

function switchView(viewId) {
    state.activeView = viewId;
    
    // Update menu button highlights
    document.querySelectorAll(".menu-item").forEach(item => {
        if (item.getAttribute("data-target") === viewId) {
            item.classList.add("active");
        } else {
            item.classList.remove("active");
        }
    });
    
    // Toggle active classes on sections
    document.querySelectorAll(".content-view").forEach(view => {
        if (view.id === `view-${viewId}`) {
            view.classList.add("active");
        } else {
            view.classList.remove("active");
        }
    });
}

// --- API Interactions ---

async function fetchConfig() {
    try {
        const res = await fetch("/api/config");
        state.config = await res.json();
        renderConfigForm();
    } catch (e) {
        console.error("Failed to load config", e);
    }
}

async function saveConfig() {
    const dryRun = document.getElementById("config-dry-run").checked;
    const modelName = document.getElementById("config-model").value;
    const apiKey = document.getElementById("config-apikey").value;
    
    try {
        const res = await fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                dry_run: dryRun,
                model_name: modelName,
                api_key: apiKey || null
            })
        });
        const data = await res.json();
        state.config = data.config;
        document.getElementById("config-apikey").value = ""; // clear key input
        renderConfigForm();
        logToConsole("System environment configuration saved.", "system-msg");
    } catch (e) {
        console.error("Failed to save config", e);
        logToConsole("Error saving environment configuration.", "system-msg");
    }
}

async function fetchDataset() {
    try {
        const res = await fetch("/api/dataset");
        state.dataset = await res.json();
        renderDatasetTable();
        document.getElementById("kpi-dataset-size").textContent = state.dataset.length;
    } catch (e) {
        console.error("Failed to fetch dataset", e);
    }
}

async function fetchPrompts() {
    try {
        const res = await fetch("/api/prompts");
        state.prompts = await res.json();
        renderPromptsView();
    } catch (e) {
        console.error("Failed to fetch prompts", e);
    }
}

async function savePrompt() {
    if (!state.selectedPrompt) return;
    const content = document.getElementById("prompt-content-textarea").value;
    
    try {
        const res = await fetch("/api/prompts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                name: state.selectedPrompt.name,
                content: content
            })
        });
        const data = await res.json();
        logToConsole(`Prompt template ${data.name} saved successfully.`, "system-msg");
        fetchPrompts();
    } catch (e) {
        console.error("Failed to save prompt", e);
    }
}

async function createPrompt() {
    const nameInput = document.getElementById("new-prompt-name");
    const name = nameInput.value.trim();
    if (!name) return;
    
    try {
        const res = await fetch("/api/prompts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                name: name,
                content: "You are a customer support ticket priority classifier.\n\nTicket: {text}\n\nPriority (low/medium/high/critical):"
            })
        });
        const data = await res.json();
        nameInput.value = "";
        logToConsole(`Created new template: ${data.name}`, "system-msg");
        await fetchPrompts();
        // Select newly created prompt
        const newPromptObj = state.prompts.find(p => p.name === data.name);
        if (newPromptObj) selectPrompt(newPromptObj);
    } catch (e) {
        console.error("Failed to create prompt", e);
    }
}

async function fetchLogs() {
    try {
        const res = await fetch("/api/logs");
        state.logsData = await res.json();
        updateDashboardKPIs();
        renderScoreboardChart();
        renderVarianceChart();
        renderOptimizationChart();
    } catch (e) {
        console.error("Failed to fetch evaluation logs", e);
    }
}

async function triggerPipeline(endpoint, taskName) {
    if (state.status.is_running) return;
    
    // Clear console output before running new task
    document.getElementById("console-output").innerHTML = "";
    logToConsole(`Launching background task: ${taskName}...`, "system-msg");
    
    try {
        let body = {};
        if (endpoint === "/api/run-optimizer") {
            const seed = document.getElementById("opt-seed-select").value;
            const iterations = parseInt(document.getElementById("opt-iterations").value);
            body = { seed_prompt: seed, iterations: iterations };
        }
        
        const res = await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body)
        });
        
        if (res.ok) {
            startPollingStatus();
            switchView("controls");
        } else {
            const err = await res.json();
            logToConsole(`Task launch failed: ${err.detail}`, "system-msg");
        }
    } catch (e) {
        logToConsole(`Network error during task trigger: ${e}`, "system-msg");
    }
}

// --- Polling & Status UI ---

function startPollingStatus() {
    if (state.pollIntervalId) return;
    
    state.pollIntervalId = setInterval(async () => {
        try {
            const res = await fetch("/api/status");
            const status = await res.json();
            const wasRunning = state.status.is_running;
            state.status = status;
            
            updateStatusUI();
            
            // Check if status transitioned from running to idle, then refresh charts
            if (wasRunning && !status.is_running) {
                logToConsole("Task execution completed. Refreshing reports...", "system-msg");
                fetchLogs();
                fetchPrompts();
            }
        } catch (e) {
            console.error("Status polling failed", e);
        }
    }, 800);
}

function updateStatusUI() {
    const dot = document.getElementById("status-dot");
    const text = document.getElementById("status-text");
    const subtext = document.getElementById("status-subtext");
    
    const consoleBody = document.getElementById("console-output");
    
    // Render console log buffer
    if (state.status.logs) {
        consoleBody.textContent = state.status.logs;
    }
    
    // Auto scroll if scroll position is close to the bottom
    const margin = 100;
    const isCloseToBottom = consoleBody.scrollHeight - consoleBody.clientHeight - consoleBody.scrollTop < margin;
    if (isCloseToBottom) {
        consoleBody.scrollTop = consoleBody.scrollHeight;
    }
    
    if (state.status.is_running) {
        dot.className = "status-dot pulse-yellow";
        text.textContent = "Pipeline Active";
        
        let taskLabel = "Running task...";
        if (state.status.current_task === "baseline") taskLabel = "Running Baseline Scoreboard";
        else if (state.status.current_task === "variance") taskLabel = "Calculating Variance Spread";
        else if (state.status.current_task === "optimizer") taskLabel = "Running Optimizer Loop";
        
        subtext.textContent = taskLabel;
        disableActionButtons(true);
    } else {
        dot.className = "status-dot pulse-green";
        text.textContent = "System Idle";
        subtext.textContent = "Ready for execution";
        disableActionButtons(false);
    }
}

function disableActionButtons(disabled) {
    document.getElementById("btn-run-baseline").disabled = disabled;
    document.getElementById("btn-run-variance").disabled = disabled;
    document.getElementById("btn-run-optimizer").disabled = disabled;
    document.getElementById("btn-save-config").disabled = disabled;
}

// --- UI Render Functions ---

function renderConfigForm() {
    document.getElementById("config-dry-run").checked = state.config.dry_run;
    document.getElementById("config-model").value = state.config.model_name || "claude-haiku-4-5-20251001";
    
    const badge = document.getElementById("apikey-saved-badge");
    if (state.config.api_key_set) {
        badge.style.display = "inline-block";
    } else {
        badge.style.display = "none";
    }
}

function renderDatasetTable() {
    const tbody = document.getElementById("dataset-table-body");
    const searchVal = document.getElementById("dataset-search").value.toLowerCase();
    const priorityVal = document.getElementById("dataset-filter-priority").value;
    
    tbody.innerHTML = "";
    
    const filtered = state.dataset.filter(t => {
        const matchesSearch = t.text.toLowerCase().includes(searchVal) || t.subject.toLowerCase().includes(searchVal);
        const matchesPriority = priorityVal === "" || t.label === priorityVal;
        return matchesSearch && matchesPriority;
    });
    
    if (filtered.length === 0) {
        tbody.innerHTML = `<tr><td colspan="4" style="text-align: center; color: var(--text-muted);">No matching tickets found.</td></tr>`;
        return;
    }
    
    filtered.forEach(ticket => {
        const tr = document.createElement("tr");
        const snippet = ticket.text.length > 80 ? ticket.text.substring(0, 80) + "..." : ticket.text;
        
        tr.innerHTML = `
            <td><code>${ticket.id}</code></td>
            <td style="font-weight: 500;">${ticket.subject}</td>
            <td style="color: var(--text-secondary);">${snippet}</td>
            <td><span class="priority-${ticket.label}">${ticket.label}</span></td>
        `;
        
        tr.addEventListener("click", () => showTicketModal(ticket));
        tbody.appendChild(tr);
    });
}

function showTicketModal(ticket) {
    document.getElementById("modal-ticket-id").textContent = `Ticket: ${ticket.id}`;
    document.getElementById("modal-ticket-subject").textContent = ticket.subject;
    
    const labelBadge = document.getElementById("modal-ticket-label");
    labelBadge.textContent = ticket.label;
    labelBadge.className = `badge badge-${ticket.label}`;
    
    document.getElementById("modal-ticket-text").textContent = ticket.text;
    
    document.getElementById("ticket-modal").classList.add("active");
}

function renderPromptsView() {
    const listContainer = document.getElementById("templates-list-container");
    const seedSelect = document.getElementById("opt-seed-select");
    
    listContainer.innerHTML = "";
    seedSelect.innerHTML = "";
    
    if (state.prompts.length === 0) {
        listContainer.innerHTML = `<div style="text-align: center; color: var(--text-muted); font-size:12px;">No prompt templates.</div>`;
        return;
    }
    
    state.prompts.forEach(p => {
        // Render item in prompt list
        const div = document.createElement("div");
        div.className = "template-item";
        if (state.selectedPrompt && state.selectedPrompt.name === p.name) {
            div.classList.add("selected");
        }
        div.textContent = p.name;
        div.addEventListener("click", () => selectPrompt(p));
        listContainer.appendChild(div);
        
        // Populate optimizer seed option selector
        const opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = p.name;
        seedSelect.appendChild(opt);
    });
    
    // Auto select first template if none selected
    if (!state.selectedPrompt && state.prompts.length > 0) {
        selectPrompt(state.prompts[0]);
    }
}

function selectPrompt(promptObj) {
    state.selectedPrompt = promptObj;
    
    // Highlight list item
    document.querySelectorAll(".template-item").forEach(item => {
        if (item.textContent === promptObj.name) {
            item.classList.add("selected");
        } else {
            item.classList.remove("selected");
        }
    });
    
    // Update editing form details
    document.getElementById("current-editing-prompt-name").textContent = promptObj.name;
    
    const textarea = document.getElementById("prompt-content-textarea");
    textarea.value = promptObj.content;
    textarea.disabled = false;
    
    document.getElementById("btn-save-prompt").disabled = false;
}

function updateDashboardKPIs() {
    const scoreboard = state.logsData.baseline;
    
    if (scoreboard && scoreboard.length > 0) {
        // sorted by macro_f1 descending on backend
        const top = scoreboard[0];
        document.getElementById("kpi-f1").textContent = top.macro_f1.toFixed(3);
        document.getElementById("kpi-f1-sub").textContent = `Best: ${top.prompt_file}`;
        
        // Find max accuracy in scoreboard
        let maxAcc = 0;
        let maxAccFile = '';
        scoreboard.forEach(row => {
            if (row.accuracy > maxAcc) {
                maxAcc = row.accuracy;
                maxAccFile = row.prompt_file;
            }
        });
        document.getElementById("kpi-acc").textContent = maxAcc.toFixed(3);
        document.getElementById("kpi-acc-sub").textContent = `Best: ${maxAccFile}`;
        document.getElementById("kpi-best-prompt").textContent = top.prompt_file;
    } else {
        document.getElementById("kpi-f1").textContent = "--";
        document.getElementById("kpi-acc").textContent = "--";
        document.getElementById("kpi-best-prompt").textContent = "--";
    }
}

// --- Dynamic SVG Drawing Functions ---

function renderScoreboardChart() {
    const container = document.getElementById("scoreboard-chart-container");
    container.innerHTML = "";
    
    const data = state.logsData.baseline;
    if (!data || data.length === 0) {
        container.innerHTML = `<div class="chart-placeholder">No baseline scoreboard data. Use the Run Console to evaluate.</div>`;
        return;
    }
    
    // Draw SVG Chart
    const width = container.clientWidth || 500;
    const height = 280;
    const margin = { top: 30, right: 30, bottom: 40, left: 150 };
    
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    const svg = createSVGElement("svg", { width: width, height: height });
    
    const barHeight = 24;
    const groupGap = 16;
    const barGap = 2;
    const numGroups = data.length;
    
    // Draw grid lines
    for (let i = 0; i <= 4; i++) {
        const xVal = margin.left + (chartWidth * i / 4);
        const grid = createSVGElement("line", {
            x1: xVal, y1: margin.top,
            x2: xVal, y2: margin.top + chartHeight,
            class: "chart-grid-line",
            "stroke-dasharray": "4 4"
        });
        svg.appendChild(grid);
        
        // grid label
        const pctLabel = createSVGElement("text", {
            x: xVal, y: margin.top + chartHeight + 15,
            fill: "var(--text-muted)", "font-size": "10",
            "text-anchor": "middle"
        });
        pctLabel.textContent = (i * 25) + "%";
        svg.appendChild(pctLabel);
    }
    
    data.forEach((row, idx) => {
        const yGroup = margin.top + idx * (barHeight * 2 + barGap + groupGap);
        
        // Prompt Name Label (X-axis)
        const label = createSVGElement("text", {
            x: margin.left - 15,
            y: yGroup + barHeight + 4,
            class: "chart-label-text",
            "text-anchor": "end"
        });
        label.textContent = row.prompt_file.replace(".txt", "");
        svg.appendChild(label);
        
        // Bar 1: Macro F1 (Indigo gradient/color)
        const f1Width = chartWidth * row.macro_f1;
        const f1Bar = createSVGElement("rect", {
            x: margin.left,
            y: yGroup,
            width: Math.max(2, f1Width),
            height: barHeight,
            fill: "var(--primary)",
            rx: 3,
            class: "chart-bar-rect"
        });
        svg.appendChild(f1Bar);
        
        // F1 value label
        const f1Val = createSVGElement("text", {
            x: margin.left + f1Width + 6,
            y: yGroup + 16,
            class: "chart-value-text"
        });
        f1Val.textContent = row.macro_f1.toFixed(3);
        svg.appendChild(f1Val);
        
        // Bar 2: Accuracy (Violet color)
        const accWidth = chartWidth * row.accuracy;
        const accBar = createSVGElement("rect", {
            x: margin.left,
            y: yGroup + barHeight + barGap,
            width: Math.max(2, accWidth),
            height: barHeight,
            fill: "var(--secondary)",
            rx: 3,
            class: "chart-bar-rect"
        });
        svg.appendChild(accBar);
        
        // Accuracy value label
        const accVal = createSVGElement("text", {
            x: margin.left + accWidth + 6,
            y: yGroup + barHeight + barGap + 16,
            class: "chart-value-text"
        });
        accVal.textContent = row.accuracy.toFixed(3);
        svg.appendChild(accVal);
    });
    
    // Add Legend below SVG
    const legend = document.createElement("div");
    legend.className = "chart-legend";
    legend.innerHTML = `
        <div class="legend-item"><div class="legend-color" style="background: var(--primary);"></div> Macro F1</div>
        <div class="legend-item"><div class="legend-color" style="background: var(--secondary);"></div> Accuracy</div>
    `;
    
    container.appendChild(svg);
    container.appendChild(legend);
}

function renderVarianceChart() {
    const container = document.getElementById("variance-chart-container");
    container.innerHTML = "";
    
    const data = state.logsData.variance;
    if (!data || data.length === 0) {
        container.innerHTML = `<div class="chart-placeholder">No variance report data. Use the Run Console to evaluate.</div>`;
        return;
    }
    
    const width = container.clientWidth || 500;
    const height = 280;
    const margin = { top: 30, right: 30, bottom: 40, left: 150 };
    
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    const svg = createSVGElement("svg", { width: width, height: height });
    
    // Draw Grid Lines
    for (let i = 0; i <= 4; i++) {
        const xVal = margin.left + (chartWidth * i / 4);
        const grid = createSVGElement("line", {
            x1: xVal, y1: margin.top,
            x2: xVal, y2: margin.top + chartHeight,
            class: "chart-grid-line",
            "stroke-dasharray": "4 4"
        });
        svg.appendChild(grid);
        
        const pctLabel = createSVGElement("text", {
            x: xVal, y: margin.top + chartHeight + 15,
            fill: "var(--text-muted)", "font-size": "10",
            "text-anchor": "middle"
        });
        pctLabel.textContent = (i * 25) + "%";
        svg.appendChild(pctLabel);
    }
    
    const groupHeight = chartHeight / data.length;
    
    data.forEach((row, idx) => {
        const yCenter = margin.top + (idx * groupHeight) + (groupHeight / 2);
        
        // Name Label
        const label = createSVGElement("text", {
            x: margin.left - 15,
            y: yCenter + 4,
            class: "chart-label-text",
            "text-anchor": "end"
        });
        label.textContent = row.prompt_file.replace(".txt", "");
        svg.appendChild(label);
        
        // Range Span Line (Min to Max)
        const xMin = margin.left + chartWidth * row.accuracy_min;
        const xMax = margin.left + chartWidth * row.accuracy_max;
        
        const rangeLine = createSVGElement("line", {
            x1: xMin, y1: yCenter,
            x2: xMax, y2: yCenter,
            stroke: "var(--border-color)",
            "stroke-width": 4,
            "stroke-linecap": "round"
        });
        svg.appendChild(rangeLine);
        
        // Min vertical tick
        const tickMin = createSVGElement("line", {
            x1: xMin, y1: yCenter - 6,
            x2: xMin, y2: yCenter + 6,
            stroke: "var(--text-muted)",
            "stroke-width": 2
        });
        svg.appendChild(tickMin);
        
        // Max vertical tick
        const tickMax = createSVGElement("line", {
            x1: xMax, y1: yCenter - 6,
            x2: xMax, y2: yCenter + 6,
            stroke: "var(--text-muted)",
            "stroke-width": 2
        });
        svg.appendChild(tickMax);
        
        // Mean circle dot
        const xMean = margin.left + chartWidth * row.accuracy_mean;
        const dot = createSVGElement("circle", {
            cx: xMean,
            cy: yCenter,
            r: 5,
            fill: "var(--accent-emerald)",
            stroke: "var(--bg-main)",
            "stroke-width": 1.5,
            class: "chart-node-circle"
        });
        svg.appendChild(dot);
        
        // Text details for hover/inspect
        const valText = createSVGElement("text", {
            x: xMax + 10,
            y: yCenter + 4,
            class: "chart-value-text"
        });
        valText.textContent = `${row.accuracy_mean.toFixed(3)} (±${row.accuracy_stdev.toFixed(3)})`;
        svg.appendChild(valText);
    });
    
    const legend = document.createElement("div");
    legend.className = "chart-legend";
    legend.innerHTML = `
        <div class="legend-item"><div class="legend-color" style="background: var(--border-color);"></div> Variance Bounds (Min-Max)</div>
        <div class="legend-item"><div class="legend-color" style="background: var(--accent-emerald); border-radius: 50%;"></div> Mean Accuracy</div>
    `;
    
    container.appendChild(svg);
    container.appendChild(legend);
}

function renderOptimizationChart() {
    const container = document.getElementById("optimization-chart-container");
    container.innerHTML = "";
    
    const data = state.logsData.optimizer;
    if (!data || data.length === 0) {
        container.innerHTML = `<div class="chart-placeholder">No optimization progression logs. Start optimization loop first.</div>`;
        return;
    }
    
    const width = container.clientWidth || 800;
    const height = 280;
    const margin = { top: 35, right: 40, bottom: 40, left: 60 };
    
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    const svg = createSVGElement("svg", { width: width, height: height });
    
    // Draw Y grid lines and labels
    for (let i = 0; i <= 4; i++) {
        const yVal = margin.top + (chartHeight * (4 - i) / 4);
        const grid = createSVGElement("line", {
            x1: margin.left, y1: yVal,
            x2: margin.left + chartWidth, y2: yVal,
            class: "chart-grid-line"
        });
        svg.appendChild(grid);
        
        const label = createSVGElement("text", {
            x: margin.left - 10, y: yVal + 4,
            fill: "var(--text-muted)", "font-size": "10",
            "text-anchor": "end"
        });
        label.textContent = (i * 0.25).toFixed(2);
        svg.appendChild(label);
    }
    
    // Extract actual iteration points (the accepted states path)
    const points = [];
    
    // The seed state is at index 0 (accepted = true)
    points.push({
        iteration: 0,
        f1: data[0].macro_f1,
        acc: data[0].accuracy,
        accepted: true,
        desc: "Seed Prompt"
    });
    
    // Track current best state during reconstruction
    let currentF1 = data[0].macro_f1;
    let currentAcc = data[0].accuracy;
    
    for (let i = 1; i < data.length; i++) {
        const item = data[i];
        if (item.action === "proposed_revision") {
            // Plot all candidate proposals (accepted or rejected)
            points.push({
                iteration: item.iteration,
                f1: item.candidate_macro_f1,
                acc: item.candidate_accuracy,
                accepted: item.accepted,
                prevF1: item.prev_macro_f1,
                prevAcc: item.prev_accuracy,
                chars: item.candidate_prompt_chars,
                desc: item.accepted ? "Revision Accepted" : "Revision Rejected"
            });
            if (item.accepted) {
                currentF1 = item.candidate_macro_f1;
                currentAcc = item.candidate_accuracy;
            }
        }
    }
    
    const numSteps = Math.max(3, Math.max(...points.map(p => p.iteration)));
    const getX = (iter) => margin.left + (chartWidth * iter / numSteps);
    const getY = (score) => margin.top + chartHeight * (1.0 - score);
    
    // Draw X labels
    for (let i = 0; i <= numSteps; i++) {
        const xVal = getX(i);
        const label = createSVGElement("text", {
            x: xVal, y: margin.top + chartHeight + 20,
            fill: "var(--text-muted)", "font-size": "10",
            "text-anchor": "middle"
        });
        label.textContent = "Iter " + i;
        svg.appendChild(label);
        
        // draw line
        const gridX = createSVGElement("line", {
            x1: xVal, y1: margin.top,
            x2: xVal, y2: margin.top + chartHeight,
            class: "chart-grid-line",
            "stroke-dasharray": "2 2"
        });
        svg.appendChild(gridX);
    }
    
    // Draw paths connecting the ACCEPTED stages
    let f1PathPoints = [];
    let accPathPoints = [];
    
    // Connect iteration steps starting from seed
    let lastX = getX(0);
    let lastYF1 = getY(points[0].f1);
    let lastYAcc = getY(points[0].acc);
    
    f1PathPoints.push(`${lastX},${lastYF1}`);
    accPathPoints.push(`${lastX},${lastYAcc}`);
    
    // Build path elements
    for (let iter = 1; iter <= numSteps; iter++) {
        const match = points.find(p => p.iteration === iter && p.accepted);
        if (match) {
            lastX = getX(iter);
            lastYF1 = getY(match.f1);
            lastYAcc = getY(match.acc);
        } else {
            // Keep drawing flat if no proposal was accepted at this iteration
            lastX = getX(iter);
        }
        f1PathPoints.push(`${lastX},${lastYF1}`);
        accPathPoints.push(`${lastX},${lastYAcc}`);
    }
    
    // Draw continuous F1 path
    const f1Line = createSVGElement("polyline", {
        points: f1PathPoints.join(" "),
        class: "chart-line-path",
        stroke: "var(--primary)"
    });
    svg.appendChild(f1Line);
    
    // Draw continuous Accuracy path
    const accLine = createSVGElement("polyline", {
        points: accPathPoints.join(" "),
        class: "chart-line-path",
        stroke: "var(--secondary)"
    });
    svg.appendChild(accLine);
    
    // Plot node circles for proposed stages
    points.forEach(p => {
        const cx = getX(p.iteration);
        const cyF1 = getY(p.f1);
        const cyAcc = getY(p.acc);
        
        // F1 Node
        const f1Dot = createSVGElement("circle", {
            cx: cx,
            cy: cyF1,
            r: p.accepted ? 5 : 4,
            fill: p.accepted ? "var(--primary)" : "var(--bg-main)",
            stroke: "var(--primary)",
            "stroke-width": 2,
            class: "chart-node-circle"
        });
        svg.appendChild(f1Dot);
        
        // Accuracy Node
        const accDot = createSVGElement("circle", {
            cx: cx,
            cy: cyAcc,
            r: p.accepted ? 5 : 4,
            fill: p.accepted ? "var(--secondary)" : "var(--bg-main)",
            stroke: "var(--secondary)",
            "stroke-width": 2,
            class: "chart-node-circle"
        });
        svg.appendChild(accDot);
        
        // If rejected, draw helper line or label
        if (!p.accepted && p.iteration > 0) {
            // Rejected cross line / text
            const crossF1 = createSVGElement("text", {
                x: cx, y: cyF1 - 8,
                fill: "var(--accent-ruby)", "font-size": "9",
                "text-anchor": "middle", "font-weight": "800"
            });
            crossF1.textContent = "✖";
            svg.appendChild(crossF1);
        }
    });
    
    // Show stats in panel header action slot
    let changesText = "Start seed: " + data[0].macro_f1.toFixed(3);
    const lastAccepted = [...data].reverse().find(row => row.accepted);
    if (lastAccepted && lastAccepted.iteration > 0) {
        changesText += ` → Best: ${lastAccepted.candidate_macro_f1.toFixed(3)} (Iter ${lastAccepted.iteration})`;
    } else {
        changesText += " (No improvements accepted)";
    }
    document.getElementById("opt-stats").textContent = changesText;
    
    const legend = document.createElement("div");
    legend.className = "chart-legend";
    legend.innerHTML = `
        <div class="legend-item"><div class="legend-color" style="background: var(--primary);"></div> Accepted F1</div>
        <div class="legend-item"><div class="legend-color" style="background: var(--secondary);"></div> Accepted Accuracy</div>
        <div class="legend-item"><span style="color: var(--accent-ruby); margin-right: 4px; font-weight:800;">✖</span> Rejected Revision</div>
    `;
    
    container.appendChild(svg);
    container.appendChild(legend);
}

// Helpers for SVG Node Creation
function createSVGElement(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    for (let k in attrs) {
        el.setAttribute(k, attrs[k]);
    }
    return el;
}

// --- Console Logger Wrapper ---
function logToConsole(message, className = "") {
    const consoleBody = document.getElementById("console-output");
    const line = document.createElement("div");
    line.className = `console-line ${className}`;
    line.textContent = message;
    consoleBody.appendChild(line);
    consoleBody.scrollTop = consoleBody.scrollHeight;
}

// --- Event Listeners Bindings ---
function setupEventListeners() {
    // Config saving
    document.getElementById("btn-save-config").addEventListener("click", saveConfig);
    
    // Trigger task execution runs
    document.getElementById("btn-run-baseline").addEventListener("click", () => {
        triggerPipeline("/api/run-baseline", "Baseline Scoreboard");
    });
    
    document.getElementById("btn-run-variance").addEventListener("click", () => {
        triggerPipeline("/api/run-variance", "Variance Report");
    });
    
    document.getElementById("btn-run-optimizer").addEventListener("click", () => {
        triggerPipeline("/api/run-optimizer", "Optimizer Loop");
    });
    
    // Range Iterations Label update
    const slider = document.getElementById("opt-iterations");
    const labelVal = document.getElementById("opt-iter-val");
    slider.addEventListener("input", (e) => {
        labelVal.textContent = e.target.value;
    });
    
    // Prompts saving and creating
    document.getElementById("btn-save-prompt").addEventListener("click", savePrompt);
    document.getElementById("btn-create-prompt").addEventListener("click", createPrompt);
    
    // Table Search and Filter bindings
    document.getElementById("dataset-search").addEventListener("input", renderDatasetTable);
    document.getElementById("dataset-filter-priority").addEventListener("change", renderDatasetTable);
    
    // Console controls
    document.getElementById("btn-clear-console").addEventListener("click", () => {
        document.getElementById("console-output").innerHTML = "";
    });
    
    // Modal controls
    document.getElementById("modal-close-btn").addEventListener("click", () => {
        document.getElementById("ticket-modal").classList.remove("active");
    });
    
    // Click outside modal closes it
    window.addEventListener("click", (e) => {
        const modalOverlay = document.getElementById("ticket-modal");
        if (e.target === modalOverlay) {
            modalOverlay.classList.remove("active");
        }
    });
}
