"use strict";

const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  experiment: '<path d="M9 3h6M10 3v6l-5.5 9.5A1.7 1.7 0 0 0 6 21h12a1.7 1.7 0 0 0 1.5-2.5L14 9V3"/><path d="M7.5 15h9"/>',
  dataset: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
  model: '<rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9 9h6v6H9zM9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4"/>',
  shield: '<path d="M12 3 4.5 6v5.5c0 4.6 3.2 8 7.5 9.5 4.3-1.5 7.5-4.9 7.5-9.5V6z"/><path d="m9 12 2 2 4-4"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  book: '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H11v18H6.5A2.5 2.5 0 0 0 4 22zM20 4.5A2.5 2.5 0 0 0 17.5 2H13v18h4.5A2.5 2.5 0 0 1 20 22z"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  edit: '<path d="M12 20h9"/><path d="m16.5 3.5 4 4L8 20l-5 1 1-5zM14 6l4 4"/>',
  arrow: '<path d="M5 12h14m-5-5 5 5-5 5"/>',
  spark: '<path d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7zM19 17l.8 2.2L22 20l-2.2.8L19 23l-.8-2.2L16 20l2.2-.8z"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  token: '<circle cx="12" cy="12" r="9"/><path d="M8 12h8M12 8v8"/>',
  cost: '<circle cx="12" cy="12" r="9"/><path d="m8 8 4 4 4-4M8 12h8M8 15h8M12 12v6"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M7 7l1 14h8l1-14M10 11v6M14 11v6"/>',
  play: '<path d="m8 5 11 7-11 7z"/>',
  upload: '<path d="M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  download: '<path d="M12 3v13m-5-5 5 5 5-5M4 20h16"/>',
  filter: '<path d="M3 5h18l-7 8v6l-4 2v-8z"/>',
  search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V4H4v12h4"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  alert: '<path d="M12 3 2.5 20h19z"/><path d="M12 9v5M12 17h.01"/>',
  chevron: '<path d="m9 6 6 6-6 6"/>',
};

const METRIC_NAMES = {
  similarity: "参考相似度", keywords: "要点覆盖", exact: "完全匹配", benchmark: "Benchmark 专用", llm_judge: "裁判评分",
  gsm8k_numeric: "GSM8K 数值答案", arc_choice: "ARC 选项准确率", halu_eval_label: "HaluEval 标签",
  ragbench_label: "RAGBench 标签", hotpot_exact: "HotpotQA EM", hotpot_f1: "HotpotQA F1",
  hotpot_zh_exact: "HotpotQA 中文 EM", hotpot_zh_f1: "HotpotQA 中文字符 F1",
};
const STATUS = {
  pending: ["等待执行", "warning"], running: ["正在评测", "primary running"],
  completed: ["已完成", "success"], completed_with_errors: ["部分失败", "warning"], failed: ["执行失败", "danger"],
};
const KVV_STATUS = {
  not_verified: ["未检测", "warning"], stale: ["记录已失效", "danger"],
  pending: ["等待检测", "warning"], running: ["检测中", "primary running"],
  waiting_external: ["待 DeepSWE 凭证", "warning"], passed: ["已通过", "success"],
  failed: ["检测未通过", "danger"], cancelled: ["已取消", "warning"], interrupted: ["已中断", "warning"],
};
const KVV_MODE_NAMES = { full: "完整检测", quick: "快速预检", custom: "自定义阶段" };
const KVV_STAGE_HELP = {
  beam_judge: "检验约 100 万 Token 长对话中的长期记忆；由裁判模型按评分标准为上一阶段的回答打分。",
  ocrbench: "识别图片、扫描件和截图中的文字，检查 OCR 文字识别与提取能力。",
  mmmu: "多模态视觉问答：理解图表、示意图和题目内容，并结合视觉信息进行推理。",
  aime2025: "使用 AIME 2025 题目检验数学推理能力；K2 系列使用，K3 起不再纳入。",
  toolcall: "长上下文工具调用回归：检查重复调用、错误调用、参数问题及单步纠错能力。",
  deepswe_external: "在 Pier 外部运行 113 道编程 Agent 题；这里只校验你提交的分数与报告凭证。",
};
const KVV_EFFORT_HELP = {
  low: "low：低推理投入，通常更快、消耗较低；测试题目不变。",
  high: "high：更高推理投入，通常更慢、Token 消耗更多；测试题目不变。",
  max: "max：最高推理投入，通常耗时与消耗最高；得分不保证必然更高。",
};
const state = {
  providers: [], models: [], datasets: [], benchmarks: [], currentRun: null, currentKvv: null,
  resultFilters: { model: "", category: "", status: "", search: "" }, poll: null,
};
const main = document.getElementById("main");
const modalRoot = document.getElementById("modal-root");

function icon(name) { return `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ICONS.grid}</svg>`; }
function esc(value) {
  return String(value ?? "").replace(/[&<>'"]/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" }[char]));
}
function fmtDate(value) { return value ? new Date(value).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }) : "—"; }
function fmtNumber(value) { return Number(value || 0).toLocaleString("zh-CN"); }
function scoreClass(score) { return score == null ? "" : score >= 80 ? "good" : score >= 60 ? "mid" : "low"; }
function scoreText(score) { return score == null ? "—" : Number(score).toFixed(1); }
function scoreHTML(score) { return `<span class="score ${scoreClass(score)}">${scoreText(score)}</span>`; }
function statusBadge(status) { const item = STATUS[status] || [status, ""]; return `<span class="badge ${item[1]}"><i class="status-dot"></i>${esc(item[0])}</span>`; }
function kvvStatusBadge(status, mode = "") {
  let item = KVV_STATUS[status] || [status || "未知", "warning"];
  if (status === "passed" && mode) {
    const labels = { full: "完整 KVV 已通过", quick: "快速预检已通过", custom: "自定义检测已完成" };
    item = [labels[mode] || "检测已完成", mode === "full" ? "success" : "primary"];
  }
  return `<span class="badge ${item[1]}"><i class="status-dot"></i>${esc(item[0])}</span>`;
}
function provider(id) { return state.providers.find(item => item.id === id) || { id, name: id, short_name: id, color: "#64748b" }; }
function modelById(id) { return state.models.find(item => item.id === id); }
function logo(model, small = false) {
  const meta = provider(model.provider);
  const label = (meta.short_name || model.name || "模").replace(/[ ·].*$/, "").slice(0, 2);
  return `<span class="model-logo${small ? " small" : ""}" style="--provider-color:${esc(meta.color)}">${esc(label)}</span>`;
}
function pageLoading(text = "正在加载…") { return `<div class="page-loading"><span class="spinner"></span>${esc(text)}</div>`; }
function emptyState(title, description, action = "") {
  return `<div class="empty-state"><div class="empty-icon">${icon("dataset")}</div><h3>${esc(title)}</h3><p>${esc(description)}</p>${action}</div>`;
}
function toast(message, type = "success") {
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  node.innerHTML = `${icon(type === "error" ? "alert" : "check")}<span>${esc(message)}</span>`;
  document.getElementById("toast-root").appendChild(node);
  setTimeout(() => node.remove(), 4200);
}

async function api(path, options = {}) {
  const config = { ...options, headers: { ...(options.headers || {}) } };
  if (config.body && !(config.body instanceof FormData) && typeof config.body !== "string") {
    config.headers["Content-Type"] = "application/json";
    config.body = JSON.stringify(config.body);
  }
  const response = await fetch(path, config);
  const contentType = response.headers.get("content-type") || "";
  const data = response.status === 204 ? null : contentType.includes("json") ? await response.json() : await response.text();
  if (!response.ok) {
    let message = data?.detail || data?.message || `请求失败（HTTP ${response.status}）`;
    if (Array.isArray(message)) message = message.map(item => item.msg).join("；");
    throw new Error(message);
  }
  return data;
}

function setBusy(form, busy, text = "处理中…") {
  const button = form.querySelector('button[type="submit"]');
  if (!button) return;
  if (busy) { button.dataset.label = button.innerHTML; button.innerHTML = `<span class="spinner"></span>${text}`; }
  else if (button.dataset.label) button.innerHTML = button.dataset.label;
  button.disabled = busy;
}

function openModal(content, size = "") {
  modalRoot.innerHTML = `<div class="modal-backdrop"><section class="modal ${size}" role="dialog" aria-modal="true">${content}</section></div>`;
  document.body.style.overflow = "hidden";
  setTimeout(() => modalRoot.querySelector("input:not([type=checkbox]), textarea, select")?.focus(), 50);
}
function closeModal() { modalRoot.innerHTML = ""; document.body.style.overflow = ""; }
function modalHeader(title, subtitle = "") {
  return `<div class="modal-head"><div><h2>${esc(title)}</h2>${subtitle ? `<p>${esc(subtitle)}</p>` : ""}</div><button class="icon-button" type="button" data-action="close-modal" aria-label="关闭">${icon("close")}</button></div>`;
}

async function refreshCommon() {
  [state.models, state.datasets] = await Promise.all([api("/api/models").then(data => data.items), api("/api/datasets").then(data => data.items)]);
}

function updateNav(route) {
  const current = route === "run-detail" ? "runs" : route === "kvv-detail" ? "kvv" : route;
  document.querySelectorAll("[data-nav]").forEach(node => node.classList.toggle("active", node.dataset.nav === current));
  const labels = { dashboard: "评测总览", runs: "评测任务", "run-detail": "任务详情", datasets: "数据集", models: "模型接入", kvv: "KVV 准入检测", "kvv-detail": "KVV 检测详情" };
  document.getElementById("breadcrumb-current").textContent = labels[current] || "评测总览";
}

function stopPolling() { if (state.poll) clearTimeout(state.poll); state.poll = null; }
async function route() {
  stopPolling(); closeModal(); updateNav(location.hash);
  document.getElementById("sidebar").classList.remove("open");
  const parts = (location.hash.replace(/^#\/?/, "") || "dashboard").split("/");
  if (parts[0] === "runs" && parts[1]) { updateNav("run-detail"); await loadRun(parts[1], true); return; }
  if (parts[0] === "kvv" && parts[1]) { updateNav("kvv-detail"); await loadKvvRun(parts[1], true); return; }
  if (!["dashboard", "runs", "datasets", "models", "kvv"].includes(parts[0])) { location.hash = "#/dashboard"; return; }
  updateNav(parts[0]);
  if (parts[0] === "dashboard") await renderDashboard();
  if (parts[0] === "models") renderModels();
  if (parts[0] === "datasets") renderDatasets();
  if (parts[0] === "runs") await renderRuns();
  if (parts[0] === "kvv") await renderKvvRuns();
}

function statCard(label, value, foot, iconName, suffix = "") {
  return `<div class="stat-card"><div class="stat-top"><span>${esc(label)}</span><span class="stat-icon">${icon(iconName)}</span></div><div class="stat-value">${value}<small>${esc(suffix)}</small></div><div class="stat-foot">${esc(foot)}</div></div>`;
}

async function renderDashboard() {
  main.innerHTML = pageLoading("正在汇总评测数据…");
  try {
    const data = await api("/api/overview");
    const categories = data.category_scores.length ? data.category_scores.map(row => `
      <div><div class="category-row-head"><span>${esc(row.category)}</span><span>${scoreText(row.average_score)}</span></div><div class="progress-track"><div class="progress-bar" style="width:${Math.min(100, row.average_score)}%"></div></div></div>`).join("") : emptyState("还没有分类得分", "完成一次评测后，这里会展示不同能力维度的表现。");
    const recent = data.recent_runs.length ? data.recent_runs.map(run => {
      const best = run.summary[0]?.average_score;
      return `<tr class="clickable" data-action="open-run" data-id="${esc(run.id)}"><td><span class="cell-title">${esc(run.name)}</span><span class="cell-sub">${esc(run.dataset_name)}</span></td><td>${statusBadge(run.status)}</td><td>${run.summary.length} 个模型</td><td>${scoreHTML(best)}</td><td class="muted nowrap">${fmtDate(run.created_at)}</td><td>${icon("chevron")}</td></tr>`;
    }).join("") : `<tr><td colspan="6">${emptyState("从第一次评测开始", "选择数据集和候选模型，即可获得可复现的横向对比结果。", '<button class="button primary" data-action="new-run">创建评测</button>')}</td></tr>`;
    const domesticProviders = state.providers.filter(item => !["mock", "custom", "ollama"].includes(item.id));
    main.innerHTML = `
      <div class="page-head"><div><h1>评测总览</h1><p>用统一数据与指标，客观比较国产大模型的真实表现。</p></div></div>
      <section class="hero"><div><div class="hero-eyebrow">${icon("spark")} EVALUATE WITH CONFIDENCE</div><h2>让每一次模型选择，都有据可依</h2><p>面向中文业务场景，将模型回答、分项得分、延迟与成本放在同一视图中。支持离线指标和 LLM 裁判，结果可追溯、报告可导出。</p></div><button class="button" data-action="new-run">发起模型对比 ${icon("arrow")}</button></section>
      <section class="stats-grid">
        ${statCard("已接入模型", fmtNumber(data.models), "覆盖云端 API 与本地开源模型", "model", " 个")}
        ${statCard("评测数据集", fmtNumber(data.datasets), "支持 JSON、JSONL 和 CSV 导入", "dataset", " 个")}
        ${statCard("累计评测任务", fmtNumber(data.runs), `${fmtNumber(data.results)} 条模型回答已归档`, "experiment", " 次")}
        ${statCard("全局平均得分", scoreText(data.average_score), "仅统计已有评分的成功样本", "spark", " 分")}
      </section>
      <div class="dashboard-grid"><section class="card"><div class="card-head"><div><h2>最近评测</h2><p>点击任务查看逐条结果与模型对比</p></div><a class="text-button" href="#/runs">全部任务</a></div><div class="table-wrap"><table><thead><tr><th>任务</th><th>状态</th><th>候选模型</th><th>最佳得分</th><th>创建时间</th><th></th></tr></thead><tbody>${recent}</tbody></table></div></section>
      <div><section class="card"><div class="card-head"><h2>能力维度表现</h2></div><div class="card-body"><div class="category-list">${categories}</div></div></section>
      <section class="card"><div class="card-head"><h2>国产模型生态</h2></div><div class="card-body"><div class="provider-cloud">${domesticProviders.map(item => `<span class="provider-chip" style="--chip-color:${esc(item.color)}"><i></i>${esc(item.short_name)}</span>`).join("")}</div></div></section></div></div>`;
  } catch (error) { main.innerHTML = emptyState("总览加载失败", error.message, '<button class="button" data-action="retry-route">重新加载</button>'); }
}

function renderModels() {
  const cards = state.models.map(model => {
    const meta = provider(model.provider);
    const key = model.provider === "mock" || model.provider === "ollama" ? '<span class="badge success">无需密钥</span>' : model.has_api_key ? `<span class="badge success">${model.key_source === "environment" ? "环境密钥" : "密钥已配置"}</span>` : '<span class="badge warning">待配置密钥</span>';
    const kvvBadge = model.requires_kvv ? kvvStatusBadge(model.kvv?.status || "not_verified", model.kvv?.verified ? "full" : model.kvv?.latest_run_mode || "") : "";
    const kvvButton = model.requires_kvv ? `<button class="button small" data-action="model-kvv" data-id="${esc(model.id)}">${icon("shield")}${model.kvv?.verified ? "KVV 报告" : "KVV 检测"}</button>` : "";
    return `<article class="model-card"><div class="model-card-head">${logo(model)}<div class="model-card-title"><h3>${esc(model.name)}</h3><p>${esc(meta.name)}</p></div>${key}${kvvBadge}</div><div class="model-id mono" title="${esc(model.model)}">${esc(model.model)}</div><div class="model-meta"><span title="${esc(model.base_url)}">${esc(model.base_url || "本地确定性模拟")}</span></div><div class="model-card-foot"><span class="subtle">${model.input_price || model.output_price ? `¥${model.input_price} / ¥${model.output_price} 每百万 Token` : "未配置计费单价"}</span><div class="model-card-actions">${kvvButton}<button class="button small" data-action="edit-model" data-id="${esc(model.id)}">${icon("edit")}编辑</button><button class="button small" data-action="test-model" data-id="${esc(model.id)}">${icon("play")}测试</button>${model.provider === "mock" ? "" : `<button class="icon-button" data-action="delete-model" data-id="${esc(model.id)}" aria-label="删除模型">${icon("trash")}</button>`}</div></div></article>`;
  }).join("");
  main.innerHTML = `<div class="page-head"><div><h1>模型接入</h1><p>统一管理国产云模型、本地模型与裁判模型，密钥不会通过读取接口回显。</p></div><div class="page-actions"><button class="button primary" data-action="add-model">${icon("plus")}接入模型</button></div></div><div class="info-box" style="margin-bottom:20px">默认模型 ID 来自厂商公开文档，服务升级后可直接修改。价格单位均为 <strong>人民币 / 百万 Token</strong>，不填则成本显示为 0，实际费用以厂商账单为准。<br><strong>Kimi 强制准入：</strong>候选模型必须通过完整 KVV（含 DeepSWE 外部凭证）才能参与普通评测；修改模型配置或升级 KVV 后需重新检测。</div>${state.models.length ? `<div class="model-grid">${cards}</div>` : emptyState("尚未接入模型", "添加一个 OpenAI 兼容的国产模型或本地模型。", '<button class="button primary" data-action="add-model">接入第一个模型</button>')}`;
}

function renderDatasets() {
  const cards = state.datasets.map(dataset => {
    const isBenchmark = Boolean(dataset.metadata?.benchmark_id);
    const isFull = dataset.metadata?.collection_scope === "full";
    const isChinese = dataset.metadata?.locale === "zh-CN";
    const benchmarkBadge = isChinese ? (isFull ? "中文全量 Benchmark" : "中文衍生 Benchmark") : (isFull ? "全量 Benchmark" : "公开 Benchmark");
    return `<article class="dataset-card"><div class="dataset-icon">${icon("dataset")}</div><h3>${esc(dataset.name)}</h3><p>${esc(dataset.description || "暂无数据集描述")}</p><div class="dataset-meta"><span>${fmtNumber(dataset.item_count)} 条样本</span><span>${isBenchmark ? `${esc(dataset.metadata.source_split)} · ${isChinese ? "中文 · " : ""}${isFull ? "全量" : `${esc(dataset.metadata.source_offset)} 起`}` : fmtDate(dataset.created_at)}</span></div><div class="dataset-card-foot"><span class="badge ${isBenchmark ? "success" : "primary"}">${isBenchmark ? benchmarkBadge : "评测就绪"}</span><button class="text-button" data-action="view-dataset" data-id="${esc(dataset.id)}">查看样本 ${icon("arrow")}</button></div></article>`;
  }).join("");
  main.innerHTML = `<div class="page-head"><div><h1>数据集</h1><p>管理业务回归样本，也可按官方 split 导入公开 Benchmark，保留来源、许可证与评分口径。</p></div><div class="page-actions"><button class="button" data-action="browse-benchmarks">${icon("download")}公开 Benchmark</button><button class="button primary" data-action="add-dataset">${icon("plus")}新建数据集</button></div></div>${state.datasets.length ? `<div class="dataset-grid">${cards}</div>` : emptyState("还没有数据集", "通过 JSON 手工录入、上传文件，或从 7 个公开 Benchmark 按需导入。", '<button class="button" data-action="browse-benchmarks">浏览公开 Benchmark</button><button class="button primary" data-action="add-dataset">创建数据集</button>')}`;
}

async function renderRuns() {
  main.innerHTML = pageLoading("正在读取评测任务…");
  try {
    const runs = (await api("/api/runs")).items;
    const rows = runs.map(run => {
      const best = run.summary[0]?.average_score;
      const modelNames = run.summary.length ? run.summary.map(item => item.model_name).join("、") : run.config.model_ids.map(id => modelById(id)?.name || id).join("、");
      return `<tr class="clickable" data-action="open-run" data-id="${esc(run.id)}"><td><span class="cell-title">${esc(run.name)}</span><span class="cell-sub">${esc(run.id)}</span></td><td><span class="cell-title" style="font-weight:500">${esc(run.dataset_name)}</span><span class="cell-sub">${esc(modelNames)}</span></td><td>${statusBadge(run.status)}</td><td><div class="progress-label"><div class="progress-track"><div class="progress-bar" style="width:${run.progress}%"></div></div><span class="muted">${run.completed_results}/${run.total_results}</span></div></td><td>${scoreHTML(best)}</td><td class="muted nowrap">${fmtDate(run.created_at)}</td></tr>`;
    }).join("");
    main.innerHTML = `<div class="page-head"><div><h1>评测任务</h1><p>每次运行都保留模型、样本和指标快照，便于回归复测与审计。</p></div><div class="page-actions"><button class="button primary" data-action="new-run">${icon("plus")}新建评测</button></div></div><section class="card"><div class="table-wrap">${runs.length ? `<table><thead><tr><th>任务名称</th><th>数据与模型</th><th>状态</th><th>执行进度</th><th>最佳得分</th><th>创建时间</th></tr></thead><tbody>${rows}</tbody></table>` : emptyState("暂无评测任务", "创建一次多模型对比，平台会自动执行并保存逐条结果。", '<button class="button primary" data-action="new-run">创建第一次评测</button>')}</div></section>`;
  } catch (error) { main.innerHTML = emptyState("任务加载失败", error.message, '<button class="button" data-action="retry-route">重新加载</button>'); }
}

function resultRows(run) {
  const filters = state.resultFilters;
  const search = filters.search.trim().toLowerCase();
  const rows = run.results.filter(row =>
    (!filters.model || row.model_id === filters.model) &&
    (!filters.category || row.category === filters.category) &&
    (!filters.status || row.status === filters.status) &&
    (!search || `${row.input} ${row.output} ${row.error}`.toLowerCase().includes(search))
  );
  if (!rows.length) return emptyState("没有符合条件的结果", "调整筛选条件后再试。");
  return `<div class="result-list">${rows.map(row => `<article class="result-card" data-action="view-result" data-id="${esc(row.id)}"><div class="result-head">${logo({ provider: row.provider, name: row.model_name }, true)}<strong>${esc(row.model_name)}</strong><span class="badge">${esc(row.category)}</span>${row.status === "error" ? '<span class="badge danger">调用失败</span>' : ""}${scoreHTML(row.score)}</div><p class="result-input">${esc(row.input)}</p><div class="result-output">${esc(row.output || row.error || "暂无输出")}</div><div class="result-foot"><span>${row.latency_ms} ms</span><span>${fmtNumber(row.prompt_tokens + row.completion_tokens)} Token</span><span>¥${Number(row.cost).toFixed(4)}</span><span>点击查看完整对比</span></div></article>`).join("")}</div>`;
}

function renderRun(run) {
  state.currentRun = run;
  const best = run.summary[0]?.average_score;
  const avgLatency = run.summary.length ? Math.round(run.summary.reduce((sum, row) => sum + row.average_latency_ms, 0) / run.summary.length) : 0;
  const totalCost = run.summary.reduce((sum, row) => sum + row.cost, 0);
  const summaries = run.summary.length ? `<div class="model-summary-list">${run.summary.map(row => `<div class="model-summary"><div class="model-summary-main"><div class="model-summary-name">${logo(row, true)}<div><strong>${esc(row.model_name)}</strong><small>${esc(provider(row.provider).short_name)} · ${row.success}/${row.total} 成功</small></div></div>${scoreHTML(row.average_score)}<div class="progress-label"><div class="progress-track"><div class="progress-bar" style="width:${row.average_score || 0}%"></div></div><span class="muted">${row.success_rate}%</span></div><div class="summary-metric"><span>平均延迟</span><strong>${row.average_latency_ms} ms</strong></div><div class="summary-metric"><span>总 Token</span><strong>${fmtNumber(row.total_tokens)}</strong></div><div class="summary-metric"><span>估算成本</span><strong>¥${row.cost.toFixed(4)}</strong></div></div></div>`).join("")}</div>` : emptyState("等待评测结果", "任务正在排队或执行，结果生成后会自动显示。");
  const models = [...new Map(run.results.map(row => [row.model_id, row.model_name])).entries()];
  const categories = [...new Set(run.results.map(row => row.category))];
  const f = state.resultFilters;
  main.innerHTML = `<div class="page-head"><div><div style="display:flex;align-items:center;gap:10px;margin-bottom:7px"><h1 style="margin:0">${esc(run.name)}</h1>${statusBadge(run.status)}</div><p>${esc(run.dataset_name)} · ${run.id} · 创建于 ${fmtDate(run.created_at)}</p></div><div class="page-actions"><a class="button" href="/api/runs/${esc(run.id)}/export/html">${icon("download")}HTML 报告</a><a class="button" href="/api/runs/${esc(run.id)}/export/md">${icon("download")}Markdown</a><a class="button" href="/api/runs/${esc(run.id)}/export/csv">CSV</a><a class="button" href="/api/runs/${esc(run.id)}/export/json">JSON</a></div></div>
    ${["pending", "running"].includes(run.status) ? `<div class="info-box" style="margin-bottom:18px"><span class="spinner"></span> 正在执行 ${run.completed_results}/${run.total_results} 条结果，页面会自动刷新。单条失败不会中断其他样本。</div>` : ""}
    ${run.error ? `<div class="info-box warning" style="margin-bottom:18px">${esc(run.error)}</div>` : ""}
    <section class="summary-grid"><div class="mini-stat"><span>最佳模型得分</span><strong class="${scoreClass(best)}">${scoreText(best)}</strong></div><div class="mini-stat"><span>候选模型</span><strong>${run.summary.length || run.config.model_ids.length}</strong></div><div class="mini-stat"><span>平均响应延迟</span><strong>${avgLatency}<small> ms</small></strong></div><div class="mini-stat"><span>总估算成本</span><strong>¥${totalCost.toFixed(4)}</strong></div></section>
    <section style="margin-bottom:26px"><div class="card-head" style="padding-left:0;border:0"><div><h2>模型横向对比</h2><p>按总分排序；延迟、Token 与成本用于辅助选型，不代表质量得分。</p></div></div>${summaries}</section>
    <section><div class="card-head" style="padding-left:0;border:0"><div><h2>逐条评测结果</h2><p>点击结果卡片，查看输入、参考答案、完整输出与评分理由。</p></div><span class="muted">${run.results.length} 条记录</span></div>
    <div class="card"><div class="filter-bar"><select class="select" data-filter="model"><option value="">全部模型</option>${models.map(([id, name]) => `<option value="${esc(id)}" ${f.model === id ? "selected" : ""}>${esc(name)}</option>`).join("")}</select><select class="select" data-filter="category"><option value="">全部分类</option>${categories.map(value => `<option value="${esc(value)}" ${f.category === value ? "selected" : ""}>${esc(value)}</option>`).join("")}</select><select class="select" data-filter="status"><option value="">全部状态</option><option value="success" ${f.status === "success" ? "selected" : ""}>成功</option><option value="error" ${f.status === "error" ? "selected" : ""}>失败</option></select><input class="input search" data-filter="search" value="${esc(f.search)}" placeholder="搜索输入或模型输出…"></div><div class="card-body" id="result-list">${resultRows(run)}</div></div></section>`;
}

async function loadRun(id, initial = false) {
  if (initial) { main.innerHTML = pageLoading("正在加载评测结果…"); state.resultFilters = { model: "", category: "", status: "", search: "" }; }
  try {
    const run = await api(`/api/runs/${encodeURIComponent(id)}`);
    if (!location.hash.includes(`/runs/${id}`)) return;
    renderRun(run);
    if (["pending", "running"].includes(run.status)) state.poll = setTimeout(() => loadRun(id), 1200);
  } catch (error) { if (initial) main.innerHTML = emptyState("任务加载失败", error.message, '<a class="button" href="#/runs">返回任务列表</a>'); }
}

function openModelModal(id = "") {
  const editing = id ? modelById(id) : null;
  const options = state.providers.map(item => `<option value="${esc(item.id)}" ${item.id === "deepseek" ? "selected" : ""}>${esc(item.name)}</option>`).join("");
  openModal(`${modalHeader(editing ? "编辑模型" : "接入模型", editing ? "修改后保存即可生效；Kimi 配置变化会使旧 KVV 准入失效" : "任何兼容 OpenAI Chat Completions 的服务都可接入")}<form id="model-form" data-id="${editing ? esc(editing.id) : ""}"><div class="modal-body"><div class="form-field"><label>模型供应商 <em>*</em></label><select class="select" name="provider" id="model-provider">${options}</select><small id="provider-description"></small></div><div class="form-grid"><div class="form-field"><label>显示名称 <em>*</em></label><input class="input" name="name" required maxlength="100" placeholder="例如：DeepSeek 生产环境"></div><div class="form-field"><label>模型 ID <em>*</em></label><input class="input mono" name="model" required maxlength="200"></div><div class="form-field full"><label>API Base URL</label><input class="input mono" name="base_url"><small>通常填写到 /v1 或厂商指定版本路径，无需重复添加 /chat/completions。</small></div><div class="form-field full"><label>API Key</label><input class="input mono" type="password" name="api_key" autocomplete="new-password" placeholder="留空则读取厂商对应环境变量"><small id="key-hint">密钥只写入本地 data/hengjian.db，列表与详情接口不会返回密钥。</small></div><div class="form-field"><label>输入单价（¥ / 百万 Token）</label><input class="input" type="number" name="input_price" min="0" step="0.0001" value="0"></div><div class="form-field"><label>输出单价（¥ / 百万 Token）</label><input class="input" type="number" name="output_price" min="0" step="0.0001" value="0"></div><div class="form-field full"><label>额外请求参数（JSON，可选）</label><textarea class="textarea code" style="min-height:90px" name="extra_body" spellcheck="false">{}</textarea><small>例如 {"thinking":{"type":"enabled"},"temperature":1}；测试时优先使用此处配置，未设置 temperature 则不强行发送。</small></div></div></div><div class="modal-foot"><button type="button" class="button" data-action="close-modal">取消</button><button type="submit" class="button primary">保存模型</button></div></form>`, "large");
  updateProviderFields();
  if (editing) {
    const form = document.getElementById("model-form");
    for (const key of ["provider", "name", "model", "base_url", "input_price", "output_price"]) {
      form.elements[key].value = editing[key] ?? "";
    }
    form.elements.extra_body.value = JSON.stringify(editing.extra_body || {}, null, 2);
    form.elements.api_key.placeholder = editing.has_api_key ? "留空则保留当前密钥；输入新值则替换" : "留空则读取厂商对应环境变量";
    updateProviderFields(false);
    if (editing.key_source === "local") {
      const clearKey = document.createElement("label");
      clearKey.className = "check-inline";
      clearKey.style.marginTop = "10px";
      clearKey.innerHTML = '<input type="checkbox" name="clear_api_key"> 清除已保存密钥，改用环境变量或服务自身鉴权';
      form.elements.api_key.closest(".form-field").appendChild(clearKey);
    }
  }
}

function updateProviderFields(resetValues = true) {
  const select = document.getElementById("model-provider");
  if (!select) return;
  const meta = provider(select.value);
  const form = document.getElementById("model-form");
  if (resetValues) {
    form.elements.model.value = meta.default_model || "";
    form.elements.base_url.value = meta.base_url || "";
    form.elements.name.value = meta.id === "custom" ? "自定义模型" : `${meta.short_name} · 默认配置`;
  }
  document.getElementById("provider-description").textContent = meta.description || "";
  document.getElementById("key-hint").textContent = meta.env_key ? `可留空并设置环境变量 ${meta.env_key}；界面填写的密钥仅保存到本地数据库。` : "此接入方式无需密钥，或使用自定义服务自身鉴权。";
}

function openTestModel(id) {
  const model = modelById(id);
  if (!model) return;
  openModal(`${modalHeader(`测试 · ${model.name}`, model.model)}<form id="test-model-form" data-id="${esc(id)}"><div class="modal-body"><div class="form-field"><label>测试提示词</label><textarea class="textarea" name="prompt" required>请用一句话介绍你自己。</textarea></div><div id="test-result" aria-live="polite"></div></div><div class="modal-foot"><span class="foot-note">真实模型调用会产生厂商费用</span><button class="button" type="button" data-action="close-modal">关闭</button><button class="button primary" type="submit">${icon("play")}发送测试</button></div></form>`);
}

function modelTestResultHTML(result) {
  const content = String(result.content || "");
  const reasoning = String(result.reasoning_content || "");
  const totalTokens = Number(result.prompt_tokens || 0) + Number(result.completion_tokens || 0);
  return `<section class="test-response" aria-label="模型测试结果">
    <div class="test-response-head">
      <span class="test-response-check">${icon("check")}</span>
      <div class="test-response-title"><h3>模型响应成功</h3><p>本次调用已完成</p></div>
      <div class="test-response-metrics">
        <span title="响应延迟">${icon("clock")}<strong>${fmtNumber(result.latency_ms)}</strong><small>ms</small></span>
        <span title="输入与输出 Token 总数">${icon("token")}<strong>${fmtNumber(totalTokens)}</strong><small>Token</small></span>
      </div>
    </div>
    <article class="test-answer">
      <header><div class="test-section-title"><span>${icon("spark")}</span><h4>最终回答</h4></div><button class="test-copy" type="button" data-action="copy-test-response">${icon("copy")}复制</button></header>
      <div class="test-answer-content" id="test-answer-content">${esc(content || "模型未返回可见文本内容。")}</div>
    </article>
    ${reasoning ? `<details class="test-reasoning"><summary><span class="test-section-title"><span>${icon("model")}</span><span><strong>思考过程</strong><small>点击展开 · 内容过长时可独立滚动</small></span></span>${icon("chevron")}</summary><div class="test-reasoning-content">${esc(reasoning)}</div></details>` : ""}
    <div class="test-response-foot"><span>输入 ${fmtNumber(result.prompt_tokens)} Token</span><i></i><span>输出 ${fmtNumber(result.completion_tokens)} Token</span></div>
  </section>`;
}

function openDatasetModal() {
  const example = JSON.stringify([
    { input: "用一句话解释什么是检索增强生成。", reference: "检索增强生成是先检索相关资料，再让模型依据资料生成回答的技术。", expected_keywords: ["检索", "资料"], category: "知识问答" },
    { input: "计算 18 与 24 的最大公约数。", reference: "最大公约数是 6。", expected_keywords: ["6"], category: "数学推理" },
  ], null, 2);
  openModal(`${modalHeader("新建数据集", "每个样本至少包含 input；reference 与 expected_keywords 用于自动评分")}<div class="modal-body"><div class="segmented"><button class="active" data-action="dataset-mode" data-mode="manual">JSON 录入</button><button data-action="dataset-mode" data-mode="import">文件导入</button></div><form id="dataset-form" data-panel="manual"><div class="form-grid"><div class="form-field"><label>数据集名称 <em>*</em></label><input class="input" name="name" required placeholder="例如：客服场景回归集"></div><div class="form-field"><label>描述</label><input class="input" name="description" placeholder="说明适用业务与评测目标"></div></div><div class="form-field" style="margin-top:16px"><label>样本 JSON 数组 <em>*</em></label><textarea class="textarea code" name="items" required spellcheck="false">${esc(example)}</textarea><small>字段：input（必填）、reference、expected_keywords、category、metadata；单次最多 2000 条。</small></div><div class="modal-foot" style="margin:0 -24px -22px;padding:15px 24px"><button type="button" class="button" data-action="close-modal">取消</button><button type="submit" class="button primary">创建数据集</button></div></form><form id="dataset-import-form" data-panel="import" hidden><div class="form-grid"><div class="form-field"><label>数据集名称</label><input class="input" name="name" placeholder="留空则使用文件名"></div><div class="form-field"><label>描述</label><input class="input" name="description"></div></div><div class="upload-zone" style="margin-top:16px">${icon("upload")}<p><strong>选择 UTF-8 编码的数据文件</strong></p><input type="file" name="file" accept=".json,.jsonl,.ndjson,.csv" required><p class="muted">支持 .json / .jsonl / .csv，最大 2 MB</p></div><div class="info-box" style="margin-top:16px">CSV 表头需包含 input，可选 reference、expected_keywords、category。多个关键词使用 |、顿号或分号分隔。</div><div class="modal-foot" style="margin:20px -24px -22px"><button type="button" class="button" data-action="close-modal">取消</button><button type="submit" class="button primary">上传并创建</button></div></form></div>`, "large");
}

async function openBenchmarkModal() {
  openModal(`${modalHeader("公开 Benchmark", "正在读取数据目录…")}<div class="modal-body">${pageLoading()}</div>`, "xlarge");
  try {
    if (!state.benchmarks.length) state.benchmarks = (await api("/api/benchmarks")).items;
    const options = state.benchmarks.map(spec => `<label class="benchmark-option"><input type="radio" name="benchmark_id" value="${esc(spec.id)}" ${spec.id === "gsm8k" ? "checked" : ""} required><span class="benchmark-option-main"><span class="benchmark-option-title"><strong>${esc(spec.name)}</strong><span class="badge ${spec.recommended_metrics.includes("benchmark") ? "success" : "warning"}">${spec.recommended_metrics.includes("benchmark") ? "离线评分" : "LLM 裁判"}</span></span><span class="benchmark-source mono">${esc(spec.dataset)} · ${esc(spec.config)} · ${esc(spec.split)}</span><span class="benchmark-description">${esc(spec.description)}</span><span class="benchmark-meta">上游 ${fmtNumber(spec.total_rows)} 条 · ${esc(spec.score_scope)} · 许可：${esc(spec.license)}</span></span><a class="icon-button" href="${esc(spec.source_url)}" target="_blank" rel="noreferrer" title="查看上游数据集">${icon("arrow")}</a></label>`).join("");
    modalRoot.querySelector(".modal").innerHTML = `${modalHeader("公开 Benchmark", "优先通过 HF Mirror Parquet 按需读取，失败回退 Dataset Server；固定 split + offset + count，便于复现")}<form id="benchmark-import-form"><div class="modal-body"><div class="info-box" style="margin-bottom:16px">导入阶段只下载数据，不调用模型。TruthfulQA 与 IFBench 默认需要裁判模型，后续评测会产生额外费用；其得分仅作诊断，不等同于官方榜单。</div><div class="benchmark-list">${options}</div><div class="form-grid" style="margin-top:18px"><div class="form-field"><label>导入条数 <em>*</em></label><input class="input" type="number" name="count" min="1" max="500" value="50" required><small>单次 1–500 条</small></div><div class="form-field"><label>上游 offset <em>*</em></label><input class="input" type="number" name="offset" min="0" value="0" required><small>从 0 开始，不随机切片</small></div><div class="form-field full"><label>自定义数据集名称</label><input class="input" name="name" maxlength="100" placeholder="留空则自动包含 Benchmark、split 和行号范围"></div></div></div><div class="modal-foot"><span class="foot-note">RAGBench 的 Dataset Card 未声明许可证，再分发前请核对上游条款。</span><button class="button" type="button" data-action="close-modal">取消</button><button class="button primary" type="submit">${icon("download")}下载并导入</button></div></form>`;
  } catch (error) { toast(error.message, "error"); closeModal(); }
}

async function openDataset(id, offset = 0) {
  openModal(`${modalHeader("数据集详情", "正在读取样本…")}<div class="modal-body">${pageLoading()}</div>`, "xlarge");
  try {
    const data = await api(`/api/datasets/${encodeURIComponent(id)}?offset=${offset}&limit=100`);
    const rows = data.items.map((item, index) => `<tr><td class="muted">${data.offset + index + 1}</td><td><span class="badge">${esc(item.category)}</span></td><td style="min-width:280px;white-space:pre-wrap">${esc(item.input)}</td><td style="min-width:250px;white-space:pre-wrap">${esc(item.reference || "—")}</td><td>${item.expected_keywords.map(word => `<span class="keyword">${esc(word)}</span>`).join("") || "—"}</td></tr>`).join("");
    const provenance = data.metadata?.benchmark_id ? `<div class="info-box" style="margin-bottom:12px"><strong>${esc(data.metadata.source_dataset)}</strong> · ${esc(data.metadata.source_config)} · ${esc(data.metadata.source_split)} · offset ${esc(data.metadata.source_offset)}${data.metadata.locale === "zh-CN" ? "<br><strong>中文机器翻译衍生集：</strong>期望要点为模型生成的诊断标注，非上游官方标注，成绩不可与官方英文榜单混称。" : ""}<br>评分口径：${esc(data.metadata.score_scope)} · 许可：${esc(data.metadata.license)} · <a href="${esc(data.metadata.source_url)}" target="_blank" rel="noreferrer" class="text-button">查看上游来源</a></div>` : "";
    const page = Math.floor(data.offset / data.limit) + 1;
    const pageCount = Math.max(1, Math.ceil(data.item_count / data.limit));
    const rangeStart = data.items.length ? data.offset + 1 : 0;
    const rangeEnd = data.offset + data.items.length;
    const previousOffset = Math.max(0, data.offset - data.limit);
    const nextOffset = data.offset + data.items.length;
    modalRoot.querySelector(".modal").innerHTML = `${modalHeader(data.name, data.description)}<div class="modal-body">${provenance}<div class="info-box" style="margin-bottom:16px">共 ${fmtNumber(data.item_count)} 条样本，每页 ${data.limit} 条分页加载。参考答案用于相似度和完全匹配评分，期望要点用于关键词覆盖评分。</div><div class="table-wrap"><table><thead><tr><th>#</th><th>分类</th><th>输入</th><th>参考答案</th><th>期望要点</th></tr></thead><tbody>${rows}</tbody></table></div></div><div class="modal-foot"><span class="foot-note">${fmtNumber(rangeStart)}–${fmtNumber(rangeEnd)} / ${fmtNumber(data.item_count)} 条 · 第 ${page} / ${pageCount} 页</span><button class="button small" data-action="dataset-page" data-id="${esc(id)}" data-offset="${previousOffset}" ${data.offset === 0 ? "disabled" : ""}>上一页</button><button class="button small" data-action="dataset-page" data-id="${esc(id)}" data-offset="${nextOffset}" ${data.has_more ? "" : "disabled"}>下一页</button><button class="button" data-action="close-modal">关闭</button><button class="button primary" data-action="new-run">用此数据集评测</button></div>`;
  } catch (error) { toast(error.message, "error"); closeModal(); }
}

function openRunModal() {
  if (!state.datasets.length) { toast("请先创建一个数据集", "error"); openDatasetModal(); return; }
  if (!state.models.length) { toast("请先接入一个模型", "error"); openModelModal(); return; }
  const demo = state.models.filter(model => model.provider === "mock");
  const selected = new Set((demo.length ? demo : state.models).slice(0, 3).map(model => model.id));
  openModal(`${modalHeader("新建评测", "选择同一数据集与多个候选模型，执行可复现的横向对比")}<form id="run-form"><div class="modal-body"><div class="form-grid"><div class="form-field"><label>任务名称 <em>*</em></label><input class="input" name="name" required value="中文模型对比 · ${new Date().toLocaleDateString("zh-CN")}"></div><div class="form-field"><label>评测数据集 <em>*</em></label><select class="select" name="dataset_id">${state.datasets.map(dataset => `<option value="${esc(dataset.id)}">${esc(dataset.name)}（${dataset.item_count} 条）</option>`).join("")}</select></div></div><div class="form-section"><h3>候选模型 <em>*</em></h3><p>建议选择 2–5 个模型；任务数 = 样本数 × 模型数。</p></div><div class="checkbox-grid">${state.models.map(model => `<label class="check-card${model.requires_kvv && !model.kvv?.verified ? " gate-locked" : ""}"><input type="checkbox" name="model_ids" value="${esc(model.id)}" ${selected.has(model.id) && (!model.requires_kvv || model.kvv?.verified) ? "checked" : ""} ${model.requires_kvv && !model.kvv?.verified ? "disabled" : ""}><span><strong>${esc(model.name)}</strong><small>${esc(model.model)}${model.requires_kvv ? ` · ${model.kvv?.verified ? "KVV 已通过" : "需先通过完整 KVV"}` : ""}</small></span></label>`).join("")}</div><div id="run-kvv-warning"></div><div class="form-section"><h3>评分方式</h3><p>离线指标可独立运行；裁判评分会额外调用所选裁判模型。</p></div><div class="metric-grid">${[["similarity", "参考相似度", "中文离线初筛"], ["keywords", "要点覆盖", "检查关键信息"], ["exact", "完全匹配", "严格答案校验"], ["benchmark", "Benchmark 专用", "数学/选择/F1/分类"], ["llm_judge", "LLM 裁判", "综合评价质量"]].map(([value, label, desc], index) => `<label class="check-card"><input type="checkbox" name="metrics" value="${value}" ${index < 2 ? "checked" : ""}><span><strong>${label}</strong><small>${desc}</small></span></label>`).join("")}</div><div class="form-field" id="judge-field" style="margin-top:14px" hidden><label>裁判模型 <em>*</em></label><select class="select" name="judge_model_id"><option value="">请选择</option>${state.models.map(model => `<option value="${esc(model.id)}">${esc(model.name)} · ${esc(model.model)}</option>`).join("")}</select><small>演示裁判使用本地启发式生成 JSON，仅用于验证流程；正式结论请选择真实强模型并进行人工抽检。</small></div><details class="advanced"><summary>高级参数：温度、Token、并发与系统提示词</summary><div class="advanced-body"><div class="form-grid"><div class="form-field"><label>温度</label><input class="input" type="number" name="temperature" min="0" max="2" step="0.1" value="0.2"></div><div class="form-field"><label>最大输出 Token</label><input class="input" type="number" name="max_tokens" min="16" max="32768" value="1024"></div><div class="form-field"><label>并发数</label><input class="input" type="number" name="concurrency" min="1" max="10" value="3"></div></div><div class="form-field" style="margin-top:16px"><label>系统提示词</label><textarea class="textarea" name="system_prompt">你是一个严谨、乐于助人的中文助手。请准确、清晰地回答用户问题。</textarea></div></div></details></div><div class="modal-foot"><span class="foot-note" id="run-estimate"></span><button type="button" class="button" data-action="close-modal">取消</button><button type="submit" class="button primary">${icon("play")}开始评测</button></div></form>`, "large");
  applyDatasetProfile();
}

function applyDatasetProfile() {
  const form = document.getElementById("run-form");
  if (!form) return;
  const dataset = state.datasets.find(item => item.id === form.elements.dataset_id.value);
  const recommended = dataset?.metadata?.recommended_metrics;
  if (Array.isArray(recommended) && recommended.length) {
    form.querySelectorAll('input[name="metrics"]').forEach(input => { input.checked = recommended.includes(input.value); });
  }
  if (dataset?.metadata?.recommended_max_tokens) form.elements.max_tokens.value = dataset.metadata.recommended_max_tokens;
  if (dataset?.metadata?.benchmark_id) form.elements.temperature.value = 0;
  updateRunEstimate();
}

function updateRunEstimate() {
  const form = document.getElementById("run-form");
  if (!form) return;
  const models = form.querySelectorAll('input[name="model_ids"]:checked').length;
  const dataset = state.datasets.find(item => item.id === form.elements.dataset_id.value);
  const judge = form.querySelector('input[name="metrics"][value="llm_judge"]').checked;
  const calls = models * (dataset?.item_count || 0) * (judge ? 2 : 1);
  document.getElementById("run-estimate").textContent = `${models} 个模型 · ${dataset?.item_count || 0} 条样本 · 预计 ${calls} 次调用`;
  const blocked = state.models.filter(model => model.requires_kvv && !model.kvv?.verified);
  const warning = document.getElementById("run-kvv-warning");
  if (warning) warning.innerHTML = blocked.length ? `<div class="info-box warning kvv-gate-note">${icon("shield")}<span>${blocked.map(model => esc(model.name)).join("、")} 尚未通过完整 KVV，已禁止勾选。</span><button type="button" class="text-button" data-action="start-kvv" data-id="${esc(blocked[0].id)}">去检测</button></div>` : "";
  const field = document.getElementById("judge-field");
  field.hidden = !judge;
  field.querySelector("select").required = judge;
}

async function renderKvvRuns() {
  main.innerHTML = pageLoading("正在读取 KVV 检测任务…");
  try {
    const runs = (await api("/api/kvv/runs")).items;
    const rows = runs.map(run => `<tr class="clickable" data-action="open-kvv" data-id="${esc(run.id)}"><td><span class="cell-title">${esc(run.model_name)}</span><span class="cell-sub">${esc(run.id)}</span></td><td>${esc(run.profile_name)}</td><td><span class="badge ${run.mode === "full" ? "primary" : ""}">${esc(run.mode_name || KVV_MODE_NAMES[run.mode] || "完整检测")}</span>${run.mode !== "full" ? '<span class="cell-sub">仅诊断 · 不解锁</span>' : ""}</td><td>${kvvStatusBadge(run.status, run.mode)}</td><td><div class="progress-label"><div class="progress-track"><div class="progress-bar" style="width:${run.progress}%"></div></div><span class="muted">${run.completed_stages}/${run.total_stages} 已执行</span></div><span class="cell-sub">${run.passed_stages} 通过 · ${run.failed_stages} 失败 · ${esc(run.current_stage || "—")}</span></td><td class="muted nowrap">${fmtDate(run.created_at)}</td></tr>`).join("");
    main.innerHTML = `<div class="page-head"><div><h1>KVV 准入检测</h1><p>支持完整检测、快速预检和自定义阶段；只有完整检测全部达标才允许 Kimi 参与普通评测。</p></div><div class="page-actions"><button class="button primary" data-action="new-kvv">${icon("plus")}发起 KVV 检测</button></div></div><div class="info-box warning" style="margin-bottom:20px"><strong>检测范围与费用：</strong>完整流程可能运行约 15 小时或更久并产生大量 API 费用；快速预检不执行 Benchmark，但预检仍可能调用模型。自定义阶段按勾选范围计费。DeepSWE 需在 Pier 外部执行并提交报告凭证。</div><section class="card"><div class="table-wrap">${runs.length ? `<table><thead><tr><th>模型 / 任务</th><th>模型系列</th><th>检测模式</th><th>状态</th><th>阶段进度</th><th>创建时间</th></tr></thead><tbody>${rows}</tbody></table>` : emptyState("还没有 KVV 检测", "选择 Kimi 模型和检测范围；快速预检与自定义阶段只生成诊断报告，不解锁普通评测。", '<button class="button primary" data-action="new-kvv">发起第一次检测</button>')}</div></section>`;
  } catch (error) { main.innerHTML = emptyState("KVV 任务加载失败", error.message, '<button class="button" data-action="retry-route">重新加载</button>'); }
}

function openKvvModal(modelId = "") {
  const kimiModels = state.models.filter(model => model.requires_kvv);
  if (!kimiModels.length) { toast("请先在模型接入页添加 Kimi 模型", "error"); return; }
  const selected = kimiModels.find(model => model.id === modelId) || kimiModels[0];
  const judgeOptions = state.models.map(model => `<option value="${esc(model.id)}" ${model.model.includes("k2.6") ? "selected" : ""}>${esc(model.name)} · ${esc(model.model)}</option>`).join("");
  openModal(`${modalHeader("发起 KVV 检测", "完整检测用于准入；快速预检与自定义阶段仅用于诊断")}
    <form id="kvv-form"><div class="modal-body">
      <div class="form-grid">
        <div class="form-field"><label>受检 Kimi 模型 <em>*</em></label><select class="select" name="model_id">${kimiModels.map(model => `<option value="${esc(model.id)}" ${model.id === selected.id ? "selected" : ""}>${esc(model.name)} · ${esc(model.model)}</option>`).join("")}</select><small>结果只适用于当前模型配置；修改模型、端点或请求参数后需要重新检测。</small></div>
        <div class="form-field"><label>模型系列</label><select class="select" name="profile"><option value="auto">自动识别</option><option value="k3_1">K3.1 Pro</option><option value="k3">K3</option><option value="k2">K2 系列</option></select><small>决定官方阶段、请求参数和默认参考值；不确定时保持“自动识别”。</small></div>
        <div class="form-field"><label>Thinking 参数协议</label><select class="select" name="think_mode"><option value="kimi" ${selected.provider === "kimi" ? "selected" : ""}>Kimi 官方协议</option><option value="opensource" ${selected.provider !== "kimi" ? "selected" : ""}>Open-source（vLLM 等）</option></select><small>官方 Kimi 服务选 Kimi；vLLM 等自建服务按其实际协议选择 Open-source。</small></div>
        <div class="form-field"><label>Token 参数名</label><select class="select" name="token_param"><option value="max_tokens">max_tokens</option><option value="max_completion_tokens">max_completion_tokens</option></select><small>选择与当前端点兼容的输出长度字段；不兼容时测试会明确报参数错误。</small></div>
      </div>
      <div class="form-section"><h3>检测模式</h3><p>非完整模式即使全部通过，也不会改变模型的 KVV 准入状态。单阶段失败会保留失败原因并继续执行其余已选阶段，全部结束后汇总结果。</p></div>
      <div class="checkbox-grid kvv-mode-grid">
        <label class="check-card"><input type="radio" name="mode" value="full" checked><span><strong>完整检测</strong><small>全部阶段 · 通过后可解锁</small></span></label>
        <label class="check-card"><input type="radio" name="mode" value="quick"><span><strong>快速预检</strong><small>仅官方预检 · 不解锁</small></span></label>
        <label class="check-card"><input type="radio" name="mode" value="custom"><span><strong>自定义阶段</strong><small>自由勾选 · 不解锁</small></span></label>
      </div>
      <div id="kvv-mode-note" class="info-box" style="margin-top:12px"></div>
      <div id="kvv-custom-stages" hidden><div class="form-section"><h3>选择执行阶段</h3><p>按官方执行顺序运行；BEAM 裁判评分必须同时选择回答生成。</p></div><div class="checkbox-grid kvv-stage-grid" id="kvv-stage-options"></div></div>
      <div class="form-field" id="kvv-judge-field"><label>BEAM 裁判模型 <em>*</em></label><select class="select" name="judge_model_id">${judgeOptions}</select><small>官方脚本示例使用 kimi-k2.6、temperature=1.0；裁判调用会产生额外费用。</small></div>
      <div id="kvv-default-note" class="info-box"></div>
      <div class="form-section"><h3>阶段阈值（0–1）</h3><p id="kvv-stage-summary">正在读取官方阶段与参考值…</p></div>
      <div class="kvv-threshold-guide"><strong>如何填写？</strong><span>实测得分达到或超过阈值，该阶段才记为通过。官方参考值仅作为默认阈值，不是你的实测成绩，也不代表统一合格线；不同任务的评分口径不能直接横向比较。</span></div>
      <div class="form-grid kvv-threshold-grid" id="kvv-thresholds">${pageLoading("正在读取阈值…")}</div>
      <label class="check-inline cost-check"><input type="checkbox" name="acknowledge_cost" value="true" required><span id="kvv-cost-note">我已了解完整 KVV 可能运行约 15 小时或更久，并产生大量受检模型与裁判模型 API 费用。</span></label>
    </div><div class="modal-foot"><button type="button" class="button" data-action="close-modal">取消</button><button type="submit" class="button primary">${icon("shield")}确认并启动</button></div></form>`, "large");
  updateKvvDefaults();
}

function kvvSelectedStageKeys(form, data) {
  const mode = form.elements.mode?.value || "full";
  if (mode === "full") return data.stages.map(stage => stage.stage_key);
  if (mode === "quick") return data.stages.filter(stage => stage.kind === "preflight").map(stage => stage.stage_key);
  return Array.from(form.querySelectorAll('input[name="stage_ids"]:checked')).map(input => input.value);
}

function kvvStageDescription(stageKey) {
  const [family, effort] = stageKey.split("_");
  const base = KVV_STAGE_HELP[stageKey] || KVV_STAGE_HELP[family] || "按照官方 KVV 阶段定义执行并校验结果。";
  let modeHelp = KVV_EFFORT_HELP[effort] || "";
  if (stageKey.endsWith("_non_thinking")) modeHelp = "非思考模式：不启用推理过程。";
  else if (stageKey.endsWith("_thinking")) modeHelp = "思考模式：启用模型推理过程。";
  return `${base}${modeHelp ? ` ${modeHelp}` : ""}`;
}

function renderKvvModePanel(data) {
  const form = document.getElementById("kvv-form");
  if (!form || !data) return;
  const mode = form.elements.mode?.value || "full";
  const container = document.getElementById("kvv-thresholds");
  const previous = {};
  container.querySelectorAll('input[name^="threshold_"]').forEach(input => { previous[input.name] = input.value; });
  document.getElementById("kvv-custom-stages").hidden = mode !== "custom";

  const selectedKeys = kvvSelectedStageKeys(form, data);
  const selected = data.stages.filter(stage => selectedKeys.includes(stage.stage_key));
  const scoreStages = selected.filter(stage => stage.score_required);
  const judgeRequired = selected.some(stage => stage.stage_key === "beam_judge");
  const judgeField = document.getElementById("kvv-judge-field");
  judgeField.hidden = !judgeRequired;
  judgeField.querySelector("select").required = judgeRequired;

  container.innerHTML = scoreStages.length ? scoreStages.map(stage => {
    const key = `threshold_${stage.stage_key}`;
    const value = Object.prototype.hasOwnProperty.call(previous, key) ? previous[key] : (stage.default_threshold ?? "");
    const source = stage.default_threshold == null ? "需自定义阈值" : "官方参考值";
    return `<div class="form-field threshold-field"><div class="threshold-heading"><label for="${esc(key)}">${esc(stage.name)} <em title="此计分阶段必须填写阈值">*</em></label><span class="threshold-source${stage.default_threshold == null ? " custom" : ""}">${source}</span></div><p class="threshold-description">${esc(kvvStageDescription(stage.stage_key))}</p><input class="input" id="${esc(key)}" type="number" name="${esc(key)}" min="0" max="1" step="0.0001" value="${esc(value)}" aria-label="${esc(stage.name)}通过阈值" required><small class="threshold-key">${esc(stage.stage_key)} · 得分 ≥ 此值即通过</small></div>`;
  }).join("") : '<div class="info-box" style="grid-column:1/-1">本次选择没有计分阶段，无需配置阈值。</div>';

  const modeNote = document.getElementById("kvv-mode-note");
  modeNote.className = `info-box${mode === "full" ? "" : " warning"}`;
  const notes = {
    full: `<strong>完整检测 · ${data.stage_count} 个阶段</strong><br>全部阶段及 DeepSWE 外部凭证达标后，才可解锁该模型配置的普通评测。`,
    quick: `<strong>快速预检 · ${data.quick_stage_count} 个阶段</strong><br>只运行官方预检，不执行生成、Benchmark 或 DeepSWE；结果仅用于诊断，不解锁普通评测。`,
    custom: `<strong>自定义阶段 · 已选择 ${selected.length} 个</strong><br>只运行勾选阶段并生成诊断报告；即使全部通过，也不解锁普通评测。`,
  };
  let selectionError = "";
  if (mode === "custom" && !selected.length) selectionError = "请至少选择一个阶段。";
  if (mode === "custom" && selectedKeys.includes("beam_judge") && !selectedKeys.includes("beam_generate")) selectionError = "BEAM 裁判评分必须同时选择 BEAM 回答生成。";
  modeNote.innerHTML = `${notes[mode]}${selectionError ? `<br><strong>${esc(selectionError)}</strong>` : ""}`;
  document.getElementById("kvv-stage-summary").textContent = `本次包含 ${scoreStages.length} 个计分阶段；带 * 的阈值必须填写，取值范围为 0–1。`;
  document.getElementById("kvv-cost-note").textContent = {
    full: "我已了解完整 KVV 可能运行约 15 小时或更久，并产生大量受检模型与裁判模型 API 费用。",
    quick: "我已了解快速预检仍可能调用受检模型并产生少量 API 费用，但不执行付费 Benchmark。",
    custom: "我已了解所选阶段可能产生受检模型与裁判模型 API 调用及相应费用。",
  }[mode];
  const environmentReady = form.dataset.environmentReady === "true";
  form.querySelector('button[type="submit"]').disabled = !environmentReady || Boolean(selectionError);
}

async function updateKvvDefaults() {
  const form = document.getElementById("kvv-form");
  if (!form) return;
  const container = document.getElementById("kvv-thresholds");
  const requestKey = `${form.elements.model_id.value}:${form.elements.profile.value}`;
  form.dataset.defaultsKey = requestKey;
  container.innerHTML = pageLoading("正在读取阈值…");
  try {
    const data = await api(`/api/kvv/defaults?model_id=${encodeURIComponent(form.elements.model_id.value)}&profile=${encodeURIComponent(form.elements.profile.value)}`);
    if (!document.getElementById("kvv-form") || form.dataset.defaultsKey !== requestKey) return;
    form._kvvDefaults = data;
    const kindNames = { preflight: "预检", generation: "生成", benchmark: "Benchmark", external: "外部凭证" };
    document.getElementById("kvv-stage-options").innerHTML = data.stages.map(stage => `<label class="check-card"><input type="checkbox" name="stage_ids" value="${esc(stage.stage_key)}" ${stage.kind === "preflight" ? "checked" : ""}><span><strong>${esc(stage.name)}</strong><small>${esc(kindNames[stage.kind] || stage.kind)} · ${esc(stage.stage_key)}</small></span></label>`).join("");
    const environmentReady = data.repository_ready && data.data_ready && data.uv_ready;
    form.dataset.environmentReady = String(environmentReady);
    const installHint = environmentReady ? "" : `<br><strong>检测环境尚未就绪，启动按钮已禁用。</strong>请在项目根目录执行 <span class="mono">bash scripts/install_kvv.sh</span>，完成官方源码、Git LFS 数据和依赖安装后重试。`;
    document.getElementById("kvv-default-note").innerHTML = `<strong>${esc(data.profile_name)} · 完整 ${data.stage_count} 阶段 / 快速 ${data.quick_stage_count} 阶段</strong><br>${esc(data.threshold_note)}<br><span class="mono">KVV ${esc(data.repository_commit.slice(0, 12) || "未就绪")} · 基准数据 ${data.data_ready ? "已就绪" : "未就绪"} · uv ${data.uv_ready ? "已就绪" : "未安装"}</span>${installHint}`;
    renderKvvModePanel(data);
  } catch (error) {
    if (!document.getElementById("kvv-form")) return;
    container.innerHTML = `<div class="info-box warning">${esc(error.message)}</div>`;
    form.querySelector('button[type="submit"]').disabled = true;
  }
}

function kvvExternalForm(run, stage) {
  if (!stage || !(run.status === "waiting_external" || (run.status === "failed" && stage.status === "failed"))) return "";
  return `<section class="card external-card"><div class="card-head"><div><h2>提交 DeepSWE 外部报告凭证</h2><p>在 Pier 完成 113 个 coding-agent 任务后提交结果。阈值：${Number(stage.threshold).toFixed(4)}</p></div>${kvvStatusBadge(stage.status)}</div><form id="deepswe-form"><div class="modal-body"><div class="info-box warning" style="margin-bottom:16px">该分数与链接由用户申报，衡鉴只校验完整性和阈值，<strong>无法独立核验 Pier 报告真实性</strong>。</div><div class="form-grid"><div class="form-field"><label>DeepSWE 得分（0–1）<em>*</em></label><input class="input" type="number" name="score" min="0" max="1" step="0.0001" value="${stage.score ?? ""}" required></div><div class="form-field"><label>报告 SHA-256（可选）</label><input class="input mono" name="report_sha256" maxlength="64" placeholder="64 位十六进制"></div><div class="form-field full"><label>Pier 报告 URL <em>*</em></label><input class="input" type="url" name="report_url" value="${esc(run.external_evidence?.report_url || "")}" placeholder="https://…" required></div><div class="form-field full"><label>说明</label><textarea class="textarea" name="notes" placeholder="Pier 任务 ID、Kimi-code 版本、执行时间等">${esc(run.external_evidence?.notes || "")}</textarea></div></div></div><div class="modal-foot"><button class="button primary" type="submit">校验并写入凭证</button></div></form></section>`;
}

function renderKvvRun(run) {
  state.currentKvv = run;
  const mode = run.mode || "full";
  const external = run.stages.find(stage => stage.stage_key === "deepswe_external");
  const evidence = run.external_evidence || {};
  const stageRows = run.stages.map(stage => `<tr><td><span class="cell-title">${stage.position + 1}. ${esc(stage.name)}</span><span class="cell-sub">${esc(stage.stage_key)}${stage.details?.official_skip ? " · 官方流程跳过" : ""}</span>${stage.error ? `<span class="cell-sub error-text">${esc(stage.error)}</span>` : ""}</td><td>${kvvStatusBadge(stage.status)}</td><td class="mono">${stage.score == null ? "—" : Number(stage.score).toFixed(4)}</td><td class="mono">${stage.threshold == null ? "—" : Number(stage.threshold).toFixed(4)}</td><td class="muted nowrap">${fmtDate(stage.completed_at || stage.started_at)}</td><td>${stage.has_log ? `<button class="text-button" data-action="view-kvv-log" data-run="${esc(run.id)}" data-id="${esc(stage.id)}">查看日志</button>` : '<span class="muted">—</span>'}</td></tr>`).join("");
  const canRetry = ["failed", "cancelled", "interrupted"].includes(run.status);
  const scopeNotice = mode === "full"
    ? '<div class="info-box" style="margin-bottom:18px"><strong>完整检测：</strong>必须完成全部适用阶段并提交达标 DeepSWE 凭证，才能解锁该模型配置的普通评测。</div>'
    : `<div class="info-box warning" style="margin-bottom:18px"><strong>${esc(KVV_MODE_NAMES[mode])}仅用于诊断：</strong>本任务共 ${run.total_stages} 个所选阶段，即使全部通过也不会标记为完整 KVV 准入，不会解锁普通评测。</div>`;
  const waitingNotice = run.status !== "waiting_external" ? "" : mode === "full"
    ? `<div class="info-box warning" style="margin-bottom:18px">本地阶段已执行完成${run.failed_stages ? `，其中 ${run.failed_stages} 个未通过` : "且均已通过"}。仍可提交 DeepSWE 外部凭证；只有全部阶段达标后，完整 KVV 才会通过。</div>`
    : `<div class="info-box warning" style="margin-bottom:18px">所选本地阶段已执行完成${run.failed_stages ? `，其中 ${run.failed_stages} 个未通过` : ""}。DeepSWE 凭证只用于完成本次自定义检测，仍不会解锁普通评测。</div>`;
  main.innerHTML = `<div class="page-head"><div><div style="display:flex;align-items:center;gap:10px;margin-bottom:7px;flex-wrap:wrap"><h1 style="margin:0">${esc(run.model_name)}</h1><span class="badge ${mode === "full" ? "primary" : ""}">${esc(run.mode_name || KVV_MODE_NAMES[mode])}</span>${kvvStatusBadge(run.status, mode)}</div><p>${esc(run.profile_name)} · ${esc(run.id)} · Thinking ${esc(run.think_mode)} · 当前：${esc(run.current_stage || "—")}</p></div><div class="page-actions"><a class="button" href="#/kvv">返回列表</a><a class="button" href="/api/kvv/runs/${esc(run.id)}/export/html">${icon("download")}HTML 报告</a><a class="button" href="/api/kvv/runs/${esc(run.id)}/export/md">${icon("download")}Markdown</a><a class="button" href="/api/kvv/runs/${esc(run.id)}/export/json">JSON</a>${["pending", "running"].includes(run.status) ? `<button class="button danger" data-action="cancel-kvv" data-id="${esc(run.id)}">取消检测</button>` : ""}${canRetry ? `<button class="button primary" data-action="retry-kvv" data-id="${esc(run.id)}">${icon("play")}断点续跑</button>` : ""}</div></div>
    ${scopeNotice}${waitingNotice}
    ${run.error ? `<div class="info-box warning" style="margin-bottom:18px">${esc(run.error)}</div>` : ""}
    <section class="summary-grid"><div class="mini-stat"><span>已通过阶段</span><strong>${run.passed_stages}<small> / ${run.total_stages}</small></strong></div><div class="mini-stat"><span>未通过阶段</span><strong>${run.failed_stages}<small> 项</small></strong></div><div class="mini-stat"><span>执行进度</span><strong>${run.progress}<small>% · ${run.completed_stages}/${run.total_stages}</small></strong></div><div class="mini-stat"><span>KVV 提交</span><strong class="mono medium-value">${esc(run.repository_commit.slice(0, 12))}</strong></div></section>
    ${evidence.report_url ? `<div class="info-box" style="margin-bottom:18px">DeepSWE 凭证：${esc(evidence.source || "外部提交")} · ${evidence.independently_verified ? "已独立核验" : "未独立核验"} · <a class="text-button" href="${esc(evidence.report_url)}" target="_blank" rel="noopener noreferrer">打开报告</a>${evidence.report_sha256 ? ` · <span class="mono">SHA ${esc(evidence.report_sha256)}</span>` : ""}</div>` : ""}
    ${kvvExternalForm(run, external)}
    <section class="card"><div class="card-head"><div><h2>阶段执行记录</h2><p>单阶段失败会标记原因并继续其余阶段；预检必须退出码为 0，计分阶段必须生成有效成绩且达到阈值。</p></div><span class="muted">${fmtDate(run.created_at)}</span></div><div class="table-wrap"><table><thead><tr><th>阶段</th><th>状态</th><th>得分</th><th>阈值</th><th>最近时间</th><th>日志</th></tr></thead><tbody>${stageRows}</tbody></table></div></section>`;
}

async function loadKvvRun(id, initial = false) {
  if (initial) main.innerHTML = pageLoading("正在加载 KVV 报告…");
  try {
    const previousStatus = state.currentKvv?.status;
    const run = await api(`/api/kvv/runs/${encodeURIComponent(id)}`);
    if (!location.hash.includes(`/kvv/${id}`)) return;
    if (run.status === "passed" && previousStatus !== "passed") await refreshCommon();
    renderKvvRun(run);
    if (["pending", "running"].includes(run.status)) state.poll = setTimeout(() => loadKvvRun(id), 2000);
  } catch (error) { if (initial) main.innerHTML = emptyState("KVV 报告加载失败", error.message, '<a class="button" href="#/kvv">返回检测列表</a>'); }
}

async function openKvvLog(runId, stageId) {
  openModal(`${modalHeader("阶段执行日志", "日志写入前已对 API Key 与 Bearer 凭据脱敏")}<div class="modal-body">${pageLoading("正在读取日志…")}</div>`, "xlarge");
  try {
    const data = await api(`/api/kvv/runs/${encodeURIComponent(runId)}/logs/${encodeURIComponent(stageId)}?tail=500`);
    modalRoot.querySelector(".modal-body").innerHTML = `<pre class="log-viewer">${esc(data.content || "暂无日志")}</pre>`;
  } catch (error) { modalRoot.querySelector(".modal-body").innerHTML = `<div class="info-box warning">${esc(error.message)}</div>`; }
}

function openResult(id) {
  const row = state.currentRun?.results.find(item => item.id === id);
  if (!row) return;
  const metrics = Object.entries(row.metric_scores || {}).map(([key, value]) => `<span class="metric-pill">${esc(METRIC_NAMES[key] || key)}：<strong>${scoreText(value)}</strong></span>`).join("") || '<span class="muted">未产生可用评分</span>';
  openModal(`${modalHeader(row.model_name, `${row.category} · ${row.status === "success" ? "调用成功" : "调用失败"}`)}<div class="modal-body"><div style="display:flex;align-items:center;gap:12px;margin-bottom:18px">${scoreHTML(row.score)}<div class="metric-pills">${metrics}</div></div><div class="detail-grid"><div class="detail-block full"><h4>用户输入</h4><div class="detail-content">${esc(row.input)}</div></div><div class="detail-block"><h4>参考答案</h4><div class="detail-content">${esc(row.reference || "（未提供）")}</div></div><div class="detail-block"><h4>期望要点</h4><div class="detail-content">${row.expected_keywords.map(word => `<span class="keyword">${esc(word)}</span>`).join("") || "（未提供）"}</div></div><div class="detail-block full"><h4>模型完整输出</h4><div class="detail-content">${esc(row.output || "（无输出）")}</div></div>${row.error ? `<div class="detail-block full"><h4>错误信息</h4><div class="info-box warning">${esc(row.error)}</div></div>` : ""}${row.judge_reason ? `<div class="detail-block full"><h4>裁判理由 / 评分说明</h4><div class="info-box">${esc(row.judge_reason)}</div></div>` : ""}</div><div class="result-foot" style="margin-top:18px"><span>延迟 ${row.latency_ms} ms</span><span>输入 ${row.prompt_tokens} Token</span><span>输出 ${row.completion_tokens} Token</span><span>估算 ¥${row.cost.toFixed(4)}</span></div></div><div class="modal-foot"><button class="button" data-action="copy-result" data-id="${esc(id)}">${icon("copy")}复制回答</button><button class="button primary" data-action="close-modal">关闭</button></div>`, "xlarge");
}

async function handleSubmit(event) {
  const form = event.target;
  if (!(form instanceof HTMLFormElement)) return;
  const handlers = ["model-form", "test-model-form", "dataset-form", "dataset-import-form", "benchmark-import-form", "run-form", "kvv-form", "deepswe-form"];
  if (!handlers.includes(form.id)) return;
  event.preventDefault();
  setBusy(form, true);
  try {
    if (form.id === "model-form") {
      const values = Object.fromEntries(new FormData(form));
      values.input_price = Number(values.input_price || 0); values.output_price = Number(values.output_price || 0);
      try { values.extra_body = JSON.parse(values.extra_body || "{}"); } catch { throw new Error("额外请求参数不是有效 JSON"); }
      const modelId = form.dataset.id;
      if (modelId) values.clear_api_key = Boolean(form.elements.clear_api_key?.checked);
      await api(modelId ? `/api/models/${encodeURIComponent(modelId)}` : "/api/models", { method: modelId ? "PUT" : "POST", body: values });
      await refreshCommon(); closeModal(); toast(modelId ? "模型配置已更新" : "模型已接入"); renderModels();
    }
    if (form.id === "test-model-form") {
      const resultRoot = document.getElementById("test-result");
      resultRoot.innerHTML = `<div class="test-request-loading"><span class="spinner"></span><div><strong>正在等待模型响应</strong><p>已发送测试提示词，请稍候…</p></div></div>`;
      let result;
      try {
        result = await api(`/api/models/${encodeURIComponent(form.dataset.id)}/test`, { method: "POST", body: { prompt: form.elements.prompt.value } });
      } catch (error) {
        resultRoot.innerHTML = `<div class="test-request-error" role="alert"><span>${icon("alert")}</span><div><strong>模型调用失败</strong><p>${esc(error.message)}</p></div></div>`;
        toast("模型调用失败，请查看响应区详情", "error");
        return;
      }
      resultRoot.innerHTML = modelTestResultHTML(result);
      toast("模型调用成功");
    }
    if (form.id === "kvv-form") {
      const values = new FormData(form);
      const thresholds = {};
      for (const [key, value] of values.entries()) if (key.startsWith("threshold_")) thresholds[key.slice(10)] = Number(value);
      const mode = values.get("mode") || "full";
      const run = await api("/api/kvv/runs", { method: "POST", body: {
        model_id: values.get("model_id"), profile: values.get("profile"), mode,
        stage_ids: mode === "custom" ? values.getAll("stage_ids") : [],
        think_mode: values.get("think_mode"), token_param: values.get("token_param"),
        judge_model_id: values.get("judge_model_id") || null, thresholds,
        acknowledge_cost: values.get("acknowledge_cost") === "true",
      } });
      closeModal(); toast(`${KVV_MODE_NAMES[run.mode] || "KVV 检测"}已启动，可在详情页查看阶段进度`); location.hash = `#/kvv/${run.id}`;
    }
    if (form.id === "deepswe-form") {
      const values = Object.fromEntries(new FormData(form));
      values.score = Number(values.score);
      const run = await api(`/api/kvv/runs/${encodeURIComponent(state.currentKvv.id)}/deepswe`, { method: "POST", body: values });
      await refreshCommon(); renderKvvRun(run);
      const message = run.status !== "passed" ? "DeepSWE 未达到阈值"
        : run.mode === "full" ? "完整 KVV 已通过，该 Kimi 模型现在可参与普通评测"
        : "自定义检测已完成，但未通过完整准入，普通评测仍保持锁定";
      toast(message, run.status === "passed" ? "success" : "error");
    }
    if (form.id === "dataset-form") {
      const values = Object.fromEntries(new FormData(form));
      let items;
      try { items = JSON.parse(values.items); } catch { throw new Error("样本内容不是有效 JSON"); }
      if (!Array.isArray(items) || !items.length) throw new Error("样本必须是非空 JSON 数组");
      await api("/api/datasets", { method: "POST", body: { name: values.name, description: values.description, items } });
      await refreshCommon(); closeModal(); toast(`数据集已创建，共 ${items.length} 条样本`); renderDatasets();
    }
    if (form.id === "dataset-import-form") {
      const values = new FormData(form);
      const data = await api("/api/datasets/import", { method: "POST", body: values });
      await refreshCommon(); closeModal(); toast(`文件已导入为「${data.name}」`); renderDatasets();
    }
    if (form.id === "benchmark-import-form") {
      const values = Object.fromEntries(new FormData(form));
      const benchmarkId = values.benchmark_id;
      if (!benchmarkId) throw new Error("请选择一个公开 Benchmark");
      const data = await api(`/api/benchmarks/${encodeURIComponent(benchmarkId)}/import`, {
        method: "POST",
        body: { count: Number(values.count), offset: Number(values.offset), name: values.name || "" },
      });
      await refreshCommon(); closeModal(); toast(`已导入「${data.name}」`); renderDatasets();
    }
    if (form.id === "run-form") {
      const values = new FormData(form);
      const modelIds = values.getAll("model_ids");
      const metrics = values.getAll("metrics");
      if (!modelIds.length) throw new Error("请至少选择一个候选模型");
      if (!metrics.length) throw new Error("请至少选择一种评分方式");
      const payload = {
        name: values.get("name"), dataset_id: values.get("dataset_id"), model_ids: modelIds, metrics,
        judge_model_id: values.get("judge_model_id") || null,
        temperature: Number(values.get("temperature")), max_tokens: Number(values.get("max_tokens")),
        concurrency: Number(values.get("concurrency")), system_prompt: values.get("system_prompt"),
      };
      const run = await api("/api/runs", { method: "POST", body: payload });
      closeModal(); toast("评测任务已启动"); location.hash = `#/runs/${run.id}`;
    }
  } catch (error) { toast(error.message, "error"); }
  finally { setBusy(form, false); }
}

document.addEventListener("click", async event => {
  const target = event.target.closest("[data-action]");
  if (!target) return;
  const action = target.dataset.action;
  if (action === "toggle-menu") document.getElementById("sidebar").classList.toggle("open");
  if (action === "close-modal") closeModal();
  if (action === "retry-route") route();
  if (action === "new-run") openRunModal();
  if (action === "add-model") openModelModal();
  if (action === "edit-model") openModelModal(target.dataset.id);
  if (action === "test-model") openTestModel(target.dataset.id);
  if (action === "model-kvv") {
    const model = modelById(target.dataset.id);
    if (model?.kvv?.verified) location.hash = `#/kvv/${model.kvv.verified_run_id}`;
    else openKvvModal(target.dataset.id);
  }
  if (action === "new-kvv") openKvvModal();
  if (action === "start-kvv") openKvvModal(target.dataset.id);
  if (action === "open-kvv") location.hash = `#/kvv/${target.dataset.id}`;
  if (action === "view-kvv-log") await openKvvLog(target.dataset.run, target.dataset.id);
  if (action === "retry-kvv") {
    try { await api(`/api/kvv/runs/${encodeURIComponent(target.dataset.id)}/retry`, { method: "POST" }); toast("已从最近断点续跑"); await loadKvvRun(target.dataset.id); } catch (error) { toast(error.message, "error"); }
  }
  if (action === "cancel-kvv") {
    if (confirm("确定取消当前 KVV 检测吗？已通过的阶段会保留，之后可从断点续跑。")) {
      try { await api(`/api/kvv/runs/${encodeURIComponent(target.dataset.id)}/cancel`, { method: "POST" }); toast("检测已取消"); await loadKvvRun(target.dataset.id); } catch (error) { toast(error.message, "error"); }
    }
  }
  if (action === "delete-model") {
    const model = modelById(target.dataset.id);
    if (model && confirm(`确定删除「${model.name}」吗？历史评测结果会保留，但新任务无法再选择该模型。`)) {
      try { await api(`/api/models/${encodeURIComponent(model.id)}`, { method: "DELETE" }); await refreshCommon(); renderModels(); toast("模型配置已删除"); } catch (error) { toast(error.message, "error"); }
    }
  }
  if (action === "add-dataset") openDatasetModal();
  if (action === "browse-benchmarks") await openBenchmarkModal();
  if (action === "view-dataset") openDataset(target.dataset.id);
  if (action === "dataset-page") await openDataset(target.dataset.id, Number(target.dataset.offset || 0));
  if (action === "dataset-mode") {
    modalRoot.querySelectorAll("[data-action='dataset-mode']").forEach(button => button.classList.toggle("active", button === target));
    modalRoot.querySelectorAll("[data-panel]").forEach(panel => { panel.hidden = panel.dataset.panel !== target.dataset.mode; });
  }
  if (action === "open-run") location.hash = `#/runs/${target.dataset.id}`;
  if (action === "view-result") openResult(target.dataset.id);
  if (action === "copy-result") {
    const row = state.currentRun?.results.find(item => item.id === target.dataset.id);
    try { await navigator.clipboard.writeText(row?.output || ""); toast("回答已复制"); } catch { toast("浏览器未允许剪贴板访问", "error"); }
  }
  if (action === "copy-test-response") {
    try {
      await navigator.clipboard.writeText(document.getElementById("test-answer-content")?.textContent || "");
      target.innerHTML = `${icon("check")}已复制`;
      toast("最终回答已复制");
    } catch { toast("浏览器未允许剪贴板访问", "error"); }
  }
});

document.addEventListener("change", event => {
  if (event.target.id === "model-provider") updateProviderFields();
  if (event.target.closest("#run-form") && event.target.name === "dataset_id") applyDatasetProfile();
  else if (event.target.closest("#run-form")) updateRunEstimate();
  if (event.target.closest("#kvv-form") && ["model_id", "profile"].includes(event.target.name)) updateKvvDefaults();
  if (event.target.closest("#kvv-form") && ["mode", "stage_ids"].includes(event.target.name)) renderKvvModePanel(event.target.form?._kvvDefaults);
  if (event.target.matches("[data-filter]") && event.target.dataset.filter !== "search") {
    state.resultFilters[event.target.dataset.filter] = event.target.value;
    document.getElementById("result-list").innerHTML = resultRows(state.currentRun);
  }
});
document.addEventListener("input", event => {
  if (event.target.matches('[data-filter="search"]')) {
    state.resultFilters.search = event.target.value;
    document.getElementById("result-list").innerHTML = resultRows(state.currentRun);
  }
});
document.addEventListener("submit", handleSubmit);
modalRoot.addEventListener("click", event => { if (event.target.classList.contains("modal-backdrop")) closeModal(); });
document.addEventListener("keydown", event => { if (event.key === "Escape") closeModal(); });
window.addEventListener("hashchange", route);

async function bootstrap() {
  document.querySelectorAll("[data-icon]").forEach(node => { node.innerHTML = icon(node.dataset.icon); });
  if (!location.hash) history.replaceState(null, "", "#/dashboard");
  try {
    const providerData = await api("/api/providers");
    state.providers = providerData.items;
    await refreshCommon();
    await route();
  } catch (error) { main.innerHTML = emptyState("无法连接衡鉴服务", error.message, '<button class="button" data-action="retry-route">重新连接</button>'); }
}

bootstrap();
