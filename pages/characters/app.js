// 角色管理 Page —— AstrBot Plugin Pages
// 通过 Bridge SDK 与 Dashboard 通信，后端接口定义见 modules/web_api.py

const bridge = window.AstrBotPluginPage;

// 上传接口的路径前缀：bridge 的 upload() 不允许 endpoint 携带 query string，
// 因此 session_id / character_type / character_name 通过路径段传给后端。
const UPLOAD_ENDPOINT = "characters/upload";

const MAX_PREVIEW_LENGTH = 80;

const state = {
  characters: [],
  sessions: [],
  config: null,
  filters: { sessionId: "", characterType: "", keyword: "" },
  selected: new Set(),
  expanded: new Set(),
};

function byId(id) {
  return document.getElementById(id);
}

function createEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function truncate(value, max) {
  const text = value === undefined || value === null ? "" : String(value);
  return text.length > max ? `${text.slice(0, max)}…` : text;
}

function formatTimestamp(timestamp) {
  const value = Number(timestamp);
  if (!value) return "-";
  try {
    return new Date(value * 1000).toLocaleString("zh-CN", { hour12: false });
  } catch (error) {
    return "-";
  }
}

// ==================== 提示 / 遮罩 ====================

function showToast(message, type = "success") {
  const container = byId("toast-container");
  if (!container) return;
  const toast = createEl("div", `toast toast-${type}`, message);
  container.appendChild(toast);
  window.setTimeout(() => {
    toast.classList.add("toast-out");
    window.setTimeout(() => toast.remove(), 300);
  }, 3200);
}

function showNotice(message, type = "warning") {
  const notice = byId("notice");
  notice.textContent = message;
  notice.className = type ? `notice ${type}` : "notice";
}

function setBusy(busy, text = "处理中…") {
  byId("loading-text").textContent = text;
  byId("loading-overlay").classList.toggle("hidden", !busy);
}

// 对话框是 top layer，页面遮罩会被它挡住，因此对话框内单独显示进度
function setDialogStatus(statusId, busy, text) {
  const status = byId(statusId);
  status.replaceChildren();
  status.classList.toggle("hidden", !busy);
  if (!busy) return;
  const spinner = createEl("span", "spinner spinner-sm");
  spinner.setAttribute("aria-hidden", "true");
  status.append(spinner, document.createTextNode(text));
}

// ==================== 数据加载 ====================

async function loadStats() {
  try {
    const stats = await bridge.apiGet("stats");
    renderStats(stats || {});
  } catch (error) {
    showToast(`加载统计失败：${error.message}`, "error");
  }
}

function renderStats(stats) {
  byId("stat-total").textContent = stats.total ?? "-";
  byId("stat-self").textContent = stats.self_count ?? "-";
  byId("stat-character").textContent = stats.character_count ?? "-";
  byId("stat-sessions").textContent = stats.session_count ?? "-";
  renderMilvusStatus(stats);
}

function renderMilvusStatus(stats) {
  const badge = byId("milvus-status");
  const connected = Boolean(stats.milvus_connected);
  badge.textContent = connected ? "Milvus 已连接" : "Milvus 未连接";
  badge.className = `status-badge ${connected ? "status-online" : "status-offline"}`;
  badge.title = connected ? "Milvus 连接正常" : stats.milvus_error || "Milvus 未连接";
}

async function loadSessions() {
  try {
    const data = await bridge.apiGet("sessions");
    state.sessions = Array.isArray(data?.sessions) ? data.sessions : [];
    renderSessionOptions();
  } catch (error) {
    showToast(`加载会话失败：${error.message}`, "error");
  }
}

function renderSessionOptions() {
  const select = byId("filter-session");
  const allOption = createEl("option", null, "全部会话");
  allOption.value = "";
  select.replaceChildren(allOption);
  state.sessions.forEach((session) => {
    const option = createEl("option", null, `${session.session_id}（${session.count}）`);
    option.value = session.session_id;
    select.appendChild(option);
  });
  select.value = state.sessions.some((item) => item.session_id === state.filters.sessionId)
    ? state.filters.sessionId
    : "";

  const datalist = byId("session-options");
  datalist.replaceChildren();
  state.sessions.forEach((session) => {
    const option = document.createElement("option");
    option.value = session.session_id;
    datalist.appendChild(option);
  });
}

async function loadCharacters() {
  const params = {};
  if (state.filters.sessionId) params.session_id = state.filters.sessionId;
  if (state.filters.characterType) params.character_type = state.filters.characterType;
  if (state.filters.keyword) params.keyword = state.filters.keyword;

  try {
    const data = await bridge.apiGet("characters", params);
    state.characters = Array.isArray(data?.characters) ? data.characters : [];
  } catch (error) {
    state.characters = [];
    showToast(`加载角色列表失败：${error.message}`, "error");
  }
  state.selected.clear();
  state.expanded.clear();
  renderTable();
}

async function refreshAll() {
  await Promise.all([loadStats(), loadSessions(), loadCharacters()]);
}

// ==================== 表格渲染 ====================

function renderTable() {
  const tbody = byId("table-body");
  tbody.replaceChildren();
  state.characters.forEach((character) => tbody.appendChild(createRow(character)));
  byId("empty-state").classList.toggle("hidden", state.characters.length > 0);
  updateSelectionUI();
}

function createRow(character) {
  const id = character.id;
  const isSelf = character.character_type === "self";
  const row = document.createElement("tr");

  const checkCell = createEl("td", "col-check");
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.checked = state.selected.has(id);
  checkbox.setAttribute("aria-label", `选择记录 ${id}`);
  checkbox.addEventListener("change", () => {
    if (checkbox.checked) state.selected.add(id);
    else state.selected.delete(id);
    updateSelectionUI();
  });
  checkCell.appendChild(checkbox);
  row.appendChild(checkCell);

  const typeCell = createEl("td", "col-type");
  typeCell.appendChild(
    createEl("span", `type-badge ${isSelf ? "self" : "character"}`, isSelf ? "自身" : "角色"),
  );
  row.appendChild(typeCell);

  const nameCell = createEl("td", "col-name");
  nameCell.textContent = isSelf ? "自身形象" : character.character_name || "(未命名)";
  row.appendChild(nameCell);

  const sessionCell = createEl("td", "col-session");
  const sessionSpan = createEl("span", "cell-session", truncate(character.session_id, 22));
  sessionSpan.title = character.session_id || "";
  sessionCell.appendChild(sessionSpan);
  row.appendChild(sessionCell);

  const textCell = createEl("td", "col-text");
  textCell.appendChild(createTextCell(character, id));
  row.appendChild(textCell);

  const timeCell = createEl(
    "td",
    "col-time cell-muted",
    character.created_at || formatTimestamp(character.timestamp),
  );
  row.appendChild(timeCell);

  const actionCell = createEl("td", "col-actions");
  const actions = createEl("div", "row-actions");
  const editBtn = createEl("button", "btn-link", "编辑");
  editBtn.type = "button";
  editBtn.addEventListener("click", () => openEditDialog(character));
  const deleteBtn = createEl("button", "btn-link danger", "删除");
  deleteBtn.type = "button";
  deleteBtn.addEventListener("click", () => deleteCharacters([id]));
  actions.append(editBtn, deleteBtn);
  actionCell.appendChild(actions);
  row.appendChild(actionCell);

  return row;
}

function createTextCell(character, id) {
  const wrap = document.createElement("div");
  const text = character.text || "";
  const expanded = state.expanded.has(id);
  wrap.appendChild(createEl("div", "cell-text", expanded ? text : truncate(text, MAX_PREVIEW_LENGTH) || "-"));

  if (text.length > MAX_PREVIEW_LENGTH) {
    const toggle = createEl("button", "btn-link expand-toggle", expanded ? "收起" : "展开");
    toggle.type = "button";
    toggle.addEventListener("click", () => {
      if (state.expanded.has(id)) state.expanded.delete(id);
      else state.expanded.add(id);
      renderTable();
    });
    wrap.appendChild(toggle);
  }
  return wrap;
}

function updateSelectionUI() {
  const selectedCount = state.selected.size;
  byId("selected-count").textContent = String(selectedCount);
  byId("batch-delete-btn").disabled = selectedCount === 0;

  const checkAll = byId("check-all");
  checkAll.checked = state.characters.length > 0 && selectedCount === state.characters.length;
  checkAll.indeterminate = selectedCount > 0 && selectedCount < state.characters.length;
}

// ==================== 删除 ====================

async function deleteCharacters(ids) {
  const targets = (ids || []).filter((id) => id !== undefined && id !== null);
  if (!targets.length) return;
  const label = targets.length > 1 ? `选中的 ${targets.length} 条记录` : "这条记录";
  if (!window.confirm(`确定要删除${label}吗？此操作不可恢复。`)) return;

  setBusy(true, "正在删除…");
  try {
    await bridge.apiPost("characters/delete", { ids: targets });
    targets.forEach((id) => state.selected.delete(id));
    showToast(`已删除 ${targets.length} 条记录`, "success");
    await refreshAll();
  } catch (error) {
    showToast(`删除失败：${error.message}`, "error");
  } finally {
    setBusy(false);
  }
}

// ==================== 编辑 ====================

function openEditDialog(character) {
  const dialog = byId("edit-dialog");
  const isSelf = character.character_type === "self";

  byId("edit-id").value = String(character.id);
  const nameInput = byId("edit-name");
  nameInput.value = character.character_name || "";
  nameInput.disabled = isSelf;
  byId("edit-text").value = character.text || "";
  byId("edit-hint").textContent = isSelf
    ? "自身形象记录的角色名必须留空，仅可修改特征描述。"
    : "修改特征描述后会自动重新计算向量。";

  byId("edit-save").disabled = false;
  setDialogStatus("edit-status", false);

  if (dialog.open) dialog.close();
  dialog.showModal();
}

async function handleEditSubmit(event) {
  event.preventDefault();

  const id = Number(byId("edit-id").value);
  const nameInput = byId("edit-name");
  const text = byId("edit-text").value.trim();
  if (!text) {
    showToast("特征描述不能为空", "warning");
    return;
  }

  const payload = { id, text };
  if (!nameInput.disabled) {
    const characterName = nameInput.value.trim();
    if (!characterName) {
      showToast("角色名不能为空", "warning");
      return;
    }
    payload.character_name = characterName;
  }

  byId("edit-save").disabled = true;
  setDialogStatus("edit-status", true, "正在保存…");
  try {
    await bridge.apiPost("characters/update", payload);
    closeDialog(byId("edit-dialog"));
    showToast("保存成功", "success");
    await refreshAll();
  } catch (error) {
    showToast(`保存失败：${error.message}`, "error");
  } finally {
    byId("edit-save").disabled = false;
    setDialogStatus("edit-status", false);
  }
}

// ==================== 新增 ====================

function openAddDialog() {
  const dialog = byId("add-dialog");
  const visionReady = Boolean(state.config && state.config.vision_provider_id);

  byId("add-session").value = state.filters.sessionId || "";
  byId("add-type").value = "self";
  byId("add-name").value = "";
  byId("add-file").value = "";
  byId("add-text").value = "";
  setAddSource("upload");
  updateAddNameState();

  const uploadHint = byId("upload-section").querySelector(".hint");
  uploadHint.textContent = visionReady
    ? "视觉模型分析可能需要数秒，请耐心等待。"
    : "未配置视觉模型提供商，上传识别会失败，请改用手动填写特征描述。";
  uploadHint.className = visionReady ? "hint" : "hint warning-text";

  byId("add-save").disabled = false;
  setDialogStatus("add-status", false);

  if (dialog.open) dialog.close();
  dialog.showModal();
}

function updateAddNameState() {
  const isSelf = byId("add-type").value === "self";
  const nameInput = byId("add-name");
  nameInput.disabled = isSelf;
  nameInput.placeholder = isSelf ? "自身形象无需填写角色名" : "例如：初音未来";
}

function getAddSource() {
  const checked = document.querySelector('input[name="add-source"]:checked');
  return checked ? checked.value : "upload";
}

function setAddSource(source) {
  document.querySelectorAll('input[name="add-source"]').forEach((radio) => {
    radio.checked = radio.value === source;
  });
  byId("upload-section").classList.toggle("hidden", source !== "upload");
  byId("manual-section").classList.toggle("hidden", source !== "manual");
}

async function handleAddSubmit(event) {
  event.preventDefault();

  const sessionId = byId("add-session").value.trim();
  const characterType = byId("add-type").value;
  const characterName = characterType === "self" ? "" : byId("add-name").value.trim();

  if (!sessionId) {
    showToast("请填写会话 ID", "warning");
    return;
  }
  if (characterType === "character" && !characterName) {
    showToast("请填写角色名", "warning");
    return;
  }

  if (getAddSource() === "upload") {
    const file = byId("add-file").files?.[0];
    if (!file) {
      showToast("请选择要上传的图片", "warning");
      return;
    }
    // 路径段由 bridge 自动编码，这里传入原始值
    const segments = [UPLOAD_ENDPOINT, sessionId, characterType];
    if (characterType === "character") segments.push(characterName);

    byId("add-save").disabled = true;
    setDialogStatus("add-status", true, "正在分析图片，请稍候…");
    try {
      const result = await bridge.upload(segments.join("/"), file);
      closeDialog(byId("add-dialog"));
      showToast(`已新增「${result?.character_name || "自身形象"}」`, "success");
      await refreshAll();
    } catch (error) {
      showToast(`上传失败：${error.message}`, "error");
    } finally {
      byId("add-save").disabled = false;
      setDialogStatus("add-status", false);
    }
    return;
  }

  const text = byId("add-text").value.trim();
  if (text.length < 5) {
    showToast("特征描述至少需要 5 个字符", "warning");
    return;
  }

  byId("add-save").disabled = true;
  setDialogStatus("add-status", true, "正在写入…");
  try {
    await bridge.apiPost("characters/add", {
      session_id: sessionId,
      character_type: characterType,
      character_name: characterName,
      text,
    });
    closeDialog(byId("add-dialog"));
    showToast("新增成功", "success");
    await refreshAll();
  } catch (error) {
    showToast(`新增失败：${error.message}`, "error");
  } finally {
    byId("add-save").disabled = false;
    setDialogStatus("add-status", false);
  }
}

// ==================== 通用 ====================

function closeDialog(dialog) {
  if (dialog && dialog.open) dialog.close();
}

function applyContext(context) {
  // 主题由 bridge SDK 维护在 <html data-theme>，这里兜底同步一次
  const isDark = Boolean(context?.isDark);
  document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
}

function bindEvents() {
  byId("refresh-btn").addEventListener("click", async () => {
    await refreshAll();
    showToast("已刷新", "success");
  });

  byId("add-btn").addEventListener("click", openAddDialog);

  byId("filter-session").addEventListener("change", (event) => {
    state.filters.sessionId = event.target.value;
    loadCharacters();
  });

  byId("filter-type").addEventListener("change", (event) => {
    state.filters.characterType = event.target.value;
    loadCharacters();
  });

  let keywordTimer = null;
  byId("filter-keyword").addEventListener("input", (event) => {
    const keyword = event.target.value.trim();
    window.clearTimeout(keywordTimer);
    keywordTimer = window.setTimeout(() => {
      state.filters.keyword = keyword;
      loadCharacters();
    }, 300);
  });

  byId("check-all").addEventListener("change", (event) => {
    state.selected.clear();
    if (event.target.checked) {
      state.characters.forEach((character) => state.selected.add(character.id));
    }
    renderTable();
  });

  byId("batch-delete-btn").addEventListener("click", () => {
    deleteCharacters(Array.from(state.selected));
  });

  byId("edit-form").addEventListener("submit", handleEditSubmit);
  byId("add-form").addEventListener("submit", handleAddSubmit);
  byId("add-type").addEventListener("change", updateAddNameState);
  document.querySelectorAll('input[name="add-source"]').forEach((radio) => {
    radio.addEventListener("change", () => setAddSource(getAddSource()));
  });
  document.querySelectorAll("[data-close-dialog]").forEach((button) => {
    button.addEventListener("click", () => closeDialog(button.closest("dialog")));
  });
}

async function init() {
  if (!bridge || typeof bridge.apiGet !== "function") {
    showNotice("未检测到 AstrBot Page Bridge，请从 AstrBot WebUI 的插件页面打开本页。");
    return;
  }

  let context = null;
  try {
    context = await bridge.ready();
  } catch (error) {
    console.error("bridge.ready 失败:", error);
  }
  applyContext(context || bridge.getContext());

  if (typeof bridge.onContext === "function") {
    bridge.onContext((nextContext) => applyContext(nextContext));
  }

  bindEvents();

  try {
    state.config = await bridge.apiGet("config");
  } catch (error) {
    console.warn("读取插件配置失败:", error);
  }

  await refreshAll();
}

await init();
