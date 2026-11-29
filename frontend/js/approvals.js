import {
  apiFetch,
  appState,
  clearChildren,
  el,
  formatTimestamp,
} from "/ui/js/api.js";

let countdownTimerId = null;
let pollTimerId = null;
let expireRefetchScheduled = false;

function getToolMeta(toolName) {
  return appState.toolsByName[toolName] || { risk_tier: "unknown", flags: [] };
}

function formatRemainingSeconds(expiresAtIso) {
  const diffMs = new Date(expiresAtIso).getTime() - Date.now();
  if (Number.isNaN(diffMs)) {
    return { seconds: 0, text: "unknown" };
  }
  const totalSec = Math.max(0, Math.floor(diffMs / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return {
    seconds: totalSec,
    text: `${mins}m ${String(secs).padStart(2, "0")}s`,
  };
}

function originDescription(origin) {
  if (origin === "external_content") {
    return "Origin: external_content — proposed after reading untrusted tool/file data. Review arguments carefully.";
  }
  if (origin === "model") {
    return "Origin: model — proposed by the assistant from your prompt.";
  }
  return `Origin: ${origin}`;
}

export function updateApprovalsBadgeAndTitle() {
  const count = appState.pendingApprovals.length;
  const badge = document.getElementById("approvals-badge");
  if (badge) {
    badge.textContent = String(count);
    badge.classList.toggle("is-hidden", count === 0);
  }
  document.title = count > 0 ? `(${count}) Wednesday` : "Wednesday";
}

/**
 * Create an approval card displaying server-stored tool name, risk tier, origin,
 * pretty-printed args, timestamps, countdown, and Approve/Deny controls.
 */
export function createApprovalCard(approval, options = {}) {
  const { readOnly = false } = options;
  const meta = getToolMeta(approval.tool_name);
  const riskTier = meta.risk_tier || "unknown";
  const flags = Array.isArray(meta.flags) ? meta.flags : [];
  const needsDoubleConfirm = riskTier === "high" || flags.includes("irreversible");

  const card = el("article", "approval-card");
  card.dataset.approvalId = approval.id;

  // Header: tool name + badges
  const header = el("div", "card-header");
  const title = el("strong", "pre-wrap", approval.tool_name);
  const badges = el("div", "card-badges");

  const statusClass = `badge-${approval.status || "neutral"}`;
  badges.appendChild(el("span", `badge ${statusClass}`, approval.status));

  const riskClass = riskTier === "high" || riskTier === "medium" || riskTier === "low"
    ? `badge-${riskTier}`
    : "badge-neutral";
  badges.appendChild(el("span", `badge ${riskClass}`, `risk: ${riskTier}`));

  if (flags.includes("irreversible")) {
    badges.appendChild(el("span", "badge badge-irreversible", "irreversible"));
  }

  const originClass = approval.origin === "external_content" || approval.origin === "model"
    ? `badge-${approval.origin}`
    : "badge-info";
  badges.appendChild(el("span", `badge ${originClass}`, `origin: ${approval.origin}`));

  header.appendChild(title);
  header.appendChild(badges);
  card.appendChild(header);

  // Origin explanation
  card.appendChild(el("p", "origin-note", originDescription(approval.origin)));

  // Full arguments pretty-printed as text
  const argsPre = el("pre", "args-pre", JSON.stringify(approval.args || {}, null, 2));
  card.appendChild(argsPre);

  // Timestamps & live countdown
  const metaRow = el("div", "card-meta");
  metaRow.appendChild(el("span", null, `Created: ${formatTimestamp(approval.created_at)}`));
  metaRow.appendChild(el("span", null, `ID: ${approval.id}`));

  const countdownSpan = el("span", "countdown-text");
  if (!readOnly && approval.status === "pending") {
    const rem = formatRemainingSeconds(approval.expires_at);
    countdownSpan.textContent = rem.seconds > 0 ? `Expires in: ${rem.text}` : "Expired";
    countdownSpan.dataset.expiresAt = approval.expires_at;
    metaRow.appendChild(countdownSpan);
  } else if (approval.decided_at) {
    metaRow.appendChild(el("span", null, `Decided: ${formatTimestamp(approval.decided_at)}`));
  }
  card.appendChild(metaRow);

  if (readOnly || approval.status !== "pending") {
    return card;
  }

  const resultBox = el("div", "card-result is-hidden");
  const actionsRow = el("div", "card-actions");

  const approveBtn = el("button", "btn btn-approve btn-sm", "Approve");
  approveBtn.type = "button";
  const denyBtn = el("button", "btn btn-danger btn-sm", "Deny");
  denyBtn.type = "button";

  const confirmBtn = el(
    "button",
    "btn btn-approve btn-sm is-hidden",
    `Confirm: run ${approval.tool_name} with these args`
  );
  confirmBtn.type = "button";
  const cancelConfirmBtn = el("button", "btn btn-secondary btn-sm is-hidden", "Cancel");
  cancelConfirmBtn.type = "button";

  async function executeDecision(action) {
    approveBtn.disabled = true;
    confirmBtn.disabled = true;
    cancelConfirmBtn.disabled = true;
    denyBtn.disabled = true;
    resultBox.classList.remove("is-hidden", "error-text");

    try {
      const data = await apiFetch(`/approvals/${approval.id}/${action}`, {
        method: "POST",
      });
      resultBox.textContent = `Decision (${action}): ${JSON.stringify(data, null, 2)}`;
      await refreshPendingApprovals();
      if (
        approval.conversation_id &&
        appState.activeConversationId === approval.conversation_id &&
        appState.onConversationRefreshRequested
      ) {
        await appState.onConversationRefreshRequested(approval.conversation_id);
      }
    } catch (err) {
      resultBox.classList.add("error-text");
      resultBox.textContent = err.message || String(err);
      await refreshPendingApprovals();
    }
  }

  if (needsDoubleConfirm) {
    approveBtn.addEventListener("click", () => {
      approveBtn.classList.add("is-hidden");
      confirmBtn.classList.remove("is-hidden");
      cancelConfirmBtn.classList.remove("is-hidden");
    });
    cancelConfirmBtn.addEventListener("click", () => {
      confirmBtn.classList.add("is-hidden");
      cancelConfirmBtn.classList.add("is-hidden");
      approveBtn.classList.remove("is-hidden");
    });
    confirmBtn.addEventListener("click", () => executeDecision("approve"));
  } else {
    approveBtn.addEventListener("click", () => executeDecision("approve"));
  }

  denyBtn.addEventListener("click", () => executeDecision("deny"));

  actionsRow.appendChild(approveBtn);
  if (needsDoubleConfirm) {
    actionsRow.appendChild(confirmBtn);
    actionsRow.appendChild(cancelConfirmBtn);
  }
  actionsRow.appendChild(denyBtn);

  card.appendChild(actionsRow);
  card.appendChild(resultBox);

  const initialRem = formatRemainingSeconds(approval.expires_at);
  if (initialRem.seconds <= 0) {
    card.classList.add("is-expired-local");
    approveBtn.disabled = true;
    confirmBtn.disabled = true;
    denyBtn.disabled = true;
  }

  return card;
}

function renderPendingList() {
  const container = document.getElementById("approvals-live");
  clearChildren(container);

  if (appState.pendingApprovals.length === 0) {
    container.appendChild(el("div", "empty-state", "No pending tool approvals."));
    return;
  }

  for (const item of appState.pendingApprovals) {
    container.appendChild(createApprovalCard(item, { readOnly: false }));
  }
}

export async function refreshPendingApprovals() {
  if (!appState.authenticated) {
    return [];
  }
  const errEl = document.getElementById("approvals-error");
  try {
    errEl.classList.add("is-hidden");
    const items = await apiFetch("/approvals?status=pending");
    appState.pendingApprovals = Array.isArray(items) ? items : [];
    appState.knownPendingIds = new Set(appState.pendingApprovals.map((a) => a.id));
    updateApprovalsBadgeAndTitle();
    renderPendingList();
    if (appState.onApprovalsUpdated) {
      appState.onApprovalsUpdated(appState.pendingApprovals);
    }
    return appState.pendingApprovals;
  } catch (err) {
    errEl.textContent = err.message || "Failed to load pending approvals.";
    errEl.classList.remove("is-hidden");
    return appState.pendingApprovals;
  }
}

export async function refreshHistoryApprovals() {
  const errEl = document.getElementById("approvals-error");
  const container = document.getElementById("approvals-history-list");
  clearChildren(container);
  try {
    errEl.classList.add("is-hidden");
    const items = await apiFetch("/approvals?limit=100");
    const nonPending = (Array.isArray(items) ? items : []).filter(
      (item) => item.status !== "pending"
    );
    if (nonPending.length === 0) {
      container.appendChild(el("div", "empty-state", "No resolved approvals yet."));
      return;
    }
    for (const item of nonPending) {
      container.appendChild(createApprovalCard(item, { readOnly: true }));
    }
  } catch (err) {
    errEl.textContent = err.message || "Failed to load approval history.";
    errEl.classList.remove("is-hidden");
  }
}

function tickCountdowns() {
  const nodes = document.querySelectorAll(".countdown-text[data-expires-at]");
  let hitZero = false;
  for (const span of nodes) {
    const rem = formatRemainingSeconds(span.dataset.expiresAt);
    if (rem.seconds <= 0) {
      span.textContent = "Expired";
      const card = span.closest(".approval-card");
      if (card && !card.classList.contains("is-expired-local")) {
        card.classList.add("is-expired-local");
        for (const btn of card.querySelectorAll("button")) {
          btn.disabled = true;
        }
        hitZero = true;
      }
    } else {
      span.textContent = `Expires in: ${rem.text}`;
    }
  }
  if (hitZero && !expireRefetchScheduled) {
    expireRefetchScheduled = true;
    window.setTimeout(async () => {
      expireRefetchScheduled = false;
      await refreshPendingApprovals();
    }, 300);
  }
}

export function startApprovalsTimers() {
  stopApprovalsTimers();
  countdownTimerId = window.setInterval(tickCountdowns, 1000);
  pollTimerId = window.setInterval(() => {
    if (appState.authenticated && document.visibilityState === "visible") {
      refreshPendingApprovals();
    }
  }, 3000);
}

export function stopApprovalsTimers() {
  if (countdownTimerId !== null) {
    window.clearInterval(countdownTimerId);
    countdownTimerId = null;
  }
  if (pollTimerId !== null) {
    window.clearInterval(pollTimerId);
    pollTimerId = null;
  }
}

export function initApprovalsView() {
  const pendingBtn = document.getElementById("approvals-sub-pending");
  const historyBtn = document.getElementById("approvals-sub-history");
  const refreshBtn = document.getElementById("approvals-refresh-btn");
  const pendingList = document.getElementById("approvals-live");
  const historyList = document.getElementById("approvals-history-list");

  function setSubView(mode) {
    appState.approvalsSubView = mode;
    const isPending = mode === "pending";
    pendingBtn.classList.toggle("btn-primary", isPending);
    pendingBtn.classList.toggle("btn-secondary", !isPending);
    historyBtn.classList.toggle("btn-primary", !isPending);
    historyBtn.classList.toggle("btn-secondary", isPending);
    pendingList.classList.toggle("is-hidden", !isPending);
    historyList.classList.toggle("is-hidden", isPending);

    if (isPending) {
      refreshPendingApprovals();
    } else {
      refreshHistoryApprovals();
    }
  }

  pendingBtn.addEventListener("click", () => setSubView("pending"));
  historyBtn.addEventListener("click", () => setSubView("history"));
  refreshBtn.addEventListener("click", () => {
    if (appState.approvalsSubView === "pending") {
      refreshPendingApprovals();
    } else {
      refreshHistoryApprovals();
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (appState.authenticated && document.visibilityState === "visible") {
      refreshPendingApprovals();
    }
  });

  window.addEventListener("focus", () => {
    if (appState.authenticated) {
      refreshPendingApprovals();
    }
  });
}
