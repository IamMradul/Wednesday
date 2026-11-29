import {
  apiFetch,
  appState,
  checkServerHealth,
  clearToken,
  getToken,
  loadToolsCatalog,
  setToken,
} from "/ui/js/api.js";
import {
  initApprovalsView,
  refreshHistoryApprovals,
  refreshPendingApprovals,
  startApprovalsTimers,
  stopApprovalsTimers,
  updateApprovalsBadgeAndTitle,
} from "/ui/js/approvals.js";
import { initAuditView, loadAuditLog } from "/ui/js/audit.js";
import { initChatView, loadConversationsList, startNewConversation } from "/ui/js/chat.js";
import { initMemoriesView, loadMemories } from "/ui/js/memories.js";

let healthTimerId = null;

function showLoginPanel(message = "") {
  appState.authenticated = false;
  stopApprovalsTimers();
  if (healthTimerId !== null) {
    window.clearInterval(healthTimerId);
    healthTimerId = null;
  }

  appState.pendingApprovals = [];
  updateApprovalsBadgeAndTitle();

  document.getElementById("app-shell").classList.add("is-hidden");
  document.getElementById("login-panel").classList.remove("is-hidden");

  const errEl = document.getElementById("login-error");
  if (message) {
    errEl.textContent = message;
    errEl.classList.remove("is-hidden");
  } else {
    errEl.classList.add("is-hidden");
  }
  document.getElementById("token-input").focus();
}

async function enterAuthenticatedShell() {
  appState.authenticated = true;
  document.getElementById("login-panel").classList.add("is-hidden");
  document.getElementById("login-error").classList.add("is-hidden");
  document.getElementById("app-shell").classList.remove("is-hidden");

  await checkServerHealth();
  if (healthTimerId !== null) {
    window.clearInterval(healthTimerId);
  }
  healthTimerId = window.setInterval(checkServerHealth, 15000);

  await loadToolsCatalog();
  await Promise.all([
    loadConversationsList(),
    refreshPendingApprovals(),
  ]);
  startApprovalsTimers();
  switchTab(appState.activeTab || "chat");
}

function switchTab(tabName) {
  appState.activeTab = tabName;
  const tabNames = ["chat", "approvals", "audit", "memories"];

  for (const name of tabNames) {
    const btn = document.getElementById(`tab-btn-${name}`);
    const panel = document.getElementById(`tab-${name}`);
    const isActive = name === tabName;
    btn.classList.toggle("is-active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
    panel.classList.toggle("is-hidden", !isActive);
  }

  if (tabName === "approvals") {
    if (appState.approvalsSubView === "pending") {
      refreshPendingApprovals();
    } else {
      refreshHistoryApprovals();
    }
  } else if (tabName === "audit") {
    loadAuditLog({ append: false });
  } else if (tabName === "memories") {
    loadMemories();
  }
}

async function attemptLogin(rawToken) {
  const trimmed = rawToken.trim();
  const errEl = document.getElementById("login-error");
  const submitBtn = document.getElementById("login-submit-btn");

  if (!trimmed) {
    errEl.textContent = "Please enter an API token.";
    errEl.classList.remove("is-hidden");
    return;
  }

  submitBtn.disabled = true;
  errEl.classList.add("is-hidden");
  setToken(trimmed);

  try {
    // Validate token against an authenticated endpoint before revealing app shell
    await apiFetch("/tools");
    document.getElementById("token-input").value = "";
    await enterAuthenticatedShell();
  } catch (err) {
    clearToken();
    errEl.textContent = err.message || "Authentication failed.";
    errEl.classList.remove("is-hidden");
  } finally {
    submitBtn.disabled = false;
  }
}

function hideModuleLoadBanner() {
  const banner = document.getElementById("module-load-error");
  if (banner) {
    banner.classList.add("is-hidden");
  }
}

function showRuntimeErrorBanner(msg) {
  const banner = document.getElementById("module-load-error");
  if (banner) {
    banner.textContent = msg;
    banner.classList.remove("is-hidden");
  }
}

function bootstrap() {
  // Hide initial script-failure fallback banner once app.js and all imported modules have loaded
  hideModuleLoadBanner();

  window.addEventListener("error", (ev) => {
    if (ev && ev.message) {
      showRuntimeErrorBanner(`UI script error: ${ev.message}`);
    }
  });

  appState.onAuthLost = (reason) => {
    showLoginPanel(reason);
  };

  initChatView();
  initApprovalsView();
  initAuditView();
  initMemoriesView();

  const loginForm = document.getElementById("login-form");
  const tokenInput = document.getElementById("token-input");
  const loginBtn = document.getElementById("login-submit-btn");

  loginForm.addEventListener("submit", (e) => {
    e.preventDefault();
    attemptLogin(tokenInput.value);
  });

  loginBtn.addEventListener("click", () => {
    attemptLogin(tokenInput.value);
  });

  tokenInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      attemptLogin(tokenInput.value);
    }
  });

  document.getElementById("sign-out-btn").addEventListener("click", () => {
    clearToken();
    startNewConversation();
    showLoginPanel("Signed out.");
  });

  for (const btn of document.querySelectorAll(".tab-btn[data-tab]")) {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  }

  const existingToken = getToken();
  if (existingToken) {
    attemptLogin(existingToken);
  } else {
    showLoginPanel("");
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
