// Shared application state (the sole global state container across ES modules)
export const appState = {
  authenticated: false,
  activeTab: "chat",
  activeConversationId: null,
  conversations: [],
  toolsByName: {},
  pendingApprovals: [],
  knownPendingIds: new Set(),
  approvalsSubView: "pending",
  chatAbortController: null,
  chatPending: false,
  onAuthLost: null,
  onApprovalsUpdated: null,
  onConversationRefreshRequested: null,
};

const SESSION_TOKEN_KEY = "wednesday_api_token";

export function getToken() {
  return sessionStorage.getItem(SESSION_TOKEN_KEY) || "";
}

export function setToken(token) {
  sessionStorage.setItem(SESSION_TOKEN_KEY, token);
}

export function clearToken() {
  sessionStorage.removeItem(SESSION_TOKEN_KEY);
}

/**
 * Create a DOM element safely using textContent (never raw HTML markup).
 */
export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined && text !== null) {
    node.textContent = String(text);
  }
  return node;
}

export function clearChildren(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function formatTimestamp(isoString) {
  if (!isoString) {
    return "";
  }
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) {
    return String(isoString);
  }
  return d.toLocaleString();
}

function parseErrorDetail(bodyText, status) {
  if (!bodyText) {
    return `Request failed with HTTP ${status}.`;
  }
  try {
    const parsed = JSON.parse(bodyText);
    if (typeof parsed.detail === "string") {
      return parsed.detail;
    }
    if (Array.isArray(parsed.detail)) {
      return parsed.detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    }
    if (parsed.message) {
      return String(parsed.message);
    }
  } catch {
    // Plain text fallback below
  }
  return bodyText.slice(0, 400);
}

/**
 * Unified fetch wrapper: attaches Bearer token, enforces timeouts (180s chat, 30s others),
 * handles 401 by clearing session token and returning to the login panel, and returns parsed JSON/null.
 */
export async function apiFetch(path, options = {}) {
  const {
    method = "GET",
    body = undefined,
    timeoutMs = path.startsWith("/chat") ? 180000 : 30000,
    externalSignal = null,
    skipAuth = false,
  } = options;

  const headers = {};
  if (!skipAuth) {
    const token = getToken();
    if (!token) {
      clearToken();
      if (appState.onAuthLost) {
        appState.onAuthLost("Please sign in with your API token.");
      }
      throw new Error("Authentication required.");
    }
    headers["Authorization"] = `Bearer ${token}`;
  }

  let payload = undefined;
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }

  const controller = new AbortController();
  let timedOut = false;
  const timerId = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  try {
    const resp = await fetch(path, {
      method,
      headers,
      body: payload,
      signal: controller.signal,
      credentials: "same-origin",
    });

    if (resp.status === 401 && !skipAuth) {
      clearToken();
      appState.authenticated = false;
      if (appState.onAuthLost) {
        appState.onAuthLost("Unauthorized (401). Please enter a valid API token.");
      }
      throw new Error("Unauthorized (401).");
    }

    if (resp.status === 204) {
      return null;
    }

    const text = await resp.text();
    if (!resp.ok) {
      throw new Error(parseErrorDetail(text, resp.status));
    }

    if (!text) {
      return null;
    }
    return JSON.parse(text);
  } catch (err) {
    if (err && err.name === "AbortError") {
      if (timedOut) {
        throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s.`);
      }
      throw new Error("Request cancelled.");
    }
    throw err;
  } finally {
    window.clearTimeout(timerId);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

export async function checkServerHealth() {
  const pill = document.getElementById("health-indicator");
  const healthText = document.getElementById("health-text");
  const offlineBanner = document.getElementById("offline-banner");

  try {
    const data = await apiFetch("/health", { skipAuth: true, timeoutMs: 5000 });
    const online = Boolean(data && data.status === "online");
    pill.classList.remove("health-unknown", "health-offline", "health-online");
    pill.classList.add(online ? "health-online" : "health-offline");
    healthText.textContent = online ? "Online" : "Degraded";
    offlineBanner.classList.toggle("is-hidden", online);
    return online;
  } catch {
    pill.classList.remove("health-unknown", "health-online");
    pill.classList.add("health-offline");
    healthText.textContent = "Offline";
    offlineBanner.classList.remove("is-hidden");
    return false;
  }
}

export async function loadToolsCatalog() {
  const list = await apiFetch("/tools");
  const map = {};
  if (Array.isArray(list)) {
    for (const tool of list) {
      map[tool.name] = tool;
    }
  }
  appState.toolsByName = map;
  return map;
}
