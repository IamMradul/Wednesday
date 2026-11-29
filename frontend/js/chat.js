import {
  apiFetch,
  appState,
  clearChildren,
  el,
  formatTimestamp,
} from "/ui/js/api.js";
import {
  createApprovalCard,
  refreshPendingApprovals,
} from "/ui/js/approvals.js";

function appendMessageBubble(container, role, content) {
  const row = el("div", `msg-row role-${role}`);
  if (role === "tool") {
    const details = el("details", "tool-activity-row");
    const summary = el("summary", null, "Tool activity (tool output — not assistant speech)");
    const body = el("div", "tool-activity-body", content);
    details.appendChild(summary);
    details.appendChild(body);
    row.appendChild(details);
  } else {
    const bubble = el("div", "msg-bubble", content);
    row.appendChild(bubble);
  }
  container.appendChild(row);
  return row;
}

function appendInlineToolEvents(container, toolEvents) {
  if (!Array.isArray(toolEvents) || toolEvents.length === 0) {
    return;
  }
  const listWrap = el("div", "tool-events-list");
  for (const ev of toolEvents) {
    const details = el("details", "tool-activity-row");
    const summaryEl = el("summary");
    summaryEl.appendChild(el("span", null, `Tool: ${ev.tool} `));
    const badgeCls = ev.status === "executed"
      ? "badge-executed"
      : ev.status === "pending_approval"
      ? "badge-pending"
      : "badge-denied";
    summaryEl.appendChild(el("span", `badge ${badgeCls}`, ev.status));
    if (ev.summary) {
      const preview = String(ev.summary).slice(0, 70);
      summaryEl.appendChild(el("span", "muted-text", ` — ${preview}`));
    }
    const body = el("div", "tool-activity-body");
    const lines = [];
    if (ev.approval_id) {
      lines.push(`approval_id: ${ev.approval_id}`);
    }
    lines.push(ev.summary || "");
    body.textContent = lines.join("\n");

    details.appendChild(summaryEl);
    details.appendChild(body);
    listWrap.appendChild(details);
  }
  const row = el("div", "msg-row role-tool");
  row.appendChild(listWrap);
  container.appendChild(row);
}

async function appendInlinePendingApprovals(container, pendingApprovals) {
  if (!Array.isArray(pendingApprovals) || pendingApprovals.length === 0) {
    return;
  }
  const latestPending = await refreshPendingApprovals();
  const byId = {};
  for (const item of latestPending) {
    byId[item.id] = item;
  }

  for (const p of pendingApprovals) {
    const id = p.approval_id || p.id;
    let fullApproval = byId[id];
    if (!fullApproval && id) {
      try {
        fullApproval = await apiFetch(`/approvals/${id}`);
      } catch {
        // Fallback summary if fetch failed
      }
    }
    if (fullApproval) {
      const wrap = el("div", "msg-row role-tool");
      wrap.appendChild(createApprovalCard(fullApproval, { readOnly: false }));
      container.appendChild(wrap);
    }
  }
}

export async function loadConversationsList() {
  const errEl = document.getElementById("conversations-error");
  const listEl = document.getElementById("conversation-list");
  clearChildren(listEl);

  try {
    errEl.classList.add("is-hidden");
    const convs = await apiFetch("/conversations");
    appState.conversations = Array.isArray(convs) ? convs : [];

    if (appState.conversations.length === 0) {
      listEl.appendChild(el("li", "empty-state", "No conversations yet."));
      return;
    }

    for (const conv of appState.conversations) {
      const li = el(
        "li",
        `conv-item${appState.activeConversationId === conv.id ? " is-selected" : ""}`
      );
      const openBtn = el("button", "conv-open-btn");
      openBtn.type = "button";
      openBtn.appendChild(el("span", "conv-title", conv.title || "Untitled conversation"));
      openBtn.appendChild(el("span", "conv-time", formatTimestamp(conv.updated_at)));
      openBtn.addEventListener("click", () => openConversation(conv.id));

      const actions = el("div", "conv-actions");
      const delBtn = el("button", "btn btn-secondary btn-sm", "Delete");
      delBtn.type = "button";
      const confirmBtn = el("button", "btn btn-danger btn-sm is-hidden", "Confirm");
      confirmBtn.type = "button";
      const cancelBtn = el("button", "btn btn-secondary btn-sm is-hidden", "Cancel");
      cancelBtn.type = "button";

      delBtn.addEventListener("click", () => {
        delBtn.classList.add("is-hidden");
        confirmBtn.classList.remove("is-hidden");
        cancelBtn.classList.remove("is-hidden");
      });
      cancelBtn.addEventListener("click", () => {
        confirmBtn.classList.add("is-hidden");
        cancelBtn.classList.add("is-hidden");
        delBtn.classList.remove("is-hidden");
      });
      confirmBtn.addEventListener("click", async () => {
        confirmBtn.disabled = true;
        cancelBtn.disabled = true;
        try {
          await apiFetch(`/conversations/${conv.id}`, { method: "DELETE" });
          if (appState.activeConversationId === conv.id) {
            startNewConversation();
          }
          await loadConversationsList();
        } catch (err) {
          errEl.textContent = err.message || "Delete failed.";
          errEl.classList.remove("is-hidden");
          confirmBtn.disabled = false;
          cancelBtn.disabled = false;
        }
      });

      actions.appendChild(delBtn);
      actions.appendChild(confirmBtn);
      actions.appendChild(cancelBtn);

      li.appendChild(openBtn);
      li.appendChild(actions);
      listEl.appendChild(li);
    }
  } catch (err) {
    errEl.textContent = err.message || "Failed to load conversations.";
    errEl.classList.remove("is-hidden");
  }
}

export async function openConversation(conversationId) {
  const msgContainer = document.getElementById("chat-messages");
  const errEl = document.getElementById("chat-error");
  errEl.classList.add("is-hidden");

  try {
    const data = await apiFetch(`/conversations/${conversationId}`);
    appState.activeConversationId = data.id;
    clearChildren(msgContainer);

    const msgs = Array.isArray(data.messages) ? data.messages : [];
    if (msgs.length === 0) {
      msgContainer.appendChild(el("div", "empty-state", "No messages in this conversation yet."));
    } else {
      for (const m of msgs) {
        appendMessageBubble(msgContainer, m.role, m.content);
      }
    }
    msgContainer.scrollTop = msgContainer.scrollHeight;
    await loadConversationsList();
  } catch (err) {
    errEl.textContent = err.message || "Failed to load conversation.";
    errEl.classList.remove("is-hidden");
  }
}

export function startNewConversation() {
  appState.activeConversationId = null;
  const msgContainer = document.getElementById("chat-messages");
  const errEl = document.getElementById("chat-error");
  errEl.classList.add("is-hidden");
  clearChildren(msgContainer);
  msgContainer.appendChild(
    el("div", "empty-state", "Start a new conversation or select one from the sidebar.")
  );
  for (const item of document.querySelectorAll(".conv-item.is-selected")) {
    item.classList.remove("is-selected");
  }
}

let speakingTimerId = null;

function setPresence(mode) {
  if (speakingTimerId !== null) {
    window.clearTimeout(speakingTimerId);
    speakingTimerId = null;
  }
  const backdrop = document.getElementById("stage-backdrop");
  const pill = document.getElementById("presence-pill");
  const label = document.getElementById("presence-text");
  if (backdrop) {
    backdrop.dataset.presence = mode;
  }
  if (pill) {
    pill.dataset.presence = mode;
  }
  if (label) {
    label.textContent = mode === "thinking"
      ? "Thinking..."
      : mode === "speaking"
      ? "Speaking"
      : "Listening";
  }
  if (mode === "speaking") {
    speakingTimerId = window.setTimeout(() => {
      speakingTimerId = null;
      setPresence("idle");
    }, 3500);
  }
}

function setComposerBusy(busy) {
  appState.chatPending = busy;
  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("chat-send-btn");
  const thinkingBar = document.getElementById("chat-thinking");

  input.disabled = busy;
  sendBtn.disabled = busy;
  thinkingBar.classList.toggle("is-hidden", !busy);
  if (busy) {
    setPresence("thinking");
  }
}

async function handleSendChat() {
  if (appState.chatPending) {
    return;
  }
  const input = document.getElementById("chat-input");
  const errEl = document.getElementById("chat-error");
  const msgContainer = document.getElementById("chat-messages");
  const text = input.value.trim();

  if (!text) {
    return;
  }

  errEl.classList.add("is-hidden");

  // Clear empty-state placeholder if present
  const emptyNode = msgContainer.querySelector(".empty-state");
  if (emptyNode) {
    emptyNode.remove();
  }

  appendMessageBubble(msgContainer, "user", text);
  input.value = "";
  msgContainer.scrollTop = msgContainer.scrollHeight;

  const abortController = new AbortController();
  appState.chatAbortController = abortController;
  setComposerBusy(true);

  try {
    const payload = { message: text };
    if (appState.activeConversationId) {
      payload.conversation_id = appState.activeConversationId;
    }

    const res = await apiFetch("/chat", {
      method: "POST",
      body: payload,
      timeoutMs: 180000,
      externalSignal: abortController.signal,
    });

    appState.activeConversationId = res.conversation_id;
    appendMessageBubble(msgContainer, "assistant", res.response || "");
    appendInlineToolEvents(msgContainer, res.tool_events);
    await appendInlinePendingApprovals(msgContainer, res.pending_approvals);

    setPresence("speaking");
    msgContainer.scrollTop = msgContainer.scrollHeight;
    await loadConversationsList();
  } catch (err) {
    setPresence("idle");
    errEl.textContent = err.message || "Chat request failed.";
    errEl.classList.remove("is-hidden");
  } finally {
    appState.chatAbortController = null;
    setComposerBusy(false);
    input.focus();
  }
}

export function initChatView() {
  const form = document.getElementById("chat-form");
  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("chat-send-btn");
  const newChatBtn = document.getElementById("new-chat-btn");
  const stopBtn = document.getElementById("stop-waiting-btn");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    handleSendChat();
  });

  sendBtn.addEventListener("click", () => {
    handleSendChat();
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSendChat();
    }
  });

  newChatBtn.addEventListener("click", () => {
    startNewConversation();
  });

  stopBtn.addEventListener("click", () => {
    if (appState.chatAbortController) {
      appState.chatAbortController.abort();
    }
  });

  appState.onConversationRefreshRequested = async (convId) => {
    if (appState.activeConversationId === convId) {
      await openConversation(convId);
    }
  };
}
