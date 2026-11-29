import {
  apiFetch,
  clearChildren,
  el,
  formatTimestamp,
} from "/ui/js/api.js";

const PAGE_LIMIT = 25;
let currentOffset = 0;

function formatAuditDetails(entry) {
  const lines = [
    `id: ${entry.id}`,
    `approval_id: ${entry.approval_id || "none"}`,
    `conversation_id: ${entry.conversation_id || "none"}`,
    `args_summary: ${entry.args_summary || ""}`,
    `result_summary: ${entry.result_summary || "none"}`,
    `error: ${entry.error || "none"}`,
  ];
  return lines.join("\n");
}

function appendAuditRow(tbody, entry) {
  const tr = el("tr", "audit-row");
  tr.tabIndex = 0;
  tr.setAttribute("aria-expanded", "false");

  tr.appendChild(el("td", null, formatTimestamp(entry.timestamp)));
  tr.appendChild(el("td", "pre-wrap", entry.tool_name));
  tr.appendChild(el("td", null, entry.origin));

  const tierTd = el("td");
  const tierClass = entry.risk_tier === "high" || entry.risk_tier === "medium" || entry.risk_tier === "low"
    ? `badge-${entry.risk_tier}`
    : "badge-neutral";
  tierTd.appendChild(el("span", `badge ${tierClass}`, entry.risk_tier));
  tr.appendChild(tierTd);

  const decisionTd = el("td");
  decisionTd.appendChild(el("span", `badge badge-${entry.decision}`, entry.decision));
  tr.appendChild(decisionTd);

  const shortReason = (entry.reason || "").length > 100
    ? `${entry.reason.slice(0, 97)}...`
    : (entry.reason || "");
  tr.appendChild(el("td", "pre-wrap", shortReason));

  const detailTr = el("tr", "audit-detail-row is-hidden");
  const detailTd = el("td");
  detailTd.colSpan = 6;
  detailTd.textContent = formatAuditDetails(entry);
  detailTr.appendChild(detailTd);

  function toggleRow() {
    const nowHidden = detailTr.classList.toggle("is-hidden");
    tr.setAttribute("aria-expanded", String(!nowHidden));
  }

  tr.addEventListener("click", toggleRow);
  tr.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggleRow();
    }
  });

  tbody.appendChild(tr);
  tbody.appendChild(detailTr);
}

export async function loadAuditLog({ append = false } = {}) {
  const errEl = document.getElementById("audit-error");
  const tbody = document.getElementById("audit-tbody");
  const loadMoreBtn = document.getElementById("audit-load-more");
  const toolVal = document.getElementById("audit-tool-filter").value.trim();
  const decisionVal = document.getElementById("audit-decision-filter").value;

  if (!append) {
    currentOffset = 0;
    clearChildren(tbody);
  }

  const params = new URLSearchParams({
    limit: String(PAGE_LIMIT),
    offset: String(currentOffset),
  });
  if (toolVal) {
    params.set("tool_name", toolVal);
  }
  if (decisionVal) {
    params.set("decision", decisionVal);
  }

  try {
    errEl.classList.add("is-hidden");
    const rows = await apiFetch(`/audit-log?${params.toString()}`);
    const list = Array.isArray(rows) ? rows : [];

    if (!append && list.length === 0) {
      const emptyTr = el("tr");
      const emptyTd = el("td", "empty-state", "No audit records match the selected filters.");
      emptyTd.colSpan = 6;
      emptyTr.appendChild(emptyTd);
      tbody.appendChild(emptyTr);
      loadMoreBtn.classList.add("is-hidden");
      return;
    }

    for (const entry of list) {
      appendAuditRow(tbody, entry);
    }

    currentOffset += list.length;
    loadMoreBtn.classList.toggle("is-hidden", list.length < PAGE_LIMIT);
  } catch (err) {
    errEl.textContent = err.message || "Failed to load audit log.";
    errEl.classList.remove("is-hidden");
  }
}

export function initAuditView() {
  const form = document.getElementById("audit-filter-form");
  const filterBtn = document.getElementById("audit-filter-btn");
  const refreshBtn = document.getElementById("audit-refresh-btn");
  const loadMoreBtn = document.getElementById("audit-load-more");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    loadAuditLog({ append: false });
  });

  filterBtn.addEventListener("click", () => loadAuditLog({ append: false }));
  refreshBtn.addEventListener("click", () => loadAuditLog({ append: false }));
  loadMoreBtn.addEventListener("click", () => loadAuditLog({ append: true }));
}
