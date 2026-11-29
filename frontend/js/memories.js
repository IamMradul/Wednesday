import {
  apiFetch,
  clearChildren,
  el,
  formatTimestamp,
} from "/ui/js/api.js";

let activeSearchQuery = "";

function renderMemoriesList(items, { isSearch = false } = {}) {
  const container = document.getElementById("memories-list");
  const errEl = document.getElementById("memories-error");
  clearChildren(container);

  if (!Array.isArray(items) || items.length === 0) {
    container.appendChild(
      el("div", "empty-state", isSearch ? "No matching memories found." : "No memories stored yet.")
    );
    return;
  }

  for (const mem of items) {
    const isSuperseded = Boolean(mem.superseded_by);
    const card = el("article", `memory-card${isSuperseded ? " is-superseded" : ""}`);

    const header = el("div", "card-header");
    const badges = el("div", "card-badges");
    badges.appendChild(el("span", "badge badge-info", mem.category));
    badges.appendChild(el("span", "badge badge-neutral", `source: ${mem.source}`));
    badges.appendChild(el("span", "badge badge-neutral", `importance: ${mem.importance}`));

    if (typeof mem.similarity === "number") {
      badges.appendChild(el("span", "badge badge-ALLOW", `similarity: ${mem.similarity.toFixed(3)}`));
    }
    if (isSuperseded) {
      const prefix = String(mem.superseded_by).slice(0, 8);
      badges.appendChild(el("span", "badge badge-expired", `replaced by ${prefix}`));
    }

    header.appendChild(badges);
    card.appendChild(header);

    // Untrusted memory text strictly via textContent
    card.appendChild(el("div", "memory-content", mem.content));

    const metaRow = el("div", "card-meta");
    metaRow.appendChild(el("span", null, `Created: ${formatTimestamp(mem.created_at)}`));
    metaRow.appendChild(el("span", null, `Updated: ${formatTimestamp(mem.updated_at)}`));
    metaRow.appendChild(el("span", null, `ID: ${String(mem.id).slice(0, 8)}`));
    card.appendChild(metaRow);

    const actions = el("div", "card-actions");
    const delBtn = el("button", "btn btn-secondary btn-sm", "Delete");
    delBtn.type = "button";
    const confirmBtn = el("button", "btn btn-danger btn-sm is-hidden", "Confirm delete");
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
        await apiFetch(`/memories/${mem.id}`, { method: "DELETE" });
        await loadMemories();
      } catch (err) {
        errEl.textContent = err.message || "Failed to delete memory.";
        errEl.classList.remove("is-hidden");
        confirmBtn.disabled = false;
        cancelBtn.disabled = false;
      }
    });

    actions.appendChild(delBtn);
    actions.appendChild(confirmBtn);
    actions.appendChild(cancelBtn);
    card.appendChild(actions);

    container.appendChild(card);
  }
}

export async function loadMemories() {
  const errEl = document.getElementById("memories-error");
  const clearBtn = document.getElementById("memory-clear-search-btn");
  const includeSuperseded = document.getElementById("memory-include-superseded").checked;
  const categoryFilter = document.getElementById("memory-category-filter").value.trim();

  try {
    errEl.classList.add("is-hidden");
    if (activeSearchQuery) {
      clearBtn.classList.remove("is-hidden");
      const results = await apiFetch("/memories/search", {
        method: "POST",
        body: { query: activeSearchQuery, limit: 20 },
      });
      renderMemoriesList(results, { isSearch: true });
      return;
    }

    clearBtn.classList.add("is-hidden");
    const params = new URLSearchParams({
      limit: "100",
      include_superseded: String(includeSuperseded),
    });
    if (categoryFilter) {
      params.set("category", categoryFilter);
    }
    const items = await apiFetch(`/memories?${params.toString()}`);
    renderMemoriesList(items, { isSearch: false });
  } catch (err) {
    errEl.textContent = err.message || "Failed to load memories.";
    errEl.classList.remove("is-hidden");
  }
}

export function initMemoriesView() {
  const searchForm = document.getElementById("memory-search-form");
  const searchInput = document.getElementById("memory-search-input");
  const searchBtn = document.getElementById("memory-search-btn");
  const clearBtn = document.getElementById("memory-clear-search-btn");
  const categoryInput = document.getElementById("memory-category-filter");
  const supersededCheckbox = document.getElementById("memory-include-superseded");
  const refreshBtn = document.getElementById("memories-refresh-btn");

  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    activeSearchQuery = searchInput.value.trim();
    loadMemories();
  });

  searchBtn.addEventListener("click", () => {
    activeSearchQuery = searchInput.value.trim();
    loadMemories();
  });

  clearBtn.addEventListener("click", () => {
    searchInput.value = "";
    activeSearchQuery = "";
    loadMemories();
  });

  categoryInput.addEventListener("change", () => {
    activeSearchQuery = "";
    searchInput.value = "";
    loadMemories();
  });

  supersededCheckbox.addEventListener("change", () => {
    activeSearchQuery = "";
    searchInput.value = "";
    loadMemories();
  });

  refreshBtn.addEventListener("click", () => loadMemories());
}
