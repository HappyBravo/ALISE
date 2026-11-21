const API_BASE = "/api/curation";

let currentOffset = 0;
const pageSize = 24;
let currentItems = [];
let currentDetail = null;
let selectedDetId = null; // null = deselected (full image brightness)
let activeListAbort = null;
let activeSuggestAbort = null;
let suggestTimer = null;
let activeSuggestionIdx = -1;

const uiParams = {
  minBoxPx: 30,
  spotlightEnabled: true,
  dimOpacity: 0.55,
  otherBoxOpacity: 0.15,
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function splitNameList(str) {
  return String(str || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

function showToast(msg, isError = false) {
  const toast = document.getElementById("toast");
  toast.textContent = msg;
  toast.classList.toggle("error", isError);
  toast.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => {
    toast.style.display = "none";
  }, isError ? 5500 : 2600);
}

async function parseErrorDetail(res, fallback) {
  try {
    const data = await res.json();
    if (data && data.detail) {
      return typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    }
  } catch (_) {
    // non-JSON response
  }
  return `${fallback} (HTTP ${res.status})`;
}

function renderThumbSkeletons(count = 10) {
  const list = document.getElementById("thumb-list");
  list.innerHTML = Array.from({ length: count })
    .map(() => '<div class="skeleton-card"></div>')
    .join("");
}

function getVisibleDetections() {
  if (!currentDetail || !Array.isArray(currentDetail.detections)) return [];
  const minPx = Math.max(0, Number(uiParams.minBoxPx) || 0);
  return currentDetail.detections.filter((d) => {
    if (!d.bbox || d.bbox.length !== 4) return minPx === 0;
    const w = d.bbox[2] - d.bbox[0];
    const h = d.bbox[3] - d.bbox[1];
    return w >= minPx && h >= minPx;
  });
}

/* ============================================================================
   0. Top Bar: Theme Selector & /api/random-bg Wallpaper (Exact Main UI Logic)
   ============================================================================ */
function setupTopBarControls() {
  const bgLayer = document.getElementById("bg-wallpaper");
  const bgToggleBtn = document.getElementById("bg-toggle-btn");
  const themeBtns = document.querySelectorAll(".theme-btn");
  const slideBg = document.getElementById("slide-bg");
  const mediaDark = window.matchMedia("(prefers-color-scheme: dark)");

  // --- Wallpaper Toggle Logic ---
  let isBgEnabled = localStorage.getItem("alice-bg-enabled") !== "false";

  async function loadRandomBackground() {
    if (!bgLayer || bgLayer.style.backgroundImage) return;
    try {
      const response = await fetch("/api/random-bg");
      if (response.ok) {
        const data = await response.json();
        if (data.url) {
          bgLayer.style.backgroundImage = `url('${data.url}')`;
          return;
        }
      }
    } catch (_) {
      // Fall through to curation DB fallback
    }

    try {
      const fallbackRes = await fetch(`${API_BASE}/images?offset=0&limit=30`);
      if (fallbackRes.ok) {
        const listData = await fallbackRes.json();
        const items = listData.items || [];
        if (items.length > 0) {
          const pick = items[Math.floor(Math.random() * items.length)];
          bgLayer.style.backgroundImage = `url('${API_BASE}/raw-image/${pick.image_id}')`;
        }
      }
    } catch (error) {
      console.error("Could not load background image", error);
    }
  }

  function applyBgState() {
    if (isBgEnabled) {
      document.body.classList.remove("bg-off");
      bgToggleBtn.classList.remove("disabled-bg");
      loadRandomBackground();
    } else {
      document.body.classList.add("bg-off");
      bgToggleBtn.classList.add("disabled-bg");
    }
  }

  applyBgState();

  bgToggleBtn.addEventListener("click", () => {
    isBgEnabled = !isBgEnabled;
    localStorage.setItem("alice-bg-enabled", String(isBgEnabled));
    applyBgState();
  });

  // --- Theme Switching & Spring Slider Logic (Exact Main UI) ---
  function updateToggleUI(theme) {
    themeBtns.forEach((btn) => {
      btn.classList.remove("active");
      btn.style.color = "";
    });

    const activeBtn = document.querySelector(`.theme-btn[data-theme-val="${theme}"]`);
    if (activeBtn) activeBtn.classList.add("active");

    if (theme === "auto") {
      slideBg.style.transform = "translateX(0px)";
      slideBg.style.backgroundColor = "var(--text-secondary)";
      if (activeBtn) activeBtn.style.color = "var(--bg-base)";
    } else if (theme === "light") {
      slideBg.style.transform = "translateX(36px)";
      slideBg.style.backgroundColor = "#87CEEB";
      if (activeBtn) activeBtn.style.color = "#FFD700";
    } else if (theme === "dark") {
      slideBg.style.transform = "translateX(72px)";
      slideBg.style.backgroundColor = "#000000";
      if (activeBtn) activeBtn.style.color = "#FFFFFF";
    }
  }

  function applyTheme(theme) {
    if (theme === "auto") {
      document.documentElement.setAttribute("data-theme", mediaDark.matches ? "dark" : "light");
    } else {
      document.documentElement.setAttribute("data-theme", theme);
    }
  }

  mediaDark.addEventListener("change", (e) => {
    if ((localStorage.getItem("alice-theme") || "auto") === "auto") {
      document.documentElement.setAttribute("data-theme", e.matches ? "dark" : "light");
    }
  });

  const savedTheme = localStorage.getItem("alice-theme") || "auto";
  applyTheme(savedTheme);
  updateToggleUI(savedTheme);

  themeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const newTheme = btn.getAttribute("data-theme-val");
      localStorage.setItem("alice-theme", newTheme);
      applyTheme(newTheme);
      updateToggleUI(newTheme);
    });
  });
}

/* ============================================================================
   1. Resizable (15% - 30%) & Collapsible Sidebars
   ============================================================================ */
function setupAdjustableSidebars() {
  const leftPanel = document.getElementById("sidebar");
  const rightPanel = document.getElementById("inspector");
  const leftResizer = document.getElementById("left-resizer");
  const rightResizer = document.getElementById("right-resizer");
  const toggleLeftBtn = document.getElementById("toggle-left-btn");
  const toggleRightBtn = document.getElementById("toggle-right-btn");

  const clampSidebarWidth = (px) => {
    const vw = window.innerWidth;
    const minPx = vw * 0.15;
    const maxPx = vw * 0.30;
    return Math.max(minPx, Math.min(maxPx, px));
  };

  function startDrag(side, e) {
    if (e.target.closest(".edge-toggle-btn")) return;
    e.preventDefault();

    const panel = side === "left" ? leftPanel : rightPanel;
    if (panel.classList.contains("collapsed")) return;

    document.body.classList.add("resizing");

    const onMove = (moveEvt) => {
      const vw = window.innerWidth;
      const rawPx = side === "left" ? moveEvt.clientX : vw - moveEvt.clientX;
      const clampedPx = clampSidebarWidth(rawPx);
      const pct = (clampedPx / vw) * 100;
      panel.style.width = `${pct.toFixed(2)}vw`;
      drawBoxes();
    };

    const onUp = () => {
      document.body.classList.remove("resizing");
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      drawBoxes();
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  leftResizer.addEventListener("mousedown", (e) => startDrag("left", e));
  rightResizer.addEventListener("mousedown", (e) => startDrag("right", e));

  toggleLeftBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isCollapsed = leftPanel.classList.toggle("collapsed");
    toggleLeftBtn.textContent = isCollapsed ? "▶" : "◀";
    setTimeout(drawBoxes, 220);
  });

  toggleRightBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isCollapsed = rightPanel.classList.toggle("collapsed");
    toggleRightBtn.textContent = isCollapsed ? "◀" : "▶";
    setTimeout(drawBoxes, 220);
  });
}

/* ============================================================================
   2. Expandable Left-Sidebar Parameters Wiring
   ============================================================================ */
function setupParameterControls() {
  const minBoxInput = document.getElementById("min-bbox-input");
  const minBoxVal = document.getElementById("min-bbox-val");
  const spotlightToggle = document.getElementById("spotlight-toggle");
  const dimInput = document.getElementById("dim-opacity-input");
  const dimVal = document.getElementById("dim-opacity-val");
  const showAllBtn = document.getElementById("show-all-boxes-btn");
  const otherBoxInput = document.getElementById("other-bbox-opacity-input");
  const otherBoxVal = document.getElementById("other-bbox-opacity-val");

  const setMinBoxSize = (val) => {
    const v = Math.max(0, parseInt(val, 10) || 0);
    uiParams.minBoxPx = v;
    minBoxInput.value = String(v);
    minBoxVal.textContent = `${v}px`;
    if (currentDetail) {
      const visible = getVisibleDetections();
      if (selectedDetId !== null && !visible.some((d) => d.detection_id === selectedDetId)) {
        selectedDetId = null;
      }
      renderDetections();
      drawBoxes();
    }
  };

  otherBoxInput.addEventListener("input", () => {
    const pct = Math.max(0, Math.min(100, parseInt(otherBoxInput.value, 10) || 0));
    uiParams.otherBoxOpacity = pct / 100;
    otherBoxVal.textContent = `${pct}%`;
    drawBoxes();
  });

  minBoxInput.addEventListener("input", () => setMinBoxSize(minBoxInput.value));
  showAllBtn.addEventListener("click", () => setMinBoxSize(0));

  spotlightToggle.addEventListener("change", () => {
    uiParams.spotlightEnabled = spotlightToggle.checked;
    dimInput.disabled = !uiParams.spotlightEnabled;
    drawBoxes();
  });

  dimInput.addEventListener("input", () => {
    const pct = Math.max(0, Math.min(90, parseInt(dimInput.value, 10) || 0));
    uiParams.dimOpacity = pct / 100;
    dimVal.textContent = `${pct}%`;
    drawBoxes();
  });
}

/* ============================================================================
   3. Search Input Ranked Tag Autocomplete (> 3 non-space chars)
   ============================================================================ */
function setupTagAutocomplete() {
  const searchInput = document.getElementById("search-input");
  const dropdown = document.getElementById("tag-suggestions");

  const hideDropdown = () => {
    dropdown.classList.add("hidden");
    dropdown.innerHTML = "";
    activeSuggestionIdx = -1;
  };

  const applySuggestion = (tagName) => {
    searchInput.value = tagName;
    hideDropdown();
    loadImages(0);
  };

  async function fetchSuggestions(rawText) {
    const compact = rawText.replace(/\s+/g, "");
    if (compact.length <= 3) {
      hideDropdown();
      return;
    }

    if (activeSuggestAbort) activeSuggestAbort.abort();
    activeSuggestAbort = new AbortController();

    try {
      const qs = new URLSearchParams({ q: rawText.trim(), limit: "12" });
      const res = await fetch(`${API_BASE}/tag-suggestions?${qs.toString()}`, {
        signal: activeSuggestAbort.signal,
      });
      if (!res.ok) return;
      const data = await res.json();
      const items = data.suggestions || [];

      if (!items.length) {
        hideDropdown();
        return;
      }

      activeSuggestionIdx = -1;
      dropdown.innerHTML = items
        .map(
          (item, i) => `
          <div class="suggestion-item" data-idx="${i}" data-tag="${escapeHtml(item.tag_name)}">
            <span class="suggestion-tag">${escapeHtml(item.tag_name)}</span>
            <span class="suggestion-count">${item.image_count} imgs</span>
          </div>
        `
        )
        .join("");

      dropdown.querySelectorAll(".suggestion-item").forEach((el) => {
        el.addEventListener("mousedown", (e) => {
          e.preventDefault();
          applySuggestion(el.dataset.tag);
        });
      });

      dropdown.classList.remove("hidden");
    } catch (err) {
      if (err.name !== "AbortError") hideDropdown();
    }
  }

  searchInput.addEventListener("input", () => {
    clearTimeout(suggestTimer);
    const val = searchInput.value;
    if (val.replace(/\s+/g, "").length <= 3) {
      hideDropdown();
      return;
    }
    suggestTimer = setTimeout(() => fetchSuggestions(val), 160);
  });

  searchInput.addEventListener("keydown", (e) => {
    const items = dropdown.querySelectorAll(".suggestion-item");
    if (!dropdown.classList.contains("hidden") && items.length) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        activeSuggestionIdx = (activeSuggestionIdx + 1) % items.length;
        items.forEach((el, idx) => el.classList.toggle("active", idx === activeSuggestionIdx));
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        activeSuggestionIdx = (activeSuggestionIdx - 1 + items.length) % items.length;
        items.forEach((el, idx) => el.classList.toggle("active", idx === activeSuggestionIdx));
        return;
      }
      if (e.key === "Enter" && activeSuggestionIdx >= 0) {
        e.preventDefault();
        applySuggestion(items[activeSuggestionIdx].dataset.tag);
        return;
      }
      if (e.key === "Escape") {
        hideDropdown();
        return;
      }
    }

    if (e.key === "Enter") {
      hideDropdown();
      loadImages(0);
    }
  });

  searchInput.addEventListener("blur", () => {
    setTimeout(hideDropdown, 140);
  });
}

/* ============================================================================
   4. Filters, Lightweight Thumbnails & Image Detail Loading
   ============================================================================ */
let knownCategories = [
  "accessory", "animal", "character", "city", "clothes",
  "food", "nature", "objects", "person", "text", "universal", "vehicle"
];

async function initFilters() {
  const [filtersRes, catsRes] = await Promise.all([
    fetch(`${API_BASE}/filters`, { cache: "no-store" }),
    fetch(`${API_BASE}/categories`, { cache: "no-store" }),
  ]);
  const data = await filtersRes.json();

  if (catsRes.ok) {
    const catData = await catsRes.json();
    if (Array.isArray(catData.categories) && catData.categories.length) {
      knownCategories = catData.categories;
    }
  }

  // Only list categories that actually have detections in SQLite so no filter returns 0 images
  const sel = document.getElementById("cat-filter");
  const prevVal = sel.value;
  sel.innerHTML = '<option value="">All Categories</option>';
  const dbCategories = Array.from(new Set(data.categories || [])).sort();
  dbCategories.forEach((cat) => {
    const opt = document.createElement("option");
    opt.value = cat;
    opt.textContent = cat;
    sel.appendChild(opt);
  });
  if (dbCategories.includes(prevVal)) {
    sel.value = prevVal;
  }

  const bar = document.getElementById("unknown-clusters-bar");
  bar.innerHTML = "";
  const combined = [
    ...(data.unknown_persons || []).map((x) => ({ ...x, type: "person_identity" })),
    ...(data.unknown_characters || []).map((x) => ({ ...x, type: "character_name" })),
  ];

  combined.slice(0, 18).forEach((item) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `${item.tag_name} (${item.image_count})`;
    chip.title = "Filter by cluster & populate rename form";
    chip.onclick = () => {
      document.getElementById("old-id-input").value = item.tag_name;
      document.getElementById("cluster-type").value = item.type;
      document.getElementById("search-input").value = item.tag_name;
      loadImages(0);
    };
    bar.appendChild(chip);
  });
}

async function loadImages(offset = 0) {
  currentOffset = offset;
  if (activeListAbort) activeListAbort.abort();
  activeListAbort = new AbortController();

  const cat = document.getElementById("cat-filter").value;
  const search = document.getElementById("search-input").value;
  const unnamed = document.getElementById("unnamed-filter").checked;

  document.getElementById("total-label").textContent = "Loading...";
  renderThumbSkeletons(10);

  const qs = new URLSearchParams({
    offset: String(offset),
    limit: String(pageSize),
    unnamed_only: String(unnamed),
  });
  if (cat) qs.set("category", cat);
  if (search) qs.set("search", search);

  try {
    const res = await fetch(`${API_BASE}/images?` + qs.toString(), {
      signal: activeListAbort.signal,
    });
    const data = await res.json();
    currentItems = data.items;

    document.getElementById("total-label").textContent = `${data.total} images`;
    document.getElementById("prev-btn").disabled = offset <= 0;
    document.getElementById("next-btn").disabled = offset + pageSize >= data.total;

    const list = document.getElementById("thumb-list");
    list.innerHTML = "";

    if (!data.items.length) {
      list.innerHTML = '<div style="grid-column:1/-1; font-size:12px; color:var(--text-secondary); padding:12px;">No matching images.</div>';
      return;
    }

    const fragment = document.createDocumentFragment();
    data.items.forEach((item, idx) => {
      const div = document.createElement("div");
      div.className = "thumb-card";
      div.id = `card-${item.image_id}`;
      if (currentDetail && currentDetail.image_id === item.image_id) {
        div.classList.add("active");
      }

      const badges = item.identities
        .map((id) => `<span class="badge">${escapeHtml(id)}</span>`)
        .join("");

      div.innerHTML = `
        <img src="${API_BASE}/thumbnail/${item.image_id}" loading="lazy" decoding="async" alt="${escapeHtml(item.file_name)}" />
        <div class="thumb-name" title="${escapeHtml(item.file_name)}">${escapeHtml(item.file_name)}</div>
        <div>${badges}</div>
      `;
      div.onclick = () => selectImage(item.image_id);
      fragment.appendChild(div);

      if (idx === 0 && !currentDetail) {
        selectImage(item.image_id);
      }
    });
    list.appendChild(fragment);
  } catch (err) {
    if (err.name !== "AbortError") {
      document.getElementById("total-label").textContent = "Error loading";
      showToast("Failed to load image list", true);
    }
  }
}

async function selectImage(imageId) {
  document.querySelectorAll(".thumb-card").forEach((el) => el.classList.remove("active"));
  const card = document.getElementById(`card-${imageId}`);
  if (card) {
    card.classList.add("active");
    card.scrollIntoView({ block: "nearest" });
  }

  const viewerLoader = document.getElementById("viewer-loader");
  viewerLoader.classList.remove("hidden");

  try {
    const res = await fetch(`${API_BASE}/images/${imageId}?t=${Date.now()}`, { cache: "no-store" });
    if (!res.ok) return;
    currentDetail = await res.json();
    selectedDetId = null;

    const imgEl = document.getElementById("preview-img");
    imgEl.src = `${API_BASE}/raw-image/${imageId}`;
    document.getElementById("img-caption").textContent =
      `[ID: ${currentDetail.image_id}] ${currentDetail.file_name}`;

    renderIdentitySummaryCards();
    renderDetections();
    drawBoxes();
  } finally {
    viewerLoader.classList.add("hidden");
  }
}

/* ============================================================================
   5. Conditional Right-Sidebar Summary Cards (Characters & Persons)
   ============================================================================ */
function renderIdentitySummaryCards() {
  const charCard = document.getElementById("image-characters-card");
  const charList = document.getElementById("image-characters-list");
  const personCard = document.getElementById("image-persons-card");
  const personList = document.getElementById("image-persons-list");

  const chars = Array.isArray(currentDetail?.characters) ? currentDetail.characters : [];
  const persons = Array.isArray(currentDetail?.persons) ? currentDetail.persons : [];

  if (chars.length > 0) {
    charList.innerHTML = chars
      .map((name) => `<span class="chip char-chip" data-name="${escapeHtml(name)}">${escapeHtml(name)}</span>`)
      .join("");
    charList.querySelectorAll(".char-chip").forEach((chip) => {
      chip.onclick = () => {
        const matchDet = getVisibleDetections().find((d) =>
          splitNameList(d.character_name).includes(chip.dataset.name)
        );
        if (matchDet) {
          selectedDetId = selectedDetId === matchDet.detection_id ? null : matchDet.detection_id;
          renderDetections();
          drawBoxes();
        }
      };
    });
    charCard.classList.remove("hidden");
  } else {
    charList.innerHTML = "";
    charCard.classList.add("hidden");
  }

  if (persons.length > 0) {
    personList.innerHTML = persons
      .map((name) => `<span class="chip person-chip" data-name="${escapeHtml(name)}">${escapeHtml(name)}</span>`)
      .join("");
    personList.querySelectorAll(".person-chip").forEach((chip) => {
      chip.onclick = () => {
        const matchDet = getVisibleDetections().find((d) =>
          splitNameList(d.person_name).includes(chip.dataset.name)
        );
        if (matchDet) {
          selectedDetId = selectedDetId === matchDet.detection_id ? null : matchDet.detection_id;
          renderDetections();
          drawBoxes();
        }
      };
    });
    personCard.classList.remove("hidden");
  } else {
    personList.innerHTML = "";
    personCard.classList.add("hidden");
  }
}

/* ============================================================================
   6. Canvas Bounding Box + Toggleable Spotlight Contrast Rendering
   ============================================================================ */
function drawBoxes() {
  const img = document.getElementById("preview-img");
  const canvas = document.getElementById("bbox-overlay");
  if (!currentDetail || !img.naturalWidth || !img.clientWidth) return;

  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;
  const scaleX = img.clientWidth / img.naturalWidth;
  const scaleY = img.clientHeight / img.naturalHeight;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const visibleDets = getVisibleDetections();
  if (!visibleDets.length) return;

  const selectedDet =
    selectedDetId !== null
      ? visibleDets.find((d) => d.detection_id === selectedDetId) || null
      : null;

  if (
    uiParams.spotlightEnabled &&
    selectedDet &&
    selectedDet.bbox &&
    selectedDet.bbox.length === 4 &&
    uiParams.dimOpacity > 0
  ) {
    const [sx1, sy1, sx2, sy2] = selectedDet.bbox;
    const rx = sx1 * scaleX;
    const ry = sy1 * scaleY;
    const rw = (sx2 - sx1) * scaleX;
    const rh = (sy2 - sy1) * scaleY;

    ctx.fillStyle = `rgba(5, 8, 14, ${uiParams.dimOpacity})`;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.clearRect(rx, ry, rw, rh);
  }

  const ordered = selectedDet
    ? [
        ...visibleDets.filter((d) => d.detection_id !== selectedDet.detection_id),
        selectedDet,
      ]
    : visibleDets;

  ordered.forEach((d) => {
    if (!d.bbox || d.bbox.length !== 4) return;
    const [x1, y1, x2, y2] = d.bbox;
    const isSelected = selectedDet && d.detection_id === selectedDet.detection_id;

    // When a detection is selected, fade other boxes using the slider opacity
    const boxAlpha = selectedDet ? (isSelected ? 1.0 : uiParams.otherBoxOpacity) : 0.88;
    if (boxAlpha <= 0) return;

    const rx = x1 * scaleX;
    const ry = y1 * scaleY;
    const rw = (x2 - x1) * scaleX;
    const rh = (y2 - y1) * scaleY;

    ctx.save();
    ctx.globalAlpha = boxAlpha;

    if (isSelected) {
      ctx.shadowColor = "rgba(251, 191, 36, 0.9)";
      ctx.shadowBlur = 12;
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 3;
    } else {
      ctx.strokeStyle = "#3b82f6";
      ctx.lineWidth = 1.75;
    }
    ctx.strokeRect(rx, ry, rw, rh);

    const idSuffix = d.person_name || d.character_name ? ` · ${d.person_name || d.character_name}` : "";
    const label = `#${d.detection_id} ${d.category}${idSuffix} (${d.confidence})`;
    ctx.font = isSelected ? "bold 12px sans-serif" : "11px sans-serif";
    const textW = ctx.measureText(label).width;
    const tagY = Math.max(16, ry - 4);

    ctx.fillStyle = isSelected ? "rgba(20, 24, 31, 0.92)" : "rgba(13, 17, 23, 0.82)";
    ctx.fillRect(rx, tagY - 12, textW + 8, 15);

    ctx.fillStyle = isSelected ? "#fbbf24" : "#93c5fd";
    ctx.fillText(label, rx + 4, tagY);
    ctx.restore();
  });
}

function renderDetections() {
  const container = document.getElementById("detections-container");
  const hiddenBanner = document.getElementById("hidden-boxes-banner");
  const hiddenText = document.getElementById("hidden-boxes-text");
  container.innerHTML = "";

  const allDets = currentDetail.detections || [];
  const visibleDets = getVisibleDetections();
  
  // Ensure shared datalist exists for Category editing
  let catDatalist = document.getElementById("alice-category-list");
  if (!catDatalist) {
    catDatalist = document.createElement("datalist");
    catDatalist.id = "alice-category-list";
    document.body.appendChild(catDatalist);
  }
  catDatalist.innerHTML = knownCategories
    .map((c) => `<option value="${escapeHtml(c)}"></option>`)
    .join("");

  // Always-visible top banner in right inspector whenever small boxes are hidden
  const hiddenCount = allDets.length - visibleDets.length;
  if (hiddenCount > 0) {
    hiddenText.textContent = `${hiddenCount} box(es) smaller than ${uiParams.minBoxPx}px hidden`;
    hiddenBanner.classList.remove("hidden");
  } else {
    hiddenBanner.classList.add("hidden");
  }

  if (selectedDetId !== null && !visibleDets.some((d) => d.detection_id === selectedDetId)) {
    selectedDetId = null;
  }

  for (const d of visibleDets) {
    const unk = d.tags.find((t) => t.name.startsWith("unknown_"));
    if (unk) {
      document.getElementById("old-id-input").value = unk.name;
      document.getElementById("cluster-type").value = unk.name.startsWith("unknown_character")
        ? "character_name"
        : "person_identity";
      break;
    }
  }

  visibleDets.forEach((d, idx) => {
    const isSelected = d.detection_id === selectedDetId;
    const card = document.createElement("div");
    card.className = "card" + (isSelected ? " selected-det" : "");

    const tagList = Array.isArray(d.general_tags)
      ? d.general_tags
      : d.tags
          .filter((t) => {
            const tt = (t.type || "").toLowerCase();
            return tt !== "person_identity" && tt !== "character_name" && tt !== "character";
          })
          .map((t) => t.name);

    const tagStr = tagList.join(", ");
    const w = d.bbox && d.bbox.length === 4 ? Math.round(d.bbox[2] - d.bbox[0]) : 0;
    const h = d.bbox && d.bbox.length === 4 ? Math.round(d.bbox[3] - d.bbox[1]) : 0;

    card.innerHTML = `
      <div class="det-header">
        <h3 class="det-title" title="Click to select/deselect bounding box">
          #${d.detection_id} · ${w}×${h}px (${d.confidence})
        </h3>
      </div>
      <div class="field-group">
        <label class="field-label">Category</label>
        <input id="det-cat-${idx}" list="alice-category-list" value="${escapeHtml(d.category)}" />
      </div>
      <div class="identity-grid">
        <div class="field-group no-margin">
          <label class="field-label">Character Name</label>
          <input id="det-char-${idx}" value="${escapeHtml(d.character_name || "")}" placeholder="e.g. iron_man" />
        </div>
        <div class="field-group no-margin">
          <label class="field-label">Person Name</label>
          <input id="det-person-${idx}" value="${escapeHtml(d.person_name || "")}" placeholder="e.g. bill_gates" />
        </div>
      </div>
      <div class="field-group">
        <label class="field-label">Tags</label>
        <input id="det-tags-${idx}" value="${escapeHtml(tagStr)}" placeholder="comma-separated" />
      </div>
      <div class="field-group no-margin">
        <label class="field-label">Description</label>
        <textarea id="det-desc-${idx}" rows="2">${escapeHtml(d.description)}</textarea>
      </div>
      <div class="det-actions">
        <button type="button" class="delete-det-btn danger small" data-det-id="${d.detection_id}" title="Delete false detection">
          Delete
        </button>
        <button type="button" class="save-det-btn small" data-det-id="${d.detection_id}" data-idx="${idx}">
          Save
        </button>
      </div>
    `;

    card.addEventListener("click", (e) => {
      if (e.target.closest("input, textarea, select, button")) return;
      selectedDetId = selectedDetId === d.detection_id ? null : d.detection_id;
      renderDetections();
      drawBoxes();
    });

    card.querySelector(".save-det-btn").addEventListener("click", () => saveDetection(d.detection_id, idx));
    card.querySelector(".delete-det-btn").addEventListener("click", () => deleteDetection(d.detection_id));
    container.appendChild(card);
  });
}

async function saveDetection(detId, idx) {
  const category = document.getElementById(`det-cat-${idx}`).value;
  const character_name = document.getElementById(`det-char-${idx}`).value;
  const person_name = document.getElementById(`det-person-${idx}`).value;
  const description = document.getElementById(`det-desc-${idx}`).value;
  const tags = document
    .getElementById(`det-tags-${idx}`)
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  try {
    const res = await fetch(`${API_BASE}/detections/${detId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        category,
        character_name,
        person_name,
        description,
        tags,
      }),
    });

    if (!res.ok) {
      showToast(await parseErrorDetail(res, "Save failed"), true);
      return;
    }

    const data = await res.json();
    showToast(`Saved Detection #${detId} (${data.category || category})`);
    const prevSelected = selectedDetId;
    await initFilters();
    await selectImage(currentDetail.image_id);
    selectedDetId = prevSelected;
    renderDetections();
    drawBoxes();
    await loadImages(currentOffset);
  } catch (err) {
    showToast(`Network/Save error: ${err.message}`, true);
  }
}

async function deleteDetection(detId) {
  if (!window.confirm(`Delete Detection #${detId}? This cannot be undone.`)) {
    return;
  }

  try {
    const res = await fetch(`${API_BASE}/detections/${detId}`, {
      method: "DELETE",
    });

    if (!res.ok) {
      showToast(await parseErrorDetail(res, "Delete failed"), true);
      return;
    }

    showToast(`Deleted Detection #${detId}`);
    if (selectedDetId === detId) {
      selectedDetId = null;
    }
    await initFilters();
    await selectImage(currentDetail.image_id);
    await loadImages(currentOffset);
  } catch (err) {
    showToast(`Network/Delete error: ${err.message}`, true);
  }
}

async function renameCluster() {
  const oldInput = document.getElementById("old-id-input");
  const newInput = document.getElementById("new-id-input");
  const searchInput = document.getElementById("search-input");
  const unnamedCheckbox = document.getElementById("unnamed-filter");

  const old_name = oldInput.value.trim();
  const new_name = newInput.value.trim();
  const tag_type = document.getElementById("cluster-type").value;

  if (!old_name || !new_name) {
    showToast("Enter both current tag and new name", true);
    return;
  }

  try {
    const res = await fetch(`${API_BASE}/rename-identity`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ old_name, new_name, tag_type }),
    });

    if (!res.ok) {
      showToast(await parseErrorDetail(res, "Rename failed"), true);
      return;
    }

    const data = await res.json();
    showToast(`Renamed ${data.old_name} -> ${data.new_name} (${data.updated_detections} dets)`);
    oldInput.value = data.new_name;
    newInput.value = "";

    if (searchInput.value.trim().toLowerCase() === data.old_name) {
      searchInput.value = data.new_name;
      if (unnamedCheckbox.checked) {
        unnamedCheckbox.checked = false;
      }
    }

    await initFilters();
    if (currentDetail) await selectImage(currentDetail.image_id);
    await loadImages(0);
  } catch (err) {
    showToast(`Network/Rename error: ${err.message}`, true);
  }
}

const viewerEl = document.getElementById("viewer");
if (window.ResizeObserver && viewerEl) {
  new ResizeObserver(() => drawBoxes()).observe(viewerEl);
}

document.getElementById("preview-img").addEventListener("load", () => {
  document.getElementById("viewer-loader").classList.add("hidden");
  drawBoxes();
});
window.addEventListener("resize", drawBoxes);

document.getElementById("cat-filter").addEventListener("change", () => loadImages(0));
document.getElementById("unnamed-filter").addEventListener("change", () => loadImages(0));
document.getElementById("search-btn").addEventListener("click", () => loadImages(0));

document.getElementById("prev-btn").addEventListener("click", () => {
  if (currentOffset >= pageSize) loadImages(currentOffset - pageSize);
});
document.getElementById("next-btn").addEventListener("click", () => {
  loadImages(currentOffset + pageSize);
});
document.getElementById("rename-btn").addEventListener("click", renameCluster);

window.addEventListener("keydown", (e) => {
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (!currentDetail || !currentItems.length) return;

  const curIdx = currentItems.findIndex((x) => x.image_id === currentDetail.image_id);
  if (e.key === "ArrowRight" && curIdx >= 0 && curIdx < currentItems.length - 1) {
    selectImage(currentItems[curIdx + 1].image_id);
  } else if (e.key === "ArrowLeft" && curIdx > 0) {
    selectImage(currentItems[curIdx - 1].image_id);
  }
});

// Boot sequence
setupTopBarControls();
setupAdjustableSidebars();
setupParameterControls();
setupTagAutocomplete();

(async function boot() {
  try {
    await Promise.all([initFilters(), loadImages(0)]);
  } finally {
    const bootLoader = document.getElementById("boot-loader");
    if (bootLoader) bootLoader.classList.add("fade-out");
  }
})();