import os
import json
import sqlite3
from pathlib import Path
from typing import List, Optional, Dict, Any

from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent
config = dotenv_values(PROJECT_ROOT / ".env")

DB_DIR = PROJECT_ROOT / config.get("DB_DIR", "databases")
DB_PATH = DB_DIR / "image_pipeline.db"
FACE_DB_PATH = DB_DIR / "face_vault.db"
FACE_KEY = config.get("FACE_DB_KEY")

app = FastAPI(title="ALICE Dataset Curation & Identity Manager")


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


# ==============================================================================
# Pydantic Request Models
# ==============================================================================
class RenameIdentityRequest(BaseModel):
    old_name: str
    new_name: str
    tag_type: str = "person_identity"  # "person_identity" or "character"


class UpdateDetectionRequest(BaseModel):
    category: str
    description: str
    tags: List[str]


# ==============================================================================
# API Endpoints
# ==============================================================================
@app.get("/api/filters")
def get_filters() -> Dict[str, Any]:
    with get_db() as conn:
        cats = [
            r["category"]
            for r in conn.execute(
                "SELECT DISTINCT LOWER(category) AS category FROM detections WHERE category IS NOT NULL ORDER BY category;"
            ).fetchall()
        ]
        unknown_persons = [
            dict(r)
            for r in conn.execute("""
                SELECT t.tag_name, COUNT(DISTINCT d.image_id) AS image_count
                FROM tags t
                JOIN detection_tag_mapping m ON t.tag_id = m.tag_id
                JOIN detections d ON m.detection_id = d.detection_id
                WHERE LOWER(t.tag_name) LIKE 'unknown_face%'
                GROUP BY t.tag_name
                ORDER BY image_count DESC;
            """).fetchall()
        ]
        unknown_chars = [
            dict(r)
            for r in conn.execute("""
                SELECT t.tag_name, COUNT(DISTINCT d.image_id) AS image_count
                FROM tags t
                JOIN detection_tag_mapping m ON t.tag_id = m.tag_id
                JOIN detections d ON m.detection_id = d.detection_id
                WHERE LOWER(t.tag_name) LIKE 'unknown_character%'
                GROUP BY t.tag_name
                ORDER BY image_count DESC;
            """).fetchall()
        ]
    return {
        "categories": cats,
        "unknown_persons": unknown_persons,
        "unknown_characters": unknown_chars,
    }


@app.get("/api/images")
def list_images(
    category: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    unnamed_only: bool = Query(False),
    offset: int = Query(0, ge=0),
    limit: int = Query(40, ge=1, le=200),
) -> Dict[str, Any]:
    where_clauses = ["1=1"]
    params: List[Any] = []

    if category:
        where_clauses.append("""
            EXISTS (
                SELECT 1 FROM detections d
                WHERE d.image_id = i.image_id AND LOWER(d.category) = ?
            )
        """)
        params.append(category.strip().lower())

    if unnamed_only:
        where_clauses.append("""
            EXISTS (
                SELECT 1 FROM detections d
                JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
                JOIN tags t ON m.tag_id = t.tag_id
                WHERE d.image_id = i.image_id
                  AND (LOWER(t.tag_name) LIKE 'unknown_face%' OR LOWER(t.tag_name) LIKE 'unknown_character%')
            )
        """)

    if search:
        kw = f"%{search.strip().lower()}%"
        where_clauses.append("""
            (
                LOWER(i.file_name) LIKE ?
                OR EXISTS (
                    SELECT 1 FROM detections d
                    LEFT JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
                    LEFT JOIN tags t ON m.tag_id = t.tag_id
                    WHERE d.image_id = i.image_id
                      AND (LOWER(t.tag_name) LIKE ? OR LOWER(COALESCE(d.description, '')) LIKE ?)
                )
            )
        """)
        params.extend([kw, kw, kw])

    where_sql = " AND ".join(where_clauses)

    with get_db() as conn:
        total = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM images i WHERE {where_sql};", params
        ).fetchone()["cnt"]

        rows = conn.execute(
            f"""
            SELECT i.image_id, i.file_name, dir.dir_path
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE {where_sql}
            ORDER BY i.image_id ASC
            LIMIT ? OFFSET ?;
            """,
            params + [limit, offset],
        ).fetchall()

        items = []
        for r in rows:
            img_id = r["image_id"]
            det_summary = conn.execute(
                """
                SELECT DISTINCT t.tag_name
                FROM detections d
                JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
                JOIN tags t ON m.tag_id = t.tag_id
                WHERE d.image_id = ?
                  AND (LOWER(t.tag_type) IN ('person_identity', 'character')
                       OR LOWER(t.tag_name) LIKE 'unknown_%')
                LIMIT 4;
                """,
                (img_id,),
            ).fetchall()
            items.append({
                "image_id": img_id,
                "file_name": r["file_name"],
                "folder": os.path.basename(r["dir_path"]),
                "identities": [x["tag_name"] for x in det_summary],
            })

    return {"total": total, "items": items}


@app.get("/api/images/{image_id}")
def get_image_detail(image_id: int) -> Dict[str, Any]:
    with get_db() as conn:
        img = conn.execute(
            """
            SELECT i.image_id, i.file_name, i.metadata, dir.dir_path
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE i.image_id = ?;
            """,
            (image_id,),
        ).fetchone()
        if not img:
            raise HTTPException(status_code=404, detail="Image not found")

        dets = conn.execute(
            """
            SELECT detection_id, category, bbox, confidence, description
            FROM detections
            WHERE image_id = ?
            ORDER BY confidence DESC;
            """,
            (image_id,),
        ).fetchall()

        det_list = []
        for d in dets:
            tags = conn.execute(
                """
                SELECT t.tag_name, t.tag_type
                FROM detection_tag_mapping m
                JOIN tags t ON m.tag_id = t.tag_id
                WHERE m.detection_id = ?
                ORDER BY t.tag_name ASC;
                """,
                (d["detection_id"],),
            ).fetchall()
            det_list.append({
                "detection_id": d["detection_id"],
                "category": d["category"],
                "bbox": json.loads(d["bbox"]) if d["bbox"] else [],
                "confidence": round(float(d["confidence"] or 0.0), 4),
                "description": d["description"] or "",
                "tags": [{"name": t["tag_name"], "type": t["tag_type"]} for t in tags],
            })

    return {
        "image_id": img["image_id"],
        "file_name": img["file_name"],
        "full_path": os.path.join(img["dir_path"], img["file_name"]),
        "metadata": json.loads(img["metadata"]) if img["metadata"] else {},
        "detections": det_list,
    }


@app.get("/api/raw-image/{image_id}")
def serve_raw_image(image_id: int):
    with get_db() as conn:
        img = conn.execute(
            """
            SELECT i.file_name, dir.dir_path
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE i.image_id = ?;
            """,
            (image_id,),
        ).fetchone()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    full_path = os.path.join(img["dir_path"], img["file_name"])
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail=f"File missing on disk: {full_path}")
    return FileResponse(full_path)


@app.post("/api/rename-identity")
def rename_identity(req: RenameIdentityRequest) -> Dict[str, Any]:
    old_clean = req.old_name.strip().lower()
    new_clean = "_".join(req.new_name.strip().lower().split())
    if not old_clean or not new_clean:
        raise HTTPException(status_code=400, detail="Both old_name and new_name are required.")

    # 1. Sync encrypted biometric face vault if renaming a person cluster
    vault_updated = False
    if req.tag_type == "person_identity" and FACE_KEY and FACE_DB_PATH.exists():
        try:
            from pipeline.stage_2.person.stage2_person import PersonPipeline
            pp = PersonPipeline(face_db_path=str(FACE_DB_PATH), encryption_key=FACE_KEY)
            vault_updated = bool(pp.rename_identity(old_clean, new_clean))
        except Exception:
            vault_updated = False

    # 2. Update tags in image_pipeline.db (merges safely if new_clean already exists)
    with get_db() as conn:
        old_row = conn.execute(
            "SELECT tag_id FROM tags WHERE LOWER(tag_name) = ?;", (old_clean,)
        ).fetchone()
        if not old_row:
            raise HTTPException(status_code=404, detail=f"Tag '{old_clean}' not found in SQLite.")
        old_tag_id = old_row["tag_id"]

        existing_new = conn.execute(
            "SELECT tag_id FROM tags WHERE LOWER(tag_name) = ?;", (new_clean,)
        ).fetchone()

        if existing_new and existing_new["tag_id"] != old_tag_id:
            new_tag_id = existing_new["tag_id"]
            conn.execute(
                """
                INSERT OR IGNORE INTO detection_tag_mapping (detection_id, tag_id)
                SELECT detection_id, ? FROM detection_tag_mapping WHERE tag_id = ?;
                """,
                (new_tag_id, old_tag_id),
            )
            conn.execute("DELETE FROM detection_tag_mapping WHERE tag_id = ?;", (old_tag_id,))
            conn.execute("DELETE FROM tags WHERE tag_id = ?;", (old_tag_id,))
        else:
            conn.execute(
                "UPDATE tags SET tag_name = ?, tag_type = ? WHERE tag_id = ?;",
                (new_clean, req.tag_type, old_tag_id),
            )
        conn.commit()

    return {
        "status": "ok",
        "old_name": old_clean,
        "new_name": new_clean,
        "face_vault_synced": vault_updated,
    }


@app.put("/api/detections/{detection_id}")
def update_detection(detection_id: int, req: UpdateDetectionRequest) -> Dict[str, Any]:
    clean_cat = req.category.strip().lower()
    clean_desc = req.description.strip()
    clean_tags = list(dict.fromkeys(
        "_".join(t.strip().lower().split()) for t in req.tags if t.strip()
    ))

    with get_db() as conn:
        exists = conn.execute(
            "SELECT 1 FROM detections WHERE detection_id = ?;", (detection_id,)
        ).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Detection not found")

        conn.execute(
            "UPDATE detections SET category = ?, description = ? WHERE detection_id = ?;",
            (clean_cat, clean_desc, detection_id),
        )
        conn.execute("DELETE FROM detection_tag_mapping WHERE detection_id = ?;", (detection_id,))

        for tag in clean_tags:
            tag_type = (
                "person_identity"
                if clean_cat == "person" and not tag.startswith("unknown_")
                else ("character" if clean_cat == "character" else "general")
            )
            conn.execute(
                "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?);",
                (tag, tag_type),
            )
            tag_row = conn.execute(
                "SELECT tag_id FROM tags WHERE tag_name = ?;", (tag,)
            ).fetchone()
            conn.execute(
                "INSERT OR IGNORE INTO detection_tag_mapping (detection_id, tag_id) VALUES (?, ?);",
                (detection_id, tag_row["tag_id"]),
            )
        conn.commit()

    return {"status": "ok", "detection_id": detection_id, "tags": clean_tags}


# ==============================================================================
# Embedded Single-Page Web UI
# ==============================================================================
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>ALICE Curation & Identity Manager</title>
<style>
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: #0f1117; color: #e6edf3; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 330px; border-right: 1px solid #262b36; display: flex; flex-direction: column; background: #161b22; }
  #filters { padding: 12px; border-bottom: 1px solid #262b36; display: flex; flex-direction: column; gap: 8px; }
  input, select, textarea, button {
    background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 7px 10px; font-size: 13px;
  }
  button { cursor: pointer; background: #238636; border-color: #2ea043; font-weight: 600; }
  button.secondary { background: #21262d; border-color: #30363d; }
  button:hover { opacity: 0.92; }
  #thumb-list { flex: 1; overflow-y: auto; padding: 8px; display: grid; grid-template-columns: 1fr 1fr; gap: 8px; align-content: start; }
  .thumb-card {
    background: #0d1117; border: 2px solid #262b36; border-radius: 8px; padding: 6px; cursor: pointer; font-size: 11px;
  }
  .thumb-card.active { border-color: #58a6ff; }
  .thumb-card img { width: 100%; height: 95px; object-fit: cover; border-radius: 4px; display: block; margin-bottom: 4px; }
  .badge { display: inline-block; background: #1f6feb33; color: #79c0ff; padding: 1px 6px; border-radius: 10px; font-size: 10px; margin-top: 2px; }
  #main { flex: 1; display: flex; overflow: hidden; }
  #viewer { flex: 1.1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 16px; background: #090b10; position: relative; }
  #canvas-wrap { position: relative; max-width: 100%; max-height: 85vh; }
  #preview-img { max-width: 100%; max-height: 82vh; display: block; border-radius: 6px; }
  #bbox-overlay { position: absolute; top: 0; left: 0; pointer-events: none; }
  #inspector { flex: 1; overflow-y: auto; padding: 16px; border-left: 1px solid #262b36; display: flex; flex-direction: column; gap: 14px; }
  .card { background: #161b22; border: 1px solid #262b36; border-radius: 8px; padding: 12px; }
  .card h3 { margin: 0 0 8px 0; font-size: 14px; color: #79c0ff; }
  .row { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
  .row > * { flex: 1; }
  .toast { position: fixed; bottom: 16px; right: 16px; background: #238636; color: #fff; padding: 10px 16px; border-radius: 8px; display: none; font-size: 13px; }
</style>
</head>
<body>
  <div id="sidebar">
    <div id="filters">
      <div class="row" style="margin:0;">
        <select id="cat-filter"><option value="">All Categories</option></select>
        <label style="font-size:12px; flex:0 0 auto; display:flex; align-items:center; gap:4px;">
          <input type="checkbox" id="unnamed-filter" /> Unnamed only
        </label>
      </div>
      <div class="row" style="margin:0;">
        <input id="search-input" placeholder="Search filename, tag, OCR..." />
        <button class="secondary" style="flex:0 0 auto;" onclick="loadImages(0)">Go</button>
      </div>
      <div style="display:flex; justify-content:space-between; font-size:12px; color:#8b949e;">
        <span id="total-label">0 images</span>
        <div>
          <button class="secondary" style="padding:2px 8px;" onclick="prevPage()">Prev</button>
          <button class="secondary" style="padding:2px 8px;" onclick="nextPage()">Next</button>
        </div>
      </div>
    </div>
    <div id="thumb-list"></div>
  </div>

  <div id="main">
    <div id="viewer">
      <div id="canvas-wrap">
        <img id="preview-img" onload="drawBoxes()" />
        <canvas id="bbox-overlay"></canvas>
      </div>
      <div id="img-caption" style="margin-top:8px; font-size:12px; color:#8b949e;">Select an image from the left</div>
    </div>

    <div id="inspector">
      <div class="card">
        <h3>Batch Rename Identity Cluster (Updates All Matching Images)</h3>
        <div class="row">
          <select id="cluster-type">
            <option value="person_identity">Person (Face Vault + Tags)</option>
            <option value="character">Character (Tags)</option>
          </select>
          <input id="old-id-input" placeholder="Current tag (e.g. unknown_face_01)" />
        </div>
        <div class="row" style="margin:0;">
          <input id="new-id-input" placeholder="New canonical name (e.g. bill_gates / iron_man)" />
          <button style="flex:0 0 auto;" onclick="renameCluster()">Rename All</button>
        </div>
      </div>

      <div id="detections-container"></div>
    </div>
  </div>

  <div id="toast" class="toast"></div>

<script>
let currentOffset = 0;
const pageSize = 40;
let currentDetail = null;
let selectedDetIdx = 0;

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.display = "block";
  setTimeout(() => t.style.display = "none", 2600);
}

async function initFilters() {
  const res = await fetch("/api/filters");
  const data = await res.json();
  const sel = document.getElementById("cat-filter");
  data.categories.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c; opt.textContent = c;
    sel.appendChild(opt);
  });
}

async function loadImages(offset = 0) {
  currentOffset = offset;
  const cat = document.getElementById("cat-filter").value;
  const search = document.getElementById("search-input").value;
  const unnamed = document.getElementById("unnamed-filter").checked;
  const qs = new URLSearchParams({ offset, limit: pageSize, unnamed_only: unnamed });
  if (cat) qs.set("category", cat);
  if (search) qs.set("search", search);

  const res = await fetch("/api/images?" + qs.toString());
  const data = await res.json();
  document.getElementById("total-label").textContent = `${data.total} images`;

  const list = document.getElementById("thumb-list");
  list.innerHTML = "";
  data.items.forEach((item, idx) => {
    const div = document.createElement("div");
    div.className = "thumb-card";
    div.id = `card-${item.image_id}`;
    const badges = item.identities.map(id => `<span class="badge">${id}</span>`).join(" ");
    div.innerHTML = `
      <img src="/api/raw-image/${item.image_id}" loading="lazy" />
      <div style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${item.file_name}</div>
      <div>${badges}</div>
    `;
    div.onclick = () => selectImage(item.image_id);
    list.appendChild(div);
    if (idx === 0 && !currentDetail) selectImage(item.image_id);
  });
}

function prevPage() { if (currentOffset >= pageSize) loadImages(currentOffset - pageSize); }
function nextPage() { loadImages(currentOffset + pageSize); }

async function selectImage(imageId) {
  document.querySelectorAll(".thumb-card").forEach(el => el.classList.remove("active"));
  const card = document.getElementById(`card-${imageId}`);
  if (card) card.classList.add("active");

  const res = await fetch(`/api/images/${imageId}`);
  currentDetail = await res.json();
  selectedDetIdx = 0;

  document.getElementById("preview-img").src = `/api/raw-image/${imageId}`;
  document.getElementById("img-caption").textContent =
    `[ID: ${currentDetail.image_id}] ${currentDetail.file_name} — ${currentDetail.full_path}`;

  renderDetections();
}

function drawBoxes() {
  const img = document.getElementById("preview-img");
  const canvas = document.getElementById("bbox-overlay");
  if (!currentDetail || !img.naturalWidth) return;

  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;
  const scaleX = img.clientWidth / img.naturalWidth;
  const scaleY = img.clientHeight / img.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  currentDetail.detections.forEach((d, idx) => {
    if (!d.bbox || d.bbox.length !== 4) return;
    const [x1, y1, x2, y2] = d.bbox;
    ctx.strokeStyle = idx === selectedDetIdx ? "#3fb950" : "#58a6ff";
    ctx.lineWidth = idx === selectedDetIdx ? 3 : 1.5;
    ctx.strokeRect(x1 * scaleX, y1 * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);
    ctx.fillStyle = idx === selectedDetIdx ? "#3fb950" : "#58a6ff";
    ctx.font = "12px sans-serif";
    ctx.fillText(`#${d.detection_id} ${d.category} (${d.confidence})`, x1 * scaleX + 4, Math.max(14, y1 * scaleY - 4));
  });
}

function renderDetections() {
  const container = document.getElementById("detections-container");
  container.innerHTML = "";

  // Auto-fill cluster rename input if an unknown_face / unknown_character tag is present
  for (const d of currentDetail.detections) {
    const unk = d.tags.find(t => t.name.startsWith("unknown_"));
    if (unk) {
      document.getElementById("old-id-input").value = unk.name;
      document.getElementById("cluster-type").value = unk.name.startsWith("unknown_character") ? "character" : "person_identity";
      break;
    }
  }

  currentDetail.detections.forEach((d, idx) => {
    const card = document.createElement("div");
    card.className = "card";
    card.style.borderColor = idx === selectedDetIdx ? "#3fb950" : "#262b36";
    const tagStr = d.tags.map(t => t.name).join(", ");

    card.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <h3 style="margin:0; cursor:pointer;" onclick="selectedDetIdx=${idx}; drawBoxes(); renderDetections();">
          Detection #${d.detection_id} (conf=${d.confidence})
        </h3>
        <button onclick="saveDetection(${d.detection_id}, ${idx})">Save Detection</button>
      </div>
      <div class="row">
        <label style="flex:0 0 80px; font-size:12px;">Category</label>
        <input id="det-cat-${idx}" value="${d.category}" />
      </div>
      <div class="row">
        <label style="flex:0 0 80px; font-size:12px;">Tags</label>
        <input id="det-tags-${idx}" value="${tagStr}" placeholder="comma-separated tags" />
      </div>
      <div class="row" style="margin:0;">
        <label style="flex:0 0 80px; font-size:12px;">Description</label>
        <textarea id="det-desc-${idx}" rows="2">${d.description}</textarea>
      </div>
    `;
    container.appendChild(card);
  });
}

async function saveDetection(detId, idx) {
  const category = document.getElementById(`det-cat-${idx}`).value;
  const description = document.getElementById(`det-desc-${idx}`).value;
  const tags = document.getElementById(`det-tags-${idx}`).value.split(",").map(s => s.trim()).filter(Boolean);

  const res = await fetch(`/api/detections/${detId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ category, description, tags }),
  });
  if (res.ok) {
    showToast(`Saved Detection #${detId}`);
    selectImage(currentDetail.image_id);
    loadImages(currentOffset);
  }
}

async function renameCluster() {
  const old_name = document.getElementById("old-id-input").value;
  const new_name = document.getElementById("new-id-input").value;
  const tag_type = document.getElementById("cluster-type").value;

  const res = await fetch("/api/rename-identity", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ old_name, new_name, tag_type }),
  });
  const data = await res.json();
  if (res.ok) {
    showToast(`Renamed ${data.old_name} -> ${data.new_name}`);
    document.getElementById("new-id-input").value = "";
    selectImage(currentDetail.image_id);
    loadImages(currentOffset);
  } else {
    showToast(`Error: ${data.detail}`);
  }
}

window.addEventListener("resize", drawBoxes);
document.getElementById("cat-filter").addEventListener("change", () => loadImages(0));
document.getElementById("unnamed-filter").addEventListener("change", () => loadImages(0));
initFilters().then(() => loadImages(0));
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("curation_ui:app", host="127.0.0.1", port=8085, reload=False)