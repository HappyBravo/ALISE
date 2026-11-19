import os
from typing import Dict, Any, List, Optional, Tuple

import duckdb


def connect_duckdb_readonly(db_path: str) -> duckdb.DuckDBPyConnection:
    """Opens an in-memory DuckDB session with the SQLite database attached READ_ONLY."""
    con = duckdb.connect()
    con.execute("INSTALL sqlite; LOAD sqlite;")
    safe_db_path = os.path.abspath(db_path).replace("\\", "/").replace("'", "''")
    con.execute(f"ATTACH '{safe_db_path}' AS sqlite_db (TYPE sqlite, READ_ONLY);")
    return con


def extract_color_terms(metadata: Optional[Dict[str, Any]]) -> List[str]:
    """Extracts normalized color keywords from get_visual_metadata() output."""
    if not metadata or not isinstance(metadata, dict):
        return []
    colors_dict = metadata.get("colors", {})
    terms: List[str] = []
    for key in ("major_color_name", "second_color_name"):
        val = colors_dict.get(key)
        if val and isinstance(val, str) and val.lower() != "none":
            for part in val.split("/"):
                cleaned = part.strip().lower()
                if cleaned:
                    terms.append(cleaned)
    return list(dict.fromkeys(terms))


def build_color_match_sql(color_terms: List[str], alias: str = "i") -> Tuple[str, List[str]]:
    """
    Builds a weighted SQL expression in [0.0, 1.0] matching color terms against
    images.metadata JSON (major=1.0, second=0.6, minor=0.3).
    """
    if not color_terms:
        return "0.0", []

    major_expr = f"COALESCE(json_extract_string({alias}.metadata, '$.colors.major_color_name'), '')"
    second_expr = f"COALESCE(json_extract_string({alias}.metadata, '$.colors.second_color_name'), '')"
    minor_expr = f"COALESCE(json_extract_string({alias}.metadata, '$.colors.minor_color_name'), '')"

    term_scores = []
    params: List[str] = []
    for term in color_terms:
        like_pat = f"%{term.lower()}%"
        term_scores.append(
            f"CASE "
            f"WHEN {major_expr} ILIKE ? THEN 1.0 "
            f"WHEN {second_expr} ILIKE ? THEN 0.6 "
            f"WHEN {minor_expr} ILIKE ? THEN 0.3 "
            f"ELSE 0.0 END"
        )
        params.extend([like_pat, like_pat, like_pat])

    avg_expr = f"(({' + '.join(term_scores)}) / {float(len(color_terms))})"
    return avg_expr, params