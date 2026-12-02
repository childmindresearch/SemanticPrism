"""
SemanticPrism Stage 3 Topology: 3D Galaxy + Isolated Community Graph Overlay
============================================================================
Standalone visualizer that combines:
  1. `cluster_3d_galaxy_visualization.html` (UMAP-3D / PCA-3D concept clouds,
     Fréchet mean centroids, density hulls, highway conduits, semantic refugees)
  2. `isolated_communities_only.html` (100% hub-decoupled, strictly intra-community
     node-edge connections derived from `refined_triplets.json`)

Outputs a dedicated standalone HTML dashboard:
  `outputs/03_topology/visuals/cluster_3d_galaxy_network_overlay.html`

Graph edges default to OFF on load (`show_graph_edges_default: false`) and can
be toggled ON/OFF instantaneously (button or `E` shortcut) with 60 FPS single-
draw-call `THREE.LineSegments` WebGL rendering, Edge Scope filtering (`All`,
`Core Backbone`, `1-Hop Ego Only`), opacity control, live UMAP <-> PCA morphing,
and interactive 1-hop neighbor inspection.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.topology.galaxy_3d import Galaxy3DVisualizer


class Galaxy3DNetworkOverlayVisualizer:
    """
    Generates `cluster_3d_galaxy_network_overlay.html` by enriching the 3D Galaxy
    manifold payload with strictly intra-community graph edges from Stage 2/3
    without altering `cluster_3d_galaxy_visualization.html` or `isolated_communities_only.html`.
    """

    DEFAULT_FILENAME = "cluster_3d_galaxy_network_overlay.html"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._base_galaxy = Galaxy3DVisualizer(config=self.config)

    @staticmethod
    def _extract_pair_aggregates(
        refined_triplets: List[Dict[str, Any]],
        entity_to_idx: Dict[str, int],
    ) -> Dict[Tuple[int, int], Dict[str, Any]]:
        """
        Aggregates directed triplets across mapped concept indices into canonical
        undirected node pairs `(min_idx, max_idx)` with total weight and dominant predicate.
        """
        pair_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for tr in refined_triplets:
            s_raw = str(tr.get("subject", "")).lower().strip()
            o_raw = str(tr.get("object", "")).lower().strip()
            if not s_raw or not o_raw or s_raw == o_raw:
                continue
            u_idx = entity_to_idx.get(s_raw)
            v_idx = entity_to_idx.get(o_raw)
            if u_idx is None or v_idx is None or u_idx == v_idx:
                continue

            a, b = (u_idx, v_idx) if u_idx < v_idx else (v_idx, u_idx)
            rec = pair_map.get((a, b))
            if rec is None:
                rec = {"weight": 0, "preds": Counter(), "ab_dir": 0}
                pair_map[(a, b)] = rec
            rec["weight"] += 1
            pred = str(tr.get("predicate", "") or "related_to").strip()
            if pred:
                rec["preds"][pred] += 1
            rec["ab_dir"] += 1 if u_idx == a else -1
        return pair_map

    @staticmethod
    def _build_intra_edges_for_pack(
        pack: Dict[str, Any],
        concepts_payload: List[Dict[str, Any]],
        pair_map: Dict[Tuple[int, int], Dict[str, Any]],
    ) -> Tuple[List[List[Any]], Dict[int, int]]:
        """
        Filters aggregated concept-pair edges to strictly intra-community connections
        (`comm_u == comm_v`) for a partition pack (`agglom` or `baseline`), matching
        `isolated_communities_only.html`.

        Returns:
            - `intra_edges`: list of `[src_idx, dst_idx, community_id, weight, top_pred, is_backbone]`
            - `comm_edge_counts`: mapping `community_id -> intra_edge_count`
        """
        raw_cc_map = pack.get("concept_community_map", {})
        idx_to_cid: Dict[int, int] = {}
        for k, info in raw_cc_map.items():
            idx_to_cid[int(k)] = int(info["community_id"])

        core_tiers = {"tier_1_nucleus", "tier_2_mechanics"}
        intra_edges: List[List[Any]] = []
        comm_edge_counts: Dict[int, int] = defaultdict(int)
        node_intra_deg: Dict[int, int] = defaultdict(int)

        for (a, b), rec in sorted(pair_map.items(), key=lambda x: (-x[1]["weight"], x[0][0], x[0][1])):
            cid_a = idx_to_cid.get(a)
            cid_b = idx_to_cid.get(b)
            if cid_a is None or cid_b is None or cid_a != cid_b:
                continue

            weight = int(rec["weight"])
            top_pred = rec["preds"].most_common(1)[0][0] if rec["preds"] else "related_to"
            src_idx, dst_idx = (a, b) if rec["ab_dir"] >= 0 else (b, a)

            tier_a = concepts_payload[a].get("tier_key", "")
            tier_b = concepts_payload[b].get("tier_key", "")
            is_backbone = 1 if (weight >= 2 or (tier_a in core_tiers and tier_b in core_tiers)) else 0

            intra_edges.append([src_idx, dst_idx, cid_a, weight, top_pred, is_backbone])
            comm_edge_counts[cid_a] += 1
            node_intra_deg[a] += 1
            node_intra_deg[b] += 1

        # Enrich community records and concept map with intra-community edge counts
        for comm in pack.get("communities", []):
            cid = int(comm["community_id"])
            comm["intra_edges_count"] = int(comm_edge_counts.get(cid, 0))

        for k, info in raw_cc_map.items():
            info["intra_degree"] = int(node_intra_deg.get(int(k), 0))

        pack["intra_edges"] = intra_edges
        pack.setdefault("meta", {})["total_intra_edges"] = len(intra_edges)
        pack["meta"]["backbone_intra_edges"] = sum(1 for e in intra_edges if e[5] == 1)
        return intra_edges, dict(comm_edge_counts)

    def compute_3d_galaxy_overlay_data(
        self,
        base_dir: Path = Path("outputs/03_topology"),
        refinement_dir: Path = Path("outputs/02_refinement"),
        force_recompute: bool = False,
    ) -> Dict[str, Any]:
        """
        Computes the full 3D Galaxy manifold data and enriches both the agglomerated
        and baseline partition packs with strictly intra-community graph edges.
        """
        galaxy_data = self._base_galaxy.compute_3d_galaxy_data(
            base_dir=base_dir,
            refinement_dir=refinement_dir,
            force_recompute=force_recompute,
        )

        concepts_payload = galaxy_data.get("concepts", [])
        entity_to_idx: Dict[str, int] = {
            str(c.get("entity", "")).lower().strip(): int(c["id"])
            for c in concepts_payload
            if str(c.get("entity", "")).strip()
        }

        refined_triplets: List[Dict[str, Any]] = []
        refined_path = refinement_dir / "refined_triplets.json"
        if refined_path.exists():
            try:
                with open(refined_path, "r", encoding="utf-8") as rf:
                    loaded = json.load(rf)
                    if isinstance(loaded, list):
                        refined_triplets = loaded
            except Exception as e:
                print(f"   -> [Warning] Could not read refined triplets for 3D edge overlay ({e})")

        pair_map = self._extract_pair_aggregates(refined_triplets, entity_to_idx)

        agglom_pack = galaxy_data.get("agglom")
        agglom_edges: List[List[Any]] = []
        if isinstance(agglom_pack, dict):
            agglom_edges, _ = self._build_intra_edges_for_pack(agglom_pack, concepts_payload, pair_map)
            # Propagate default agglomerated intra_degree onto top-level concepts
            cc_map = agglom_pack.get("concept_community_map", {})
            for c in concepts_payload:
                c_info = cc_map.get(c["id"]) or cc_map.get(str(c["id"]))
                c["intra_degree"] = int(c_info.get("intra_degree", 0)) if c_info else 0

        baseline_pack = galaxy_data.get("baseline")
        if isinstance(baseline_pack, dict):
            self._build_intra_edges_for_pack(baseline_pack, concepts_payload, pair_map)

        g_cfg = (
            self.config.get("topology", {}).get("galaxy_3d", {})
            if "topology" in self.config
            else self.config.get("galaxy_3d", {})
        )
        show_edges_default = bool(g_cfg.get("show_graph_edges_default", False))
        default_edge_scope = str(g_cfg.get("default_edge_filter", "all")).lower().strip()
        if default_edge_scope not in ("all", "backbone", "ego"):
            default_edge_scope = "all"

        galaxy_data["intra_edges"] = agglom_edges
        galaxy_data["meta"]["total_intra_edges"] = len(agglom_edges)
        galaxy_data["meta"]["show_graph_edges_default"] = show_edges_default
        galaxy_data["meta"]["default_edge_filter"] = default_edge_scope
        return galaxy_data

    def generate_3d_galaxy_network_overlay(
        self,
        base_dir: Path = Path("outputs/03_topology"),
        refinement_dir: Path = Path("outputs/02_refinement"),
        output_path: Optional[Path] = None,
        force_recompute: bool = False,
    ) -> Path:
        """
        Generates the standalone Three.js 3D Galaxy + Isolated Community Graph
        Overlay HTML file (`cluster_3d_galaxy_network_overlay.html`).
        """
        galaxy_data = self.compute_3d_galaxy_overlay_data(
            base_dir=base_dir,
            refinement_dir=refinement_dir,
            force_recompute=force_recompute,
        )

        if output_path is None:
            output_path = base_dir / "visuals" / self.DEFAULT_FILENAME
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data_json_str = json.dumps(galaxy_data)
        meta = galaxy_data["meta"]
        comms = galaxy_data["communities"]

        html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>SemanticPrism // 3D Galaxy &amp; Isolated Community Graph Overlay</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

  <!-- Three.js + OrbitControls -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>

  <style>
    :root {{
      --bg-dark: #060813;
      --bg-card: rgba(12, 18, 34, 0.84);
      --bg-card-border: rgba(255, 255, 255, 0.09);
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --accent-cyan: #00f0ff;
      --accent-emerald: #10b981;
      --accent-blue: #3b82f6;
      --accent-purple: #a855f7;
      --accent-rose: #f43f5e;
      --accent-gold: #eab308;
      --glow-cyan: 0 0 20px rgba(0, 240, 255, 0.45);
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      background-color: var(--bg-dark);
      color: var(--text-main);
      font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      user-select: none;
    }}

    #webgl-container {{
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      z-index: 1;
    }}

    header.hud-header {{
      position: absolute;
      top: 16px;
      left: 20px;
      right: 20px;
      z-index: 10;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      background: rgba(9, 14, 28, 0.78);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid var(--bg-card-border);
      border-radius: 14px;
      padding: 10px 20px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.5);
      pointer-events: auto;
    }}

    .logo-group {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}

    .logo-badge {{
      background: linear-gradient(135deg, rgba(0, 240, 255, 0.2), rgba(16, 185, 129, 0.22));
      border: 1px solid var(--accent-cyan);
      color: var(--accent-cyan);
      font-family: 'Orbitron', monospace;
      font-size: 10.5px;
      font-weight: 700;
      padding: 4px 9px;
      border-radius: 6px;
      letter-spacing: 1.3px;
      text-transform: uppercase;
      box-shadow: var(--glow-cyan);
    }}

    .title-text {{
      display: flex;
      flex-direction: column;
    }}

    .title-text h1 {{
      font-family: 'Orbitron', sans-serif;
      font-size: 15px;
      font-weight: 700;
      letter-spacing: 0.6px;
      background: linear-gradient(90deg, #fff, #94a3b8);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}

    .title-text p {{
      font-size: 11px;
      color: var(--text-muted);
    }}

    .partition-badge {{
      display: inline-block;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.8px;
      text-transform: uppercase;
      padding: 3px 8px;
      border-radius: 6px;
      background: rgba(168, 85, 247, 0.2);
      border: 1px solid var(--accent-purple);
      color: #c084fc;
      margin-left: 8px;
      vertical-align: middle;
    }}

    .partition-badge.baseline {{
      background: rgba(0, 240, 255, 0.15);
      border-color: var(--accent-cyan);
      color: var(--accent-cyan);
    }}

    .partition-toggle-btn {{
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid rgba(168, 85, 247, 0.5);
      color: #e2e8f0;
      font-family: 'Outfit', sans-serif;
      font-size: 11.5px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 8px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.22s ease;
    }}

    .partition-toggle-btn:hover {{
      background: rgba(168, 85, 247, 0.25);
      border-color: var(--accent-purple);
      color: #fff;
    }}

    /* Graph Edge Overlay Controls */
    .edge-overlay-bar {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid var(--bg-card-border);
      border-radius: 10px;
      padding: 3px 6px;
    }}

    .edge-toggle-btn {{
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.35);
      color: #cbd5e1;
      font-family: 'Outfit', sans-serif;
      font-size: 11.5px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 7px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.22s ease;
    }}

    .edge-toggle-btn:hover {{
      border-color: var(--accent-emerald);
      color: #fff;
    }}

    .edge-toggle-btn.active {{
      background: linear-gradient(135deg, rgba(16, 185, 129, 0.28), rgba(0, 240, 255, 0.22));
      border-color: var(--accent-emerald);
      color: #6ee7b7;
      box-shadow: 0 0 14px rgba(16, 185, 129, 0.35);
    }}

    .edge-subcontrols {{
      display: none;
      align-items: center;
      gap: 6px;
      padding-left: 4px;
      border-left: 1px solid rgba(255, 255, 255, 0.1);
    }}

    .edge-subcontrols.visible {{
      display: inline-flex;
    }}

    .edge-scope-select {{
      background: rgba(9, 14, 28, 0.9);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: #e2e8f0;
      font-family: 'Outfit', sans-serif;
      font-size: 11px;
      padding: 4px 8px;
      border-radius: 6px;
      outline: none;
      cursor: pointer;
    }}

    .edge-opacity-wrap {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 10px;
      color: var(--text-muted);
    }}

    .edge-opacity-slider {{
      width: 64px;
      accent-color: var(--accent-emerald);
      cursor: pointer;
    }}

    /* Engine Switcher */
    .engine-switcher {{
      display: flex;
      align-items: center;
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid var(--bg-card-border);
      border-radius: 10px;
      padding: 3px;
      gap: 4px;
    }}

    .engine-btn {{
      background: transparent;
      border: none;
      color: var(--text-muted);
      font-family: 'Outfit', sans-serif;
      font-size: 11.5px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 7px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 5px;
      transition: all 0.22s ease;
    }}

    .engine-btn.active {{
      background: linear-gradient(135deg, rgba(0, 240, 255, 0.25), rgba(59, 130, 246, 0.25));
      border: 1px solid rgba(0, 240, 255, 0.4);
      color: var(--accent-cyan);
      box-shadow: 0 0 12px rgba(0, 240, 255, 0.25);
    }}

    .engine-btn:hover:not(.active) {{
      color: #fff;
      background: rgba(255, 255, 255, 0.05);
    }}

    .stats-ribbon {{
      display: flex;
      align-items: center;
      gap: 14px;
    }}

    .stat-badge {{
      display: flex;
      flex-direction: column;
      align-items: flex-end;
    }}

    .stat-badge .val {{
      font-family: 'Orbitron', monospace;
      font-size: 13px;
      font-weight: 700;
      color: #fff;
    }}

    .stat-badge .lbl {{
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--text-muted);
    }}

    /* Left Drawer */
    aside.left-drawer {{
      position: absolute;
      top: 86px;
      left: 20px;
      bottom: 20px;
      width: 320px;
      z-index: 10;
      background: var(--bg-card);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      border: 1px solid var(--bg-card-border);
      border-radius: 14px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 15px 35px rgba(0,0,0,0.6);
      pointer-events: auto;
    }}

    .drawer-header {{
      padding: 14px 16px;
      border-bottom: 1px solid var(--bg-card-border);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}

    .drawer-header h3 {{
      font-family: 'Orbitron', sans-serif;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.5px;
      color: #e2e8f0;
      display: flex;
      align-items: center;
      gap: 8px;
    }}

    .search-box {{
      padding: 10px 14px;
      border-bottom: 1px solid var(--bg-card-border);
      background: rgba(0, 0, 0, 0.2);
    }}

    .search-box input {{
      width: 100%;
      background: rgba(15, 23, 42, 0.8);
      border: 1px solid var(--bg-card-border);
      border-radius: 8px;
      padding: 7px 12px;
      color: #fff;
      font-family: 'Outfit', sans-serif;
      font-size: 12px;
      outline: none;
    }}

    .search-box input:focus {{
      border-color: var(--accent-cyan);
    }}

    .comm-counter-badge {{
      font-size: 10.5px;
      font-family: 'JetBrains Mono', monospace;
      color: var(--accent-cyan);
      background: rgba(0, 240, 255, 0.12);
      border: 1px solid rgba(0, 240, 255, 0.25);
      border-radius: 4px;
      padding: 2px 7px;
    }}

    .comm-actions-toolbar {{
      display: flex;
      gap: 6px;
      padding: 6px 14px 10px 14px;
      border-bottom: 1px solid var(--bg-card-border);
      background: rgba(0, 0, 0, 0.15);
    }}

    .comm-tool-btn {{
      flex: 1;
      background: rgba(30, 41, 59, 0.7);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 6px;
      padding: 5px 6px;
      font-size: 11px;
      font-weight: 500;
      color: var(--text-muted);
      cursor: pointer;
      font-family: 'Outfit', sans-serif;
      transition: all 0.2s ease;
    }}

    .comm-tool-btn:hover {{
      background: rgba(51, 65, 85, 0.9);
      color: #fff;
      border-color: var(--accent-cyan);
    }}

    .community-list {{
      flex: 1;
      overflow-y: auto;
      padding: 8px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}

    .comm-item {{
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 9px;
      padding: 9px 12px;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 4px;
      transition: all 0.2s ease;
    }}

    .comm-item:hover {{
      background: rgba(30, 41, 59, 0.8);
      border-color: rgba(255, 255, 255, 0.15);
    }}

    .comm-item.active {{
      background: rgba(15, 23, 42, 0.95);
      border-color: var(--accent-cyan);
      box-shadow: 0 0 12px rgba(0, 240, 255, 0.2);
    }}

    .comm-item.comm-hidden {{
      opacity: 0.35;
      filter: grayscale(60%);
    }}

    .comm-item-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}

    .comm-title {{
      font-size: 12px;
      font-weight: 600;
      color: #f1f5f9;
      display: flex;
      align-items: center;
      gap: 8px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      flex: 1;
    }}

    .color-dot {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
      flex-shrink: 0;
    }}

    .comm-item-actions {{
      display: flex;
      align-items: center;
      gap: 5px;
      flex-shrink: 0;
    }}

    .comm-count {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 10.5px;
      color: var(--text-muted);
      margin-right: 2px;
    }}

    .comm-btn-icon {{
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.08);
      cursor: pointer;
      font-size: 12px;
      padding: 3px 5px;
      border-radius: 5px;
      line-height: 1;
    }}

    .comm-btn-icon.off {{
      opacity: 0.45;
      filter: grayscale(100%);
    }}

    .comm-theme {{
      font-size: 11px;
      color: #94a3b8;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    /* Bottom Control Bar */
    footer.bottom-bar {{
      position: absolute;
      bottom: 20px;
      left: 360px;
      right: 360px;
      z-index: 10;
      background: rgba(9, 14, 28, 0.85);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid var(--bg-card-border);
      border-radius: 12px;
      padding: 8px 18px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
      box-shadow: 0 10px 30px rgba(0,0,0,0.5);
      pointer-events: auto;
    }}

    .mode-pills {{
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }}

    .mode-pill {{
      background: rgba(15, 23, 42, 0.8);
      border: 1px solid var(--bg-card-border);
      color: var(--text-muted);
      font-size: 11px;
      font-weight: 500;
      padding: 6px 12px;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.2s ease;
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    .mode-pill:hover {{
      color: #fff;
      background: rgba(255, 255, 255, 0.08);
    }}

    .mode-pill.active {{
      background: rgba(0, 240, 255, 0.15);
      border-color: var(--accent-cyan);
      color: var(--accent-cyan);
    }}

    .cam-actions {{
      display: flex;
      gap: 8px;
    }}

    .cam-btn {{
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--bg-card-border);
      color: #cbd5e1;
      font-size: 11px;
      padding: 6px 12px;
      border-radius: 7px;
      cursor: pointer;
    }}

    .cam-btn:hover {{
      background: rgba(255, 255, 255, 0.15);
      color: #fff;
    }}

    /* Right Deep Inspector Drawer */
    aside.right-drawer {{
      position: absolute;
      top: 86px;
      right: 20px;
      bottom: 20px;
      width: 320px;
      z-index: 10;
      background: var(--bg-card);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      border: 1px solid var(--bg-card-border);
      border-radius: 14px;
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      box-shadow: 0 15px 35px rgba(0,0,0,0.6);
      pointer-events: auto;
      padding: 16px;
      gap: 12px;
    }}

    .inspector-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--bg-card-border);
      padding-bottom: 10px;
    }}

    .inspector-header h3 {{
      font-family: 'Orbitron', sans-serif;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.5px;
      color: var(--accent-cyan);
      text-transform: uppercase;
    }}

    .node-title-card {{
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid var(--bg-card-border);
      border-radius: 10px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}

    .node-name {{
      font-size: 15px;
      font-weight: 700;
      color: #fff;
      word-break: break-word;
    }}

    .node-tier-badge {{
      display: inline-block;
      align-self: flex-start;
      padding: 3px 8px;
      border-radius: 5px;
      font-size: 10px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}

    .tier-nucleus {{
      background: rgba(234, 179, 8, 0.2);
      border: 1px solid var(--accent-gold);
      color: var(--accent-gold);
    }}
    .tier-mechanics {{
      background: rgba(0, 240, 255, 0.2);
      border: 1px solid var(--accent-cyan);
      color: var(--accent-cyan);
    }}
    .tier-modifiers {{
      background: rgba(148, 163, 184, 0.2);
      border: 1px solid #94a3b8;
      color: #cbd5e1;
    }}

    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }}

    .metric-cell {{
      background: rgba(15, 23, 42, 0.7);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 8px;
      padding: 8px;
      display: flex;
      flex-direction: column;
    }}

    .metric-cell .lbl {{
      font-size: 9px;
      color: var(--text-muted);
      text-transform: uppercase;
    }}

    .metric-cell .val {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 13.5px;
      font-weight: 700;
      color: #fff;
    }}

    .quote-box {{
      background: rgba(0, 0, 0, 0.35);
      border-left: 3px solid var(--accent-cyan);
      border-radius: 0 8px 8px 0;
      padding: 10px;
      font-size: 11px;
      color: #cbd5e1;
      line-height: 1.5;
      max-height: 120px;
      overflow-y: auto;
      font-style: italic;
    }}

    .refugee-alert {{
      background: rgba(244, 63, 94, 0.15);
      border: 1px solid var(--accent-rose);
      border-radius: 8px;
      padding: 10px;
      font-size: 11px;
      color: #fecdd3;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}

    .neighbors-card, .theme-breakdown-card {{
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid var(--bg-card-border);
      border-radius: 10px;
      padding: 9px 11px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 165px;
      overflow-y: auto;
    }}

    .neighbor-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      padding: 5px 7px;
      border-radius: 6px;
      background: rgba(15, 23, 42, 0.65);
      border: 1px solid rgba(255, 255, 255, 0.04);
      cursor: pointer;
      font-size: 11px;
      transition: all 0.15s ease;
    }}

    .neighbor-row:hover {{
      border-color: var(--accent-emerald);
      background: rgba(16, 185, 129, 0.14);
    }}

    .neighbor-pred {{
      font-size: 9.5px;
      color: var(--text-muted);
      font-family: 'JetBrains Mono', monospace;
    }}

    .theme-item {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}

    .theme-item-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
    }}

    .theme-name {{
      color: #e2e8f0;
      font-weight: 500;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 175px;
    }}

    .theme-stat {{
      color: var(--accent-cyan);
      font-weight: 700;
      font-size: 11px;
      font-family: 'JetBrains Mono', monospace;
      white-space: nowrap;
    }}

    .theme-bar-bg {{
      width: 100%;
      height: 4px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 2px;
      overflow: hidden;
    }}

    .theme-bar-fill {{
      height: 100%;
      border-radius: 2px;
    }}

    #hover-tooltip {{
      position: absolute;
      z-index: 100;
      background: rgba(9, 14, 28, 0.92);
      backdrop-filter: blur(12px);
      border: 1px solid var(--accent-cyan);
      border-radius: 8px;
      padding: 8px 12px;
      pointer-events: none;
      display: none;
      box-shadow: 0 8px 24px rgba(0,0,0,0.6);
      max-width: 280px;
    }}

    #hover-tooltip .tt-title {{
      font-size: 12px;
      font-weight: 700;
      color: #fff;
      margin-bottom: 2px;
    }}

    #hover-tooltip .tt-sub {{
      font-size: 10px;
      color: var(--text-muted);
    }}
  </style>
</head>
<body>

  <div id="webgl-container"></div>

  <!-- Top Floating HUD -->
  <header class="hud-header">
    <div class="logo-group">
      <div class="logo-badge">GALAXY + GRAPH OVERLAY</div>
      <div class="title-text">
        <div style="display:flex; align-items:center;">
          <h1>SemanticPrism // 3D Cluster &amp; Community Graph</h1>
          <span id="partition-badge" class="partition-badge">Agglomerated Clusters (Macro)</span>
        </div>
        <p>3D Embedding Manifolds + Hub-Decoupled Intra-Community Graph Connections (Press <b>E</b> to Toggle Edges)</p>
      </div>
    </div>

    <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
      <button id="btn-toggle-partition" class="partition-toggle-btn" style="display:none;" title="Toggle between Agglomerated Macro Clusters and Baseline Granular Communities">
        <span>🔄</span>
        <span id="partition-toggle-text">Switch to Baseline Communities</span>
      </button>

      <!-- Graph Node-Edge Overlay Controls (Defaults OFF) -->
      <div class="edge-overlay-bar">
        <button id="btn-toggle-graph-edges" class="edge-toggle-btn" title="Toggle isolated intra-community graph node-edge connections ON/OFF (Shortcut: E)">
          <span>🕸️</span>
          <span id="edge-toggle-label">Graph Edges: OFF</span>
        </button>
        <div id="edge-subcontrols" class="edge-subcontrols">
          <select id="edge-scope-select" class="edge-scope-select" title="Choose which intra-community edges to render">
            <option value="all">All Intra-Edges</option>
            <option value="backbone">Core Backbone (T1–T2 / w&ge;2)</option>
            <option value="ego">1-Hop Selected/Hovered Node Only</option>
          </select>
          <label class="edge-opacity-wrap" title="Adjust 3D graph edge filament opacity">
            <span>Opacity</span>
            <input type="range" id="edge-opacity-slider" class="edge-opacity-slider" min="8" max="85" value="32">
          </label>
        </div>
      </div>

      <!-- Engine Switcher -->
      <div class="engine-switcher">
        <button id="btn-engine-umap" class="engine-btn active" title="Non-linear manifold preserving local &amp; global clusters">
          <span>✨</span>
          <span>UMAP 3D</span>
        </button>
        <button id="btn-engine-pca" class="engine-btn" title="Deterministic global variance linear projection">
          <span>📐</span>
          <span>PCA 3D ({meta["pca_explained_variance_pct"]}%)</span>
        </button>
      </div>
    </div>

    <!-- Stats Ribbon -->
    <div class="stats-ribbon">
      <div class="stat-badge">
        <span class="val" id="stat-total-comms">{meta["total_communities"]}</span>
        <span class="lbl">Centroids</span>
      </div>
      <div class="stat-badge">
        <span class="val" id="stat-total-concepts">{meta["total_concepts"]}</span>
        <span class="lbl">Concepts</span>
      </div>
      <div class="stat-badge">
        <span class="val" id="stat-total-intra-edges" style="color:var(--accent-emerald);">{meta["total_intra_edges"]}</span>
        <span class="lbl">Intra-Edges</span>
      </div>
      <div class="stat-badge">
        <span class="val" id="stat-total-highways">{meta["total_highways"]}</span>
        <span class="lbl">Highways</span>
      </div>
      <div class="stat-badge">
        <span class="val" id="stat-total-refugees" style="color:var(--accent-rose);">{meta["total_refugees"]}</span>
        <span class="lbl">Refugees</span>
      </div>
    </div>
  </header>

  <!-- Left Drawer: Celestial Communities -->
  <aside class="left-drawer">
    <div class="drawer-header">
      <div style="display:flex; justify-content:space-between; align-items:center; width:100%;">
        <h3><span>🪐</span> Community Galaxies</h3>
        <span id="visible-comm-counter" class="comm-counter-badge">{len(comms)} / {len(comms)} Visible</span>
      </div>
    </div>
    <div class="search-box">
      <input type="text" id="filter-input" placeholder="Search concepts or clusters...">
    </div>
    <div class="comm-actions-toolbar">
      <button id="btn-show-all-comms" class="comm-tool-btn" title="Show all communities">👁️ All</button>
      <button id="btn-hide-all-comms" class="comm-tool-btn" title="Hide all communities">🚫 None</button>
      <button id="btn-invert-comms" class="comm-tool-btn" title="Invert visible communities">🔄 Invert</button>
    </div>
    <div class="community-list" id="community-list"></div>
  </aside>

  <!-- Bottom Control Bar -->
  <footer class="bottom-bar">
    <div class="mode-pills">
      <button class="mode-pill active" data-mode="all"><span>🌌</span> All Elements</button>
      <button class="mode-pill" data-mode="centroids"><span>🪐</span> Centroids &amp; Highways</button>
      <button class="mode-pill" data-mode="hulls"><span>🛡️</span> Density Hulls</button>
      <button class="mode-pill" data-mode="refugees"><span>🚨</span> Semantic Refugees</button>
      <button class="mode-pill" data-mode="tier1"><span>👑</span> Tier 1 Nuclei</button>
    </div>

    <div class="cam-actions">
      <button id="btn-reset-cam" class="cam-btn" title="Reset camera to default orbital perspective">Reset View</button>
      <button id="btn-top-view" class="cam-btn" title="Align camera to top-down 2D plane">Top-Down</button>
      <button id="btn-auto-rotate" class="cam-btn" title="Toggle gentle cinematic orbit">Orbit: ON</button>
    </div>
  </footer>

  <!-- Right Drawer: Deep Concept & Graph Neighbor Inspector -->
  <aside class="right-drawer" id="right-drawer">
    <div class="inspector-header">
      <h3>Entity &amp; Graph Inspector</h3>
      <span id="inspector-source" style="font-size:10px; color:var(--text-muted);">Hover or Click</span>
    </div>

    <div class="node-title-card">
      <div id="inspector-name" class="node-name">Select an Entity</div>
      <div id="inspector-tier" class="node-tier-badge tier-nucleus">Tier 1: Nucleus</div>
      <div id="inspector-community" style="font-size:11px; color:var(--accent-cyan);">Community #0</div>
    </div>

    <div class="metric-grid">
      <div class="metric-cell">
        <span class="lbl">Composite Score</span>
        <span id="m-composite" class="val">--</span>
      </div>
      <div class="metric-cell">
        <span class="lbl">Prototypicality</span>
        <span id="m-proto" class="val">--</span>
      </div>
      <div class="metric-cell">
        <span class="lbl">Intra-Comm Degree</span>
        <span id="m-intradeg" class="val" style="color:var(--accent-emerald);">--</span>
      </div>
      <div class="metric-cell">
        <span class="lbl">Context Fidelity</span>
        <span id="m-fid" class="val">--</span>
      </div>
    </div>

    <div id="refugee-alert-box" class="refugee-alert" style="display:none;">
      <strong>⚠️ Cross-Border Semantic Refugee</strong>
      <span id="refugee-alert-desc">Attracted to external community</span>
    </div>

    <!-- Intra-Community Graph Neighbors (from isolated_communities_only) -->
    <div id="neighbors-section">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
        <span style="font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:var(--text-muted);">Intra-Community Connections</span>
        <span id="neighbors-count" style="font-size:10px; color:var(--accent-emerald); font-weight:700; font-family:'JetBrains Mono',monospace;">0 edges</span>
      </div>
      <div id="inspector-neighbors" class="neighbors-card">
        <span style="font-size:11px; color:var(--text-muted); font-style:italic;">Click any concept node to inspect and jump across its intra-community edges.</span>
      </div>
    </div>

    <div>
      <span style="font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:var(--text-muted); display:block; margin-bottom:6px;">Exemplar Source Grounding</span>
      <div id="inspector-quote" class="quote-box">Hover or click a node in the 3D space to inspect its empirical evidence quote.</div>
    </div>

    <div id="themes-section">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
        <span style="font-size:10px; text-transform:uppercase; letter-spacing:0.5px; color:var(--text-muted);">Cluster Extracted Themes</span>
        <span id="themes-total-count" style="font-size:10px; color:var(--accent-cyan); font-weight:700; font-family:'JetBrains Mono',monospace;">--</span>
      </div>
      <div id="inspector-themes" class="theme-breakdown-card">
        <span style="font-size:11px; color:var(--text-muted); font-style:italic;">Select a cluster to inspect its original theme distribution.</span>
      </div>
    </div>
  </aside>

  <div id="hover-tooltip">
    <div class="tt-title" id="tt-title"></div>
    <div class="tt-sub" id="tt-sub"></div>
  </div>

  <script>
    const GALAXY_DATA = {data_json_str};
  </script>

  <script>
    // =========================================================================
    // STATE & ENGINE VARIABLES
    // =========================================================================
    let currentEngine = 'umap';
    let currentFilterMode = 'all';
    let selectedCommunityId = null;
    let selectedConceptId = null;
    let hoveredConceptId = null;
    let autoRotate = true;

    // Intra-Community Graph Edge Overlay State (OFF by default per user spec)
    let showGraphEdges = Boolean(GALAXY_DATA.meta && GALAXY_DATA.meta.show_graph_edges_default);
    let edgeScopeMode = (GALAXY_DATA.meta && GALAXY_DATA.meta.default_edge_filter) || 'all';
    let edgeOpacity = 0.32;

    let isAgglomerated = true;
    const hasBaseline = Boolean(GALAXY_DATA.has_baseline && GALAXY_DATA.baseline);
    let activeData = (GALAXY_DATA.agglom || GALAXY_DATA);

    const container = document.getElementById('webgl-container');
    const width = window.innerWidth;
    const height = window.innerHeight;

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x060813, 0.0022);

    const camera = new THREE.PerspectiveCamera(52, width / height, 0.1, 2000);
    camera.position.set(0, 45, 175);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: false, powerPreference: 'high-performance' }});
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.maxDistance = 500;
    controls.minDistance = 10;
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 0.45;

    scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const dirLight = new THREE.DirectionalLight(0x00f0ff, 0.6);
    dirLight.position.set(100, 150, 100);
    scene.add(dirLight);

    // Starfield Background
    const starCount = 2600;
    const starGeo = new THREE.BufferGeometry();
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount * 3; i += 3) {{
      starPos[i] = (Math.random() - 0.5) * 1200;
      starPos[i + 1] = (Math.random() - 0.5) * 1200;
      starPos[i + 2] = (Math.random() - 0.5) * 1200;
    }}
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const starPoints = new THREE.Points(
      starGeo,
      new THREE.PointsMaterial({{ color: 0x94a3b8, size: 1.4, transparent: true, opacity: 0.58, sizeAttenuation: true }})
    );
    scene.add(starPoints);

    const grid = new THREE.GridHelper(260, 26, 0x1e293b, 0x0f172a);
    grid.position.y = -65;
    grid.material.opacity = 0.42;
    grid.material.transparent = true;
    scene.add(grid);

    // =========================================================================
    // 3D GROUPS & SINGLE-DRAW-CALL GRAPH EDGE BUFFERS
    // =========================================================================
    const centroidGroup = new THREE.Group();
    const conceptGroup = new THREE.Group();
    const hullGroup = new THREE.Group();
    const highwayGroup = new THREE.Group();
    const refugeeGroup = new THREE.Group();
    const intraEdgeGroup = new THREE.Group();
    const egoEdgeGroup = new THREE.Group();

    scene.add(intraEdgeGroup);
    scene.add(egoEdgeGroup);
    scene.add(hullGroup);
    scene.add(highwayGroup);
    scene.add(refugeeGroup);
    scene.add(conceptGroup);
    scene.add(centroidGroup);

    const centroidMeshes = [];
    const conceptMeshes = [];
    const hullMeshes = [];
    const highwayLines = [];
    const refugeeLines = [];

    let communityMap = {{}};
    let adjacencyByNode = new Map();
    let visibleCommunityIds = new Set();

    function rebuildCommunityMap() {{
      communityMap = {{}};
      activeData.communities.forEach(c => {{ communityMap[c.community_id] = c; }});
    }}

    function rebuildAdjacencyIndex() {{
      adjacencyByNode = new Map();
      const edges = activeData.intra_edges || [];
      edges.forEach((e, edgeIdx) => {{
        const u = e[0], v = e[1], cid = e[2], w = e[3], pred = e[4], isBackbone = e[5];
        if (!adjacencyByNode.has(u)) adjacencyByNode.set(u, []);
        if (!adjacencyByNode.has(v)) adjacencyByNode.set(v, []);
        adjacencyByNode.get(u).push({{ neighborId: v, cid, weight: w, pred, dir: 'out', isBackbone, edgeIdx }});
        adjacencyByNode.get(v).push({{ neighborId: u, cid, weight: w, pred, dir: 'in', isBackbone, edgeIdx }});
      }});
    }}

    rebuildCommunityMap();
    rebuildAdjacencyIndex();

    // 1. Centroids
    const centroidGeo = new THREE.SphereGeometry(3.6, 32, 32);
    function rebuildCentroids(engine) {{
      while (centroidGroup.children.length > 0) centroidGroup.remove(centroidGroup.children[0]);
      centroidMeshes.length = 0;

      activeData.communities.forEach(c => {{
        const color = new THREE.Color(c.color);
        const mat = new THREE.MeshStandardMaterial({{
          color: color,
          emissive: color,
          emissiveIntensity: 0.85,
          roughness: 0.2,
          metalness: 0.8
        }});
        const mesh = new THREE.Mesh(centroidGeo, mat);
        mesh.userData = {{
          type: 'centroid',
          community_id: c.community_id,
          label: c.label,
          theme: c.headline_theme,
          total_concepts: c.total_concepts,
          intra_edges_count: c.intra_edges_count || 0,
          pca_pos: new THREE.Vector3(...c.pca_3d),
          umap_pos: new THREE.Vector3(...c.umap_3d),
          color: c.color,
          exemplar_concepts: c.exemplar_concepts
        }};
        mesh.position.copy(engine === 'umap' ? mesh.userData.umap_pos : mesh.userData.pca_pos);

        const ringMesh = new THREE.Mesh(
          new THREE.RingGeometry(4.8, 5.4, 32),
          new THREE.MeshBasicMaterial({{ color: color, side: THREE.DoubleSide, transparent: true, opacity: 0.65 }})
        );
        ringMesh.rotation.x = Math.PI / 2;
        mesh.add(ringMesh);

        centroidGroup.add(mesh);
        centroidMeshes.push(mesh);
      }});
    }}
    rebuildCentroids('umap');

    // 2. Concept Meshes
    const tierGeoNucleus = new THREE.SphereGeometry(1.6, 16, 16);
    const tierGeoMechanics = new THREE.SphereGeometry(1.1, 14, 14);
    const tierGeoModifiers = new THREE.SphereGeometry(0.75, 10, 10);

    GALAXY_DATA.concepts.forEach(item => {{
      const nodeInfo = (activeData.concept_community_map && activeData.concept_community_map[item.id]) || item;
      const cMeta = communityMap[nodeInfo.community_id] || {{ color: '#00f0ff', headline_theme: `Community #${{nodeInfo.community_id}}` }};
      const baseColor = new THREE.Color(cMeta.color);

      let geo = tierGeoMechanics;
      let emissiveIntensity = 0.35;
      if (item.tier_key === 'tier_1_nucleus') {{
        geo = tierGeoNucleus;
        emissiveIntensity = 0.75;
      }} else if (item.tier_key === 'tier_3_modifiers') {{
        geo = tierGeoModifiers;
        emissiveIntensity = 0.15;
      }}

      const mat = new THREE.MeshStandardMaterial({{
        color: baseColor,
        emissive: baseColor,
        emissiveIntensity: emissiveIntensity,
        roughness: 0.35,
        metalness: 0.5
      }});

      const mesh = new THREE.Mesh(geo, mat);
      mesh.userData = {{
        type: 'concept',
        ...item,
        community_id: nodeInfo.community_id,
        community_label: nodeInfo.community_label || cMeta.headline_theme || `Community #${{nodeInfo.community_id}}`,
        color: cMeta.color,
        intra_degree: nodeInfo.intra_degree ?? item.intra_degree ?? 0,
        is_refugee: Boolean(nodeInfo.is_refugee),
        refugee_target_id: nodeInfo.refugee_target_id,
        refugee_delta: nodeInfo.refugee_delta || 0.0,
        pca_pos: new THREE.Vector3(...item.pca_3d),
        umap_pos: new THREE.Vector3(...item.umap_3d)
      }};
      mesh.position.copy(mesh.userData.umap_pos);
      conceptGroup.add(mesh);
      conceptMeshes.push(mesh);
    }});

    function updateConceptPartitions() {{
      if (!activeData.concept_community_map) return;
      conceptMeshes.forEach(mesh => {{
        const nodeInfo = activeData.concept_community_map[mesh.userData.id];
        if (nodeInfo) {{
          mesh.userData.community_id = nodeInfo.community_id;
          mesh.userData.community_label = nodeInfo.community_label;
          mesh.userData.color = nodeInfo.color;
          mesh.userData.intra_degree = nodeInfo.intra_degree ?? 0;
          mesh.userData.is_refugee = Boolean(nodeInfo.is_refugee);
          mesh.userData.refugee_target_id = nodeInfo.refugee_target_id;
          mesh.userData.refugee_delta = nodeInfo.refugee_delta || 0.0;
          const baseColor = new THREE.Color(nodeInfo.color);
          mesh.material.color = baseColor;
          mesh.material.emissive = baseColor;
        }}
      }});
    }}

    // 3. Density Hulls
    function rebuildHulls(engine) {{
      while (hullGroup.children.length > 0) hullGroup.remove(hullGroup.children[0]);
      hullMeshes.length = 0;

      activeData.communities.forEach(c => {{
        const color = new THREE.Color(c.color);
        const hullMesh = new THREE.Mesh(
          new THREE.IcosahedronGeometry(1.0, 3),
          new THREE.MeshBasicMaterial({{ color: color, wireframe: true, transparent: true, opacity: 0.13 }})
        );
        hullMesh.userData = {{
          community_id: c.community_id,
          radius_pca: c.radius_pca,
          radius_umap: c.radius_umap,
          pca_pos: new THREE.Vector3(...c.pca_3d),
          umap_pos: new THREE.Vector3(...c.umap_3d)
        }};
        hullMesh.position.copy(engine === 'umap' ? hullMesh.userData.umap_pos : hullMesh.userData.pca_pos);
        hullMesh.scale.setScalar(engine === 'umap' ? c.radius_umap : c.radius_pca);
        hullGroup.add(hullMesh);
        hullMeshes.push(hullMesh);
      }});
    }}
    rebuildHulls('umap');

    // 4. Inter-Community Highway Conduits
    function rebuildHighways(engine) {{
      while (highwayGroup.children.length > 0) highwayGroup.remove(highwayGroup.children[0]);
      highwayLines.length = 0;

      activeData.highways.forEach(hw => {{
        const sMeta = communityMap[hw.source];
        const tMeta = communityMap[hw.target];
        if (!sMeta || !tMeta) return;

        const p1 = engine === 'umap' ? new THREE.Vector3(...sMeta.umap_3d) : new THREE.Vector3(...sMeta.pca_3d);
        const p2 = engine === 'umap' ? new THREE.Vector3(...tMeta.umap_3d) : new THREE.Vector3(...tMeta.pca_3d);
        const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
        mid.y += p1.distanceTo(p2) * 0.12;

        const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2);
        const tubeRadius = Math.min(1.4, Math.max(0.3, Math.log10(hw.edge_count + 1) * 0.7));
        const color = new THREE.Color(sMeta.color).lerp(new THREE.Color(tMeta.color), 0.5);
        const tubeMesh = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 24, tubeRadius, 8, false),
          new THREE.MeshBasicMaterial({{ color: color, transparent: true, opacity: 0.35 }})
        );
        tubeMesh.userData = {{ type: 'highway', source: hw.source, target: hw.target, count: hw.edge_count }};
        highwayGroup.add(tubeMesh);
        highwayLines.push(tubeMesh);
      }});
    }}
    rebuildHighways('umap');

    // 5. Refugee Rays
    function rebuildRefugees(engine) {{
      while (refugeeGroup.children.length > 0) refugeeGroup.remove(refugeeGroup.children[0]);
      refugeeLines.length = 0;

      activeData.refugees.forEach(ref => {{
        const concept = GALAXY_DATA.concepts[ref.concept_id];
        const targetComm = communityMap[ref.target_community];
        if (!concept || !targetComm) return;

        const p1 = engine === 'umap' ? new THREE.Vector3(...concept.umap_3d) : new THREE.Vector3(...concept.pca_3d);
        const p2 = engine === 'umap' ? new THREE.Vector3(...targetComm.umap_3d) : new THREE.Vector3(...targetComm.pca_3d);
        const line = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([p1, p2]),
          new THREE.LineDashedMaterial({{ color: 0xf43f5e, dashSize: 1.5, gapSize: 0.8, transparent: true, opacity: 0.65 }})
        );
        line.computeLineDistances();
        line.userData = {{ type: 'refugee_ray', ...ref }};
        refugeeGroup.add(line);
        refugeeLines.push(line);
      }});
    }}
    rebuildRefugees('umap');

    // =========================================================================
    // 6. BATCHED INTRA-COMMUNITY GRAPH EDGES (1 DRAW CALL + 1-HOP EGO LAYER)
    // =========================================================================
    let intraEdgeSegments = null;
    let activeRenderedEdgePairs = []; // [[u, v], ...] for fast live UMAP<->PCA tween updates
    let egoEdgeSegments = null;
    let activeEgoPairs = [];

    const intraEdgeMaterial = new THREE.LineBasicMaterial({{
      vertexColors: true,
      transparent: true,
      opacity: edgeOpacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    }});

    const egoEdgeMaterial = new THREE.LineBasicMaterial({{
      color: 0x6ee7b7,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    }});

    function rebuildIntraEdgeBuffer() {{
      while (intraEdgeGroup.children.length > 0) {{
        const prev = intraEdgeGroup.children[0];
        if (prev.geometry) prev.geometry.dispose();
        intraEdgeGroup.remove(prev);
      }}
      intraEdgeSegments = null;
      activeRenderedEdgePairs = [];

      if (!showGraphEdges || edgeScopeMode === 'ego') {{
        rebuildEgoEdgeBuffer();
        return;
      }}

      const edges = activeData.intra_edges || [];
      const eligible = [];
      for (let i = 0; i < edges.length; i++) {{
        const e = edges[i];
        const u = e[0], v = e[1], cid = e[2], w = e[3], isBackbone = e[5];
        if (!visibleCommunityIds.has(cid)) continue;
        if (edgeScopeMode === 'backbone' && !isBackbone) continue;
        const mU = conceptMeshes[u];
        const mV = conceptMeshes[v];
        if (!mU || !mV || (!mU.visible && !mV.visible)) continue;
        eligible.push(e);
      }}

      if (eligible.length === 0) {{
        rebuildEgoEdgeBuffer();
        return;
      }}

      const positions = new Float32Array(eligible.length * 6);
      const colors = new Float32Array(eligible.length * 6);

      for (let i = 0; i < eligible.length; i++) {{
        const e = eligible[i];
        const u = e[0], v = e[1], cid = e[2], w = e[3];
        const posU = conceptMeshes[u].position;
        const posV = conceptMeshes[v].position;

        const base = i * 6;
        positions[base] = posU.x;
        positions[base + 1] = posU.y;
        positions[base + 2] = posU.z;
        positions[base + 3] = posV.x;
        positions[base + 4] = posV.y;
        positions[base + 5] = posV.z;

        const cMeta = communityMap[cid];
        const col = new THREE.Color(cMeta ? cMeta.color : '#00f0ff');
        const boost = Math.min(1.0, 0.55 + 0.18 * Math.log2(w + 1));
        colors[base] = col.r * boost;
        colors[base + 1] = col.g * boost;
        colors[base + 2] = col.b * boost;
        colors[base + 3] = col.r * boost;
        colors[base + 4] = col.g * boost;
        colors[base + 5] = col.b * boost;

        activeRenderedEdgePairs.push([u, v]);
      }}

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      intraEdgeMaterial.opacity = edgeOpacity;
      intraEdgeSegments = new THREE.LineSegments(geo, intraEdgeMaterial);
      intraEdgeGroup.add(intraEdgeSegments);

      rebuildEgoEdgeBuffer();
    }}

    function rebuildEgoEdgeBuffer() {{
      while (egoEdgeGroup.children.length > 0) {{
        const prev = egoEdgeGroup.children[0];
        if (prev.geometry) prev.geometry.dispose();
        egoEdgeGroup.remove(prev);
      }}
      egoEdgeSegments = null;
      activeEgoPairs = [];

      const focusId = hoveredConceptId !== null ? hoveredConceptId : selectedConceptId;
      if (!showGraphEdges || focusId === null || focusId === undefined) return;

      const neighbors = adjacencyByNode.get(focusId) || [];
      const validPairs = [];
      for (let i = 0; i < neighbors.length; i++) {{
        const nb = neighbors[i];
        if (!visibleCommunityIds.has(nb.cid)) continue;
        if (conceptMeshes[focusId] && conceptMeshes[nb.neighborId]) {{
          validPairs.push([focusId, nb.neighborId]);
        }}
      }}
      if (validPairs.length === 0) return;

      const positions = new Float32Array(validPairs.length * 6);
      for (let i = 0; i < validPairs.length; i++) {{
        const [u, v] = validPairs[i];
        const pU = conceptMeshes[u].position;
        const pV = conceptMeshes[v].position;
        const base = i * 6;
        positions[base] = pU.x;
        positions[base + 1] = pU.y;
        positions[base + 2] = pU.z;
        positions[base + 3] = pV.x;
        positions[base + 4] = pV.y;
        positions[base + 5] = pV.z;
      }}
      activeEgoPairs = validPairs;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      egoEdgeSegments = new THREE.LineSegments(geo, egoEdgeMaterial);
      egoEdgeGroup.add(egoEdgeSegments);
    }}

    function syncEdgePositionsFromMeshes() {{
      if (intraEdgeSegments && activeRenderedEdgePairs.length > 0) {{
        const posArr = intraEdgeSegments.geometry.attributes.position.array;
        for (let i = 0; i < activeRenderedEdgePairs.length; i++) {{
          const [u, v] = activeRenderedEdgePairs[i];
          const pU = conceptMeshes[u].position;
          const pV = conceptMeshes[v].position;
          const base = i * 6;
          posArr[base] = pU.x;
          posArr[base + 1] = pU.y;
          posArr[base + 2] = pU.z;
          posArr[base + 3] = pV.x;
          posArr[base + 4] = pV.y;
          posArr[base + 5] = pV.z;
        }}
        intraEdgeSegments.geometry.attributes.position.needsUpdate = true;
      }}
      if (egoEdgeSegments && activeEgoPairs.length > 0) {{
        const egoArr = egoEdgeSegments.geometry.attributes.position.array;
        for (let i = 0; i < activeEgoPairs.length; i++) {{
          const [u, v] = activeEgoPairs[i];
          const pU = conceptMeshes[u].position;
          const pV = conceptMeshes[v].position;
          const base = i * 6;
          egoArr[base] = pU.x;
          egoArr[base + 1] = pU.y;
          egoArr[base + 2] = pU.z;
          egoArr[base + 3] = pV.x;
          egoArr[base + 4] = pV.y;
          egoArr[base + 5] = pV.z;
        }}
        egoEdgeSegments.geometry.attributes.position.needsUpdate = true;
      }}
    }}

    // =========================================================================
    // DUAL-ENGINE ANIMATED INTERPOLATION (UMAP 3D <-> PCA 3D)
    // =========================================================================
    let isTransitioning = false;
    let transitionStartTime = 0;
    const transitionDuration = 1200;

    function switchEngine(newEngine) {{
      if (newEngine === currentEngine || isTransitioning) return;
      currentEngine = newEngine;
      isTransitioning = true;
      transitionStartTime = performance.now();

      document.getElementById('btn-engine-umap').classList.toggle('active', currentEngine === 'umap');
      document.getElementById('btn-engine-pca').classList.toggle('active', currentEngine === 'pca');

      centroidMeshes.forEach(m => {{
        m.userData.start_pos = m.position.clone();
        m.userData.target_pos = currentEngine === 'umap' ? m.userData.umap_pos : m.userData.pca_pos;
      }});
      conceptMeshes.forEach(m => {{
        m.userData.start_pos = m.position.clone();
        m.userData.target_pos = currentEngine === 'umap' ? m.userData.umap_pos : m.userData.pca_pos;
      }});
      hullMeshes.forEach(m => {{
        m.userData.start_pos = m.position.clone();
        m.userData.target_pos = currentEngine === 'umap' ? m.userData.umap_pos : m.userData.pca_pos;
        m.userData.start_rad = m.scale.x;
        m.userData.target_rad = currentEngine === 'umap' ? m.userData.radius_umap : m.userData.radius_pca;
      }});
    }}

    function updateTransition(timeNow) {{
      if (!isTransitioning) return;
      const elapsed = timeNow - transitionStartTime;
      const progress = Math.min(1.0, elapsed / transitionDuration);
      const ease = progress < 0.5 ? 4 * progress * progress * progress : 1 - Math.pow(-2 * progress + 2, 3) / 2;

      centroidMeshes.forEach(m => m.position.lerpVectors(m.userData.start_pos, m.userData.target_pos, ease));
      conceptMeshes.forEach(m => m.position.lerpVectors(m.userData.start_pos, m.userData.target_pos, ease));
      hullMeshes.forEach(m => {{
        m.position.lerpVectors(m.userData.start_pos, m.userData.target_pos, ease);
        m.scale.setScalar(THREE.MathUtils.lerp(m.userData.start_rad, m.userData.target_rad, ease));
      }});

      if (showGraphEdges) {{
        syncEdgePositionsFromMeshes();
      }}

      if (progress >= 1.0) {{
        isTransitioning = false;
        rebuildHighways(currentEngine);
        rebuildRefugees(currentEngine);
        updateVisibility();
      }}
    }}

    document.getElementById('btn-engine-umap').addEventListener('click', () => switchEngine('umap'));
    document.getElementById('btn-engine-pca').addEventListener('click', () => switchEngine('pca'));

    // =========================================================================
    // GRAPH EDGE OVERLAY UI HANDLERS
    // =========================================================================
    const edgeToggleBtn = document.getElementById('btn-toggle-graph-edges');
    const edgeToggleLabel = document.getElementById('edge-toggle-label');
    const edgeSubcontrols = document.getElementById('edge-subcontrols');
    const edgeScopeSelect = document.getElementById('edge-scope-select');
    const edgeOpacitySlider = document.getElementById('edge-opacity-slider');

    function syncEdgeControlsUI() {{
      edgeToggleBtn.classList.toggle('active', showGraphEdges);
      edgeToggleLabel.innerText = `Graph Edges: ${{showGraphEdges ? 'ON' : 'OFF'}}`;
      edgeSubcontrols.classList.toggle('visible', showGraphEdges);
      edgeScopeSelect.value = edgeScopeMode;
    }}

    function setGraphEdgesEnabled(enabled) {{
      showGraphEdges = Boolean(enabled);
      syncEdgeControlsUI();
      rebuildIntraEdgeBuffer();
    }}

    edgeToggleBtn.addEventListener('click', () => setGraphEdgesEnabled(!showGraphEdges));
    edgeScopeSelect.addEventListener('change', (e) => {{
      edgeScopeMode = e.target.value;
      rebuildIntraEdgeBuffer();
    }});
    edgeOpacitySlider.addEventListener('input', (e) => {{
      edgeOpacity = Math.max(0.05, Math.min(0.95, parseInt(e.target.value, 10) / 100));
      intraEdgeMaterial.opacity = edgeOpacity;
    }});

    window.addEventListener('keydown', (e) => {{
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA')) return;
      if (e.key === 'e' || e.key === 'E') {{
        setGraphEdgesEnabled(!showGraphEdges);
      }}
    }});

    syncEdgeControlsUI();

    // =========================================================================
    // RAYCASTER, HOVER EGO-HIGHLIGHT & INSPECTOR
    // =========================================================================
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2(-999, -999);
    const tooltip = document.getElementById('hover-tooltip');
    const ttTitle = document.getElementById('tt-title');
    const ttSub = document.getElementById('tt-sub');
    let hoveredMesh = null;

    window.addEventListener('mousemove', (e) => {{
      mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
      mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
      tooltip.style.left = (e.clientX + 14) + 'px';
      tooltip.style.top = (e.clientY + 14) + 'px';
    }});

    function checkRaycast() {{
      if (isTransitioning) return;
      raycaster.setFromCamera(mouse, camera);

      const activeObjects = [];
      if (currentFilterMode !== 'hulls') {{
        centroidMeshes.forEach(m => {{ if (m.visible) activeObjects.push(m); }});
        conceptMeshes.forEach(m => {{ if (m.visible) activeObjects.push(m); }});
      }}

      const intersects = raycaster.intersectObjects(activeObjects, false);
      if (intersects.length > 0) {{
        const target = intersects[0].object;
        if (hoveredMesh !== target) {{
          resetHover(false);
          hoveredMesh = target;
          target.scale.multiplyScalar(1.4);
          document.body.style.cursor = 'pointer';
          tooltip.style.display = 'block';

          if (target.userData.type === 'centroid') {{
            hoveredConceptId = null;
            ttTitle.innerText = `🪐 ${{target.userData.label}}`;
            ttSub.innerText = `${{target.userData.theme}} (${{target.userData.total_concepts}} nodes, ${{target.userData.intra_edges_count}} intra-edges)`;
          }} else {{
            hoveredConceptId = target.userData.id;
            ttTitle.innerText = target.userData.entity;
            ttSub.innerText = `${{target.userData.tier}} • ${{target.userData.intra_degree || 0}} intra-edges`;
          }}
          if (showGraphEdges) rebuildEgoEdgeBuffer();
        }}
      }} else if (hoveredMesh) {{
        resetHover(true);
      }}
    }}

    function resetHover(rebuildEgo) {{
      if (hoveredMesh) {{
        hoveredMesh.scale.divideScalar(1.4);
        hoveredMesh = null;
        hoveredConceptId = null;
        document.body.style.cursor = 'default';
        tooltip.style.display = 'none';
        if (rebuildEgo && showGraphEdges) rebuildEgoEdgeBuffer();
      }}
    }}

    window.addEventListener('click', (e) => {{
      if (e.target.closest('header') || e.target.closest('aside') || e.target.closest('footer')) return;
      raycaster.setFromCamera(mouse, camera);
      const activeObjects = [];
      centroidMeshes.forEach(m => {{ if (m.visible) activeObjects.push(m); }});
      conceptMeshes.forEach(m => {{ if (m.visible) activeObjects.push(m); }});
      const intersects = raycaster.intersectObjects(activeObjects, false);
      if (intersects.length > 0) {{
        selectEntity(intersects[0].object.userData);
      }}
    }});

    function focusConceptById(conceptId) {{
      const mesh = conceptMeshes[conceptId];
      if (!mesh) return;
      if (!visibleCommunityIds.has(mesh.userData.community_id)) {{
        visibleCommunityIds.add(mesh.userData.community_id);
        updateVisibility();
      }}
      selectEntity(mesh.userData);
      const targetPos = mesh.position.clone();
      const camOffset = new THREE.Vector3(targetPos.x, targetPos.y + 10, targetPos.z + 26);
      const startCam = camera.position.clone();
      const startTgt = controls.target.clone();
      const startTime = performance.now();
      function animStep(t) {{
        const p = Math.min(1.0, (t - startTime) / 900);
        const ease = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
        camera.position.lerpVectors(startCam, camOffset, ease);
        controls.target.lerpVectors(startTgt, targetPos, ease);
        if (p < 1.0) requestAnimationFrame(animStep);
      }}
      requestAnimationFrame(animStep);
    }}

    function selectEntity(data) {{
      const nameEl = document.getElementById('inspector-name');
      const tierEl = document.getElementById('inspector-tier');
      const commEl = document.getElementById('inspector-community');
      const mComp = document.getElementById('m-composite');
      const mProto = document.getElementById('m-proto');
      const mIntra = document.getElementById('m-intradeg');
      const mFid = document.getElementById('m-fid');
      const quoteEl = document.getElementById('inspector-quote');
      const refAlert = document.getElementById('refugee-alert-box');
      const refDesc = document.getElementById('refugee-alert-desc');
      const nbCountEl = document.getElementById('neighbors-count');
      const nbListEl = document.getElementById('inspector-neighbors');

      if (data.type === 'centroid') {{
        selectedConceptId = null;
        nameEl.innerText = `🪐 ${{data.label}}`;
        tierEl.innerText = 'COMMUNITY CORE';
        tierEl.className = 'node-tier-badge tier-nucleus';
        commEl.innerText = data.theme;
        mComp.innerText = `${{data.total_concepts}} Nodes`;
        mProto.innerText = 'Centroid';
        mIntra.innerText = `${{data.intra_edges_count || 0}} Edges`;
        mFid.innerText = '--';
        quoteEl.innerText = `Fréchet Mean semantic center of mass for ${{data.label}}. Exemplar nucleus concepts: ${{data.exemplar_concepts ? data.exemplar_concepts.join(', ') : 'N/A'}}.`;
        refAlert.style.display = 'none';
        nbCountEl.innerText = `${{data.intra_edges_count || 0}} cluster edges`;
        nbListEl.innerHTML = `<span style="font-size:11px; color:var(--text-muted);">Toggle <b>Graph Edges: ON</b> (or press <b>E</b>) to view all ${{data.intra_edges_count || 0}} intra-community connections inside ${{data.label}}.</span>`;
      }} else {{
        selectedConceptId = data.id;
        nameEl.innerText = data.entity;
        tierEl.innerText = data.tier;
        tierEl.className = `node-tier-badge ${{data.tier_key === 'tier_1_nucleus' ? 'tier-nucleus' : (data.tier_key === 'tier_2_mechanics' ? 'tier-mechanics' : 'tier-modifiers')}}`;
        commEl.innerText = data.community_label;
        mComp.innerText = (data.composite_score || 0).toFixed(4);
        mProto.innerText = (data.prototypicality || 0).toFixed(4);
        mIntra.innerText = String(data.intra_degree ?? 0);
        mFid.innerText = (data.fidelity || 0).toFixed(4);
        quoteEl.innerText = data.exemplar_quote ? `"${{data.exemplar_quote}}"` : 'No source quote context associated.';

        if (data.is_refugee) {{
          refAlert.style.display = 'flex';
          refDesc.innerText = `Attracted to Community #${{data.refugee_target_id}} (Pull Delta: +${{data.refugee_delta}})`;
        }} else {{
          refAlert.style.display = 'none';
        }}

        const neighbors = (adjacencyByNode.get(data.id) || []).slice().sort((a, b) => b.weight - a.weight);
        nbCountEl.innerText = `${{neighbors.length}} edge${{neighbors.length === 1 ? '' : 's'}}`;
        if (neighbors.length === 0) {{
          nbListEl.innerHTML = `<span style="font-size:11px; color:var(--text-muted); font-style:italic;">No intra-community edges recorded for this node.</span>`;
        }} else {{
          nbListEl.innerHTML = '';
          neighbors.slice(0, 30).forEach(nb => {{
            const nbConcept = GALAXY_DATA.concepts[nb.neighborId];
            if (!nbConcept) return;
            const row = document.createElement('div');
            row.className = 'neighbor-row';
            const arrow = nb.dir === 'out' ? '→' : '←';
            row.innerHTML = `
              <div style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">
                <span style="color:#e2e8f0; font-weight:600;">${{nbConcept.entity}}</span>
                <div class="neighbor-pred">${{arrow}} ${{nb.pred}}</div>
              </div>
              <span style="font-family:'JetBrains Mono',monospace; font-size:10px; color:var(--accent-emerald); flex-shrink:0;">&times;${{nb.weight}}</span>
            `;
            row.addEventListener('click', () => focusConceptById(nb.neighborId));
            nbListEl.appendChild(row);
          }});
        }}
      }}

      if (showGraphEdges) rebuildEgoEdgeBuffer();

      // Cluster Original Extracted Themes
      const themesEl = document.getElementById('inspector-themes');
      const themesCountEl = document.getElementById('themes-total-count');
      const targetCid = (data.community_id !== undefined && data.community_id !== null) ? data.community_id : selectedCommunityId;
      const cMeta = (targetCid !== null && targetCid !== undefined) ? communityMap[targetCid] : null;

      if (cMeta && cMeta.top_themes && cMeta.top_themes.length > 0) {{
        themesCountEl.innerText = `${{cMeta.total_triplets || 0}} Triplets`;
        const clusterColor = cMeta.color || 'var(--accent-cyan)';
        themesEl.innerHTML = cMeta.top_themes.map(th => `
          <div class="theme-item" title="${{th.theme}}: ${{th.count}} triplets (${{th.percentage}}%)">
            <div class="theme-item-header">
              <span class="theme-name">${{th.theme}}</span>
              <span class="theme-stat">${{th.count}} <span style="color:var(--text-muted); font-weight:400; font-size:9px;">(${{th.percentage}}%)</span></span>
            </div>
            <div class="theme-bar-bg">
              <div class="theme-bar-fill" style="width: ${{Math.min(100, th.percentage)}}%; background: ${{clusterColor}};"></div>
            </div>
          </div>
        `).join('');
      }} else {{
        themesCountEl.innerText = '--';
        themesEl.innerHTML = `<span style="font-size:11px; color:var(--text-muted); font-style:italic;">No extracted themes available for this cluster.</span>`;
      }}
    }}

    // =========================================================================
    // COMMUNITY SIDEBAR, VISIBILITY & PARTITION SWITCHING
    // =========================================================================
    function populateCommunityList() {{
      const commListEl = document.getElementById('community-list');
      commListEl.innerHTML = '';
      visibleCommunityIds = new Set(activeData.communities.map(c => c.community_id));

      activeData.communities.forEach(c => {{
        const item = document.createElement('div');
        item.className = 'comm-item';
        item.dataset.cid = c.community_id;
        item.innerHTML = `
          <div class="comm-item-top">
            <span class="comm-title">
              <span class="color-dot" style="background:${{c.color}};"></span>
              ${{c.label}}
            </span>
            <div class="comm-item-actions">
              <span class="comm-count" title="${{c.total_concepts}} nodes, ${{c.intra_edges_count || 0}} intra-community edges">${{c.total_concepts}}n &bull; ${{c.intra_edges_count || 0}}e</span>
              <button class="comm-btn-icon comm-solo-btn" title="Solo / Isolate only this community" data-cid="${{c.community_id}}">🎯</button>
              <button class="comm-btn-icon comm-eye-btn" title="Toggle visibility of this community" data-cid="${{c.community_id}}">👁️</button>
            </div>
          </div>
          <div class="comm-theme">${{c.headline_theme}}</div>
        `;

        item.querySelector('.comm-eye-btn').addEventListener('click', (e) => {{
          e.stopPropagation();
          if (visibleCommunityIds.has(c.community_id)) visibleCommunityIds.delete(c.community_id);
          else visibleCommunityIds.add(c.community_id);
          updateVisibility();
        }});

        item.querySelector('.comm-solo-btn').addEventListener('click', (e) => {{
          e.stopPropagation();
          visibleCommunityIds.clear();
          visibleCommunityIds.add(c.community_id);
          flyToCommunity(c.community_id);
          updateVisibility();
        }});

        item.addEventListener('click', (e) => {{
          if (e.shiftKey || e.ctrlKey || e.metaKey) {{
            if (visibleCommunityIds.has(c.community_id)) visibleCommunityIds.delete(c.community_id);
            else visibleCommunityIds.add(c.community_id);
          }} else {{
            visibleCommunityIds.add(c.community_id);
            flyToCommunity(c.community_id);
          }}
          updateVisibility();
        }});

        commListEl.appendChild(item);
      }});
    }}
    populateCommunityList();

    document.getElementById('btn-show-all-comms').addEventListener('click', () => {{
      activeData.communities.forEach(c => visibleCommunityIds.add(c.community_id));
      updateVisibility();
    }});
    document.getElementById('btn-hide-all-comms').addEventListener('click', () => {{
      visibleCommunityIds.clear();
      updateVisibility();
    }});
    document.getElementById('btn-invert-comms').addEventListener('click', () => {{
      activeData.communities.forEach(c => {{
        if (visibleCommunityIds.has(c.community_id)) visibleCommunityIds.delete(c.community_id);
        else visibleCommunityIds.add(c.community_id);
      }});
      updateVisibility();
    }});

    function flyToCommunity(cid) {{
      const targetCentroid = centroidMeshes.find(m => m.userData.community_id === cid);
      if (!targetCentroid) return;
      selectedCommunityId = cid;
      document.querySelectorAll('.comm-item').forEach(el => {{
        el.classList.toggle('active', parseInt(el.dataset.cid, 10) === cid);
      }});
      selectEntity(targetCentroid.userData);

      const targetPos = targetCentroid.position.clone();
      const cameraOffset = new THREE.Vector3(targetPos.x, targetPos.y + 18, targetPos.z + 42);
      const startCam = camera.position.clone();
      const startTarget = controls.target.clone();
      const startTime = performance.now();

      function stepCam(t) {{
        const p = Math.min(1.0, (t - startTime) / 1300);
        const ease = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
        camera.position.lerpVectors(startCam, cameraOffset, ease);
        controls.target.lerpVectors(startTarget, targetPos, ease);
        if (p < 1.0) requestAnimationFrame(stepCam);
      }}
      requestAnimationFrame(stepCam);
    }}

    document.querySelectorAll('.mode-pill').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('.mode-pill').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentFilterMode = btn.dataset.mode;
        updateVisibility();
      }});
    }});

    function updateVisibility() {{
      const mode = currentFilterMode;
      const filterInputEl = document.getElementById('filter-input');
      const q = filterInputEl ? filterInputEl.value.toLowerCase().trim() : '';

      conceptMeshes.forEach(mesh => {{
        const cid = mesh.userData.community_id;
        if (!visibleCommunityIds.has(cid)) {{
          mesh.visible = false;
          return;
        }}
        if (q) {{
          const match = mesh.userData.entity.toLowerCase().includes(q) ||
                        mesh.userData.community_label.toLowerCase().includes(q);
          if (!match) {{
            mesh.visible = false;
            return;
          }}
        }}
        if (mode === 'all' || mode === 'hulls') mesh.visible = true;
        else if (mode === 'centroids') mesh.visible = false;
        else if (mode === 'refugees') mesh.visible = Boolean(mesh.userData.is_refugee);
        else if (mode === 'tier1') mesh.visible = (mesh.userData.tier_key === 'tier_1_nucleus');
      }});

      centroidMeshes.forEach(mesh => {{
        const isCommVis = visibleCommunityIds.has(mesh.userData.community_id);
        mesh.visible = isCommVis && (mode === 'all' || mode === 'centroids' || mode === 'tier1');
      }});

      hullMeshes.forEach(mesh => {{
        const isCommVis = visibleCommunityIds.has(mesh.userData.community_id);
        mesh.visible = isCommVis && (mode === 'all' || mode === 'hulls');
      }});

      highwayLines.forEach(line => {{
        const bothVis = visibleCommunityIds.has(line.userData.source) && visibleCommunityIds.has(line.userData.target);
        line.visible = bothVis && (mode === 'all' || mode === 'centroids');
      }});

      refugeeLines.forEach(line => {{
        const anyVis = visibleCommunityIds.has(line.userData.source_community) || visibleCommunityIds.has(line.userData.target_community);
        line.visible = anyVis && (mode === 'all' || mode === 'refugees');
      }});

      document.querySelectorAll('.comm-item').forEach(el => {{
        const cid = parseInt(el.dataset.cid, 10);
        const isVis = visibleCommunityIds.has(cid);
        el.classList.toggle('comm-hidden', !isVis);
        const eyeBtn = el.querySelector('.comm-eye-btn');
        if (eyeBtn) {{
          eyeBtn.innerHTML = isVis ? '👁️' : '🚫';
          eyeBtn.classList.toggle('off', !isVis);
        }}
      }});

      document.getElementById('visible-comm-counter').innerText =
        `${{visibleCommunityIds.size}} / ${{activeData.communities.length}} Visible`;

      rebuildIntraEdgeBuffer();
    }}

    document.getElementById('filter-input').addEventListener('input', () => updateVisibility());

    document.getElementById('btn-reset-cam').addEventListener('click', () => {{
      camera.position.set(0, 45, 175);
      controls.target.set(0, 0, 0);
      selectedCommunityId = null;
      document.querySelectorAll('.comm-item').forEach(el => el.classList.remove('active'));
      activeData.communities.forEach(c => visibleCommunityIds.add(c.community_id));
      updateVisibility();
    }});

    document.getElementById('btn-top-view').addEventListener('click', () => {{
      camera.position.set(0, 220, 0);
      controls.target.set(0, 0, 0);
    }});

    const autoBtn = document.getElementById('btn-auto-rotate');
    autoBtn.addEventListener('click', () => {{
      autoRotate = !autoRotate;
      controls.autoRotate = autoRotate;
      autoBtn.innerText = `Orbit: ${{autoRotate ? 'ON' : 'OFF'}}`;
    }});

    function togglePartitionMode() {{
      if (!hasBaseline) return;
      isAgglomerated = !isAgglomerated;
      activeData = isAgglomerated ? (GALAXY_DATA.agglom || GALAXY_DATA) : GALAXY_DATA.baseline;

      const badgeEl = document.getElementById('partition-badge');
      const btnText = document.getElementById('partition-toggle-text');
      if (isAgglomerated) {{
        badgeEl.innerText = 'Agglomerated Clusters (Macro)';
        badgeEl.classList.remove('baseline');
        btnText.innerText = 'Switch to Baseline Communities';
      }} else {{
        badgeEl.innerText = 'Baseline Communities (Granular)';
        badgeEl.classList.add('baseline');
        btnText.innerText = 'Switch to Agglomerated Clusters';
      }}

      const metaObj = activeData.meta || {{}};
      document.getElementById('stat-total-comms').innerText = metaObj.total_communities ?? activeData.communities.length;
      document.getElementById('stat-total-intra-edges').innerText = metaObj.total_intra_edges ?? (activeData.intra_edges || []).length;
      document.getElementById('stat-total-highways').innerText = metaObj.total_highways ?? activeData.highways.length;
      document.getElementById('stat-total-refugees').innerText = metaObj.total_refugees ?? activeData.refugees.length;

      rebuildCommunityMap();
      rebuildAdjacencyIndex();
      updateConceptPartitions();
      rebuildCentroids(currentEngine);
      rebuildHulls(currentEngine);
      rebuildHighways(currentEngine);
      rebuildRefugees(currentEngine);
      populateCommunityList();

      selectedCommunityId = null;
      if (conceptMeshes.length > 0) selectEntity(conceptMeshes[0].userData);
      updateVisibility();
    }}

    const toggleBtnEl = document.getElementById('btn-toggle-partition');
    if (hasBaseline) {{
      toggleBtnEl.style.display = 'inline-flex';
      toggleBtnEl.addEventListener('click', togglePartitionMode);
    }}

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    if (conceptMeshes.length > 0) {{
      selectEntity(conceptMeshes[0].userData);
    }}
    updateVisibility();

    function animate(timeNow) {{
      requestAnimationFrame(animate);
      updateTransition(timeNow);
      checkRaycast();
      controls.update();
      starPoints.rotation.y += 0.00015;
      renderer.render(scene, camera);
    }}
    requestAnimationFrame(animate);
  </script>
</body>
</html>
"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_template)

        print(f"   -> [3D Galaxy Overlay] Successfully generated 3D Galaxy + Graph Overlay: {output_path}")
        return output_path


if __name__ == "__main__":
    vis = Galaxy3DNetworkOverlayVisualizer()
    out = vis.generate_3d_galaxy_network_overlay()
    print(f"✅ Generated 3D Galaxy + Graph Overlay HTML at: {out}")

