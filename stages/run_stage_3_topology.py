import argparse
import csv
import json
import os
from pathlib import Path
import sys

# Ensure repository root is importable when executed from `stages/` or root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.topology.tabular_exporter import TopologyTabularExporter


def run_tabular_export(base_dir: Path, top_hubs: int | None = None) -> None:
    """Fast regeneration of tabular CSV reports directly from existing Stage 3 JSON diagnostics."""
    if not base_dir.exists():
        print(f"CRITICAL ERROR: Directory '{base_dir}' does not exist.")
        sys.exit(1)

    print(f"=== SemanticPrism: Generating Stage 3 Tabular Reports ({base_dir}) ===")
    config = {}
    if top_hubs is not None:
        config["top_n_hubs_export"] = top_hubs

    exporter = TopologyTabularExporter(config=config)
    exported = exporter.export_all_from_artifacts(base_dir)

    if not exported:
        print("WARNING: No tabular files were generated. Ensure Stage 3 JSON diagnostics exist.")
        sys.exit(1)

    print("\n✅ Successfully Generated Tabular CSV Artifacts:")
    for p in exported:
        rel_path = p.relative_to(Path.cwd()) if p.is_relative_to(Path.cwd()) else p
        size_kb = p.stat().st_size / 1024.0
        with open(p, "r", newline="", encoding="utf-8") as f:
            line_count = max(0, sum(1 for _ in csv.reader(f)) - 1)  # exclude header
        print(f"   • {rel_path} ({line_count} rows, {size_kb:.1f} KB)")

    print("\n=== Tabular Export Complete ===")


def run_resolver_only(base_dir: Path, config: dict) -> None:
    """Fast recomputation of TargetResolver community architectural tiers directly from existing partitions."""
    from src.topology.resolver import TargetResolver
    comm_partitions_path = base_dir / "03_results" / "topology_partitions.json"
    refined_path = Path("outputs/02_refinement/refined_triplets.json")
    if not comm_partitions_path.exists():
        print(f"CRITICAL ERROR: '{comm_partitions_path}' not found. Please run Stage 3 first.")
        sys.exit(1)
    if not refined_path.exists():
        print(f"CRITICAL ERROR: '{refined_path}' not found.")
        sys.exit(1)

    print(f"=== SemanticPrism: Running Fast TargetResolver Tier Update ({base_dir}) ===")
    with open(comm_partitions_path, "r", encoding="utf-8") as f:
        topology = json.load(f)
    with open(refined_path, "r", encoding="utf-8") as f:
        refined_triplets = json.load(f)

    out_dir = base_dir / "03_results"
    TargetResolver.export_resolved_targets_json(
        topology=topology,
        path_type="community",
        refined_triplets=refined_triplets,
        config=config,
        output_dir=out_dir
    )

    # Rebuild the tier-aware Stage 4 payload gallery from the same inputs
    import networkx as nx
    from src.topology.schemas import TopologyResult
    from src.topology.visualizer import TopologyVisualizer

    dg = nx.DiGraph()
    normalized_triplets = []
    for t in refined_triplets:
        subj, obj = t.get("subject"), t.get("object")
        if not subj or not obj:
            continue
        s_norm, o_norm = str(subj).lower().strip(), str(obj).lower().strip()
        t_norm = dict(t)
        t_norm["subject"], t_norm["object"] = s_norm, o_norm
        normalized_triplets.append(t_norm)
        dg.add_edge(s_norm, o_norm)

    result = TopologyResult(**topology)
    baseline_result = None
    baseline_path = out_dir / "topology_partitions_baseline.json"
    if baseline_path.exists():
        try:
            with open(baseline_path, "r", encoding="utf-8") as f:
                baseline_result = TopologyResult(**json.load(f))
        except Exception:
            pass

    vis_dir = base_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    TopologyVisualizer(config=config)._generate_llm_payload_gallery(
        dg, result, normalized_triplets, vis_dir, "Path 1: Community Workflow Path", "community",
        baseline_result=baseline_result
    )
    print(f"   [OK] Tier-Aware Payload Gallery Saved: {vis_dir / 'stage_04_llm_payload_gallery.html'}")
    print("✅ TargetResolver Fast Update Complete.")


def main():
    if Path.cwd().resolve() == Path(__file__).resolve().parent:
        os.chdir(REPO_ROOT)
    parser = argparse.ArgumentParser(
        description="SemanticPrism Stage 3: Topology Pipeline (Core-Separation & Community Architecture)"
    )
    parser.add_argument(
        "--tabular-only",
        action="store_true",
        help="Fast regeneration of tabular CSV reports from existing Stage 3 diagnostic artifacts (< 0.5s)",
    )
    parser.add_argument(
        "--resolver-only",
        action="store_true",
        help="Fast recomputation of TargetResolver community architectural tiers from existing partitions (< 2s)",
    )
    parser.add_argument(
        "--dispersion-only",
        action="store_true",
        help="Fast generation of Fréchet centroid & semantic dispersion multi-panel dashboard (< 1s)",
    )
    parser.add_argument(
        "--galaxy-3d",
        action="store_true",
        help="Fast generation of interactive 3D WebGL (Three.js) galaxy cluster visualization (and network overlay)",
    )
    parser.add_argument(
        "--galaxy-3d-overlay",
        action="store_true",
        help="Fast generation of standalone 3D Galaxy + Isolated Community Graph Overlay HTML (edges OFF by default)",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default="outputs/03_topology",
        help="Path to Stage 3 topology outputs directory (default: outputs/03_topology)",
    )
    parser.add_argument(
        "--top-hubs",
        type=int,
        default=None,
        help="Limit number of Top N Hubs exported in CSV (default: all qualified hubs)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify Stage 3 TopologyPipeline configuration and input setup without executing or overwriting outputs",
    )
    args = parser.parse_args()

    if args.tabular_only:
        run_tabular_export(Path(args.dir), args.top_hubs)
        return

    from src.config import settings

    if args.resolver_only:
        run_resolver_only(Path(args.dir), settings)
        return

    if args.dispersion_only:
        from src.topology.embedding import ClusterEmbeddingVisualizer
        print("=== SemanticPrism: Generating Cluster Centroid Dispersion Dashboard ===")
        out_f = ClusterEmbeddingVisualizer(config=settings).generate_centroid_dispersion_dashboard()
        print(f"✅ Dashboard generated: {out_f}")
        return

    if args.galaxy_3d_overlay:
        from src.topology.embedding import ClusterEmbeddingVisualizer
        print("=== SemanticPrism: Generating 3D Galaxy + Isolated Community Graph Overlay ===")
        out_ov = ClusterEmbeddingVisualizer(config=settings).generate_3d_galaxy_network_overlay(
            base_dir=Path(args.dir)
        )
        print(f"✅ 3D Galaxy + Graph Overlay generated: {out_ov}")
        return

    if args.galaxy_3d:
        from src.topology.embedding import ClusterEmbeddingVisualizer
        print("=== SemanticPrism: Generating 3D Galaxy Cluster & Embedding Dashboard ===")
        vis_engine = ClusterEmbeddingVisualizer(config=settings)
        out_3d = vis_engine.generate_3d_galaxy_dashboard(base_dir=Path(args.dir))
        print(f"✅ 3D Galaxy Visualization generated: {out_3d}")
        out_ov = vis_engine.generate_3d_galaxy_network_overlay(base_dir=Path(args.dir))
        print(f"✅ 3D Galaxy + Graph Overlay generated: {out_ov}")
        return

    # Lazy-load heavy pipeline dependencies for full run
    from src.config import settings
    from src.topology.graph_builder import TopologyPipeline

    print("=== SemanticPrism Stage 3: Topology Pipeline (Core-Separation & Community Architecture) ===")
    
    input_path = Path("outputs/02_refinement/refined_triplets.json")
    if not input_path.exists():
        if args.dry_run:
            _ = TopologyPipeline(config=settings)
            print(
                f"   -> [Dry Run] Stage 2 output '{input_path}' not yet generated; "
                "verified TopologyPipeline configuration in dry-run mode."
            )
            print("=== Stage 3 Topology (Dry Run) Completed Successfully ===")
            return
        print(f"CRITICAL ERROR: Required input file '{input_path}' not found.")
        print("Please run Stage 2 first ('python3 stages/run_stage_2_refinement.py' or 'python3 run_pipeline.py').")
        sys.exit(1)
        
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            refined_triplets = json.load(f)
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load refined triplets: {e}")
        sys.exit(1)

    pipeline = TopologyPipeline(config=settings)
    if args.dry_run:
        print(
            f"   -> [Dry Run] Loaded {len(refined_triplets)} refined triplet(s) and verified TopologyPipeline setup."
        )
        print("=== Stage 3 Topology (Dry Run) Completed Successfully ===")
        return
    
    try:
        pipeline.execute(refined_triplets)
            
        # Verify outputs across all 3 stages
        s1_diag = Path("outputs/03_topology/01_raw_graph_evaluation/raw_graph_diagnostics.json")
        s1_hubs = Path("outputs/03_topology/01_raw_graph_evaluation/global_hubs_registry.json")
        s2_diag = Path("outputs/03_topology/02_core_separation/core_graph_diagnostics.json")
        s2_impact = Path("outputs/03_topology/02_core_separation/separation_impact_report.json")
        s3_comm = Path("outputs/03_topology/03_results/community_path_diagnostics.json")
        comm_out = Path("outputs/03_topology/03_results/topology_partitions.json")
        comm_targets = Path("outputs/03_topology/03_results/resolved_community_targets.json")
        
        print("\n--- Output Artifacts Verification ---")
        if s1_diag.exists() and s1_hubs.exists():
            print("   [OK] Stage 3.1 Raw Graph Evaluation & Hub Registry Saved (01_raw_graph_evaluation/)")
        if s2_diag.exists() and s2_impact.exists():
            print("   [OK] Stage 3.2 Core Separation & Impact Report Saved (02_core_separation/)")
        if s3_comm.exists():
            print("   [OK] Stage 3.3 Community Diagnostics & Highways Saved (03_results/)")
        if comm_out.exists():
            print(f"   [OK] Community Canonical Partitions: {comm_out}")
        if comm_targets.exists():
            print(f"   [OK] Community Resolved Targets: {comm_targets}")

        vis_dir = Path("outputs/03_topology/visuals")
        v1 = vis_dir / "complete_topology_graph.html"
        v2 = vis_dir / "reduced_core_graph.html"
        v2_hub = vis_dir / "hub_backbone_network.html"
        v3_comm = vis_dir / "isolated_communities_only.html"
        v3_disp = vis_dir / "cluster_semantic_dispersion_map.html"
        v3_galaxy = vis_dir / "cluster_3d_galaxy_visualization.html"
        v3_galaxy_ov = vis_dir / "cluster_3d_galaxy_network_overlay.html"

        print(f"\n--- Visuals Verification ({vis_dir}) ---")
        if v1.exists():
            print(f"   [OK] Stage 3.1 Visuals: {v1}")
        if v2.exists() and v2_hub.exists():
            print(f"   [OK] Stage 3.2 Visuals (Reduced Graph & Hub Backbone): {v2}, {v2_hub}")
        elif v2.exists():
            print(f"   [OK] Stage 3.2 Visuals (Reduced Graph): {v2}")
        if v3_comm.exists():
            print(f"   [OK] Stage 3.3 Community Visuals: {v3_comm}")
        if v3_disp.exists():
            print(f"   [OK] Stage 3.3 Centroid Dispersion Dashboard: {v3_disp}")
        if v3_galaxy.exists():
            print(f"   [OK] Stage 3.3 3D Galaxy Visualization: {v3_galaxy}")
        if v3_galaxy_ov.exists():
            print(f"   [OK] Stage 3.3 3D Galaxy + Graph Overlay: {v3_galaxy_ov}")

        # Tabular CSV Verification
        csv_sum = Path("outputs/03_topology/topology_metrics_comparative_summary.csv")
        csv_hubs = Path("outputs/03_topology/01_raw_graph_evaluation/top_global_hubs_registry.csv")
        csv_prune = Path("outputs/03_topology/02_core_separation/graph_scale_and_pruning_breakdown.csv")
        csv_comm = Path("outputs/03_topology/03_results/community_clusters_summary.csv")

        print("\n--- Tabular CSV Reports Verification ---")
        if csv_sum.exists():
            print(f"   [OK] Comparative Summary Table: {csv_sum}")
        if csv_hubs.exists():
            print(f"   [OK] Top Global Hubs Registry Table: {csv_hubs}")
        if csv_prune.exists():
            print(f"   [OK] Graph Scale & Pruning Breakdown: {csv_prune}")
        if csv_comm.exists():
            print(f"   [OK] Community Clusters Summary: {csv_comm}")
            
        print("=== Stage 3 Topology Completed Successfully ===")
    except Exception as e:
        print(f"Error during Topology execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
