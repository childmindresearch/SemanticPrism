"""
SemanticPrism Stage 1: Empirical Vector Theme Clustering Engine
"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import igraph as _ig
    import leidenalg as _leidenalg
except ImportError:
    _ig = None
    _leidenalg = None

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SIBLING_PRISMRUNNER = REPO_ROOT.parent / "PrismRunner"
if _SIBLING_PRISMRUNNER.exists() and str(_SIBLING_PRISMRUNNER) not in sys.path:
    sys.path.insert(0, str(_SIBLING_PRISMRUNNER))

from prismrunner import (
    clear_device_memory,
    get_optimal_device,
    resolve_dynamic_batch_size,
)

_EXEMPLARS_PER_CLUSTER: int = 10
_REDUCE_ANCHOR_THEME_COUNT: int = 5
_FALLBACK_DOMAIN: str = "General Domain"


def _derive_fallback_domain(titles: Optional[List[str]] = None) -> str:
    """Derive a descriptive corpus domain label from top cluster/theme titles when LLM domain synthesis is unavailable."""
    if not titles:
        return _FALLBACK_DOMAIN
    cleaned: List[str] = []
    for raw in titles:
        c = re.sub(r"^(?:Cluster\s*#?\d+[\s:.-]*|Master\s*Theme\s*#?\d+[\s:.-]*|\d+[\s:.-]+)", "", str(raw or "")).strip()
        if c and c not in cleaned:
            cleaned.append(c)
        if len(cleaned) >= 3:
            break
    if not cleaned:
        return _FALLBACK_DOMAIN
    return f"Synthesized Domain: {', '.join(cleaned)}"


def format_theme_embedding_text(theme: Any, mode: str = "adaptive") -> str:
    """
    Format a Theme model or dict into text for vector embedding or Map prompts.
    In 'adaptive' mode (default), uses 'title: description' when description is substantive (>= 5 words)
    to avoid generic LLM reasoning meta-boilerplate inflating cross-theme cosine similarity, and
    only appends reasoning when description is missing or terse (< 5 words).
    """
    if hasattr(theme, "title"):
        title = str(theme.title or "").strip()
        desc = str(getattr(theme, "description", "") or "").strip()
        reason = str(getattr(theme, "reasoning", "") or "").strip()
    elif isinstance(theme, dict):
        title = str(theme.get("title", "") or "").strip()
        desc = str(theme.get("description", "") or "").strip()
        reason = str(theme.get("reasoning", "") or "").strip()
    else:
        return str(theme).strip()

    if mode == "title":
        return title
    if mode == "title_desc":
        return f"{title}: {desc}" if desc else title
    if mode == "adaptive":
        if len(desc.split()) >= 5:
            return f"{title}: {desc}"
        if desc and reason:
            return f"{title}: {desc} ({reason})"
        if reason:
            return f"{title}: {reason}"
        return f"{title}: {desc}" if desc else title
    if desc and reason:
        return f"{title}: {desc} (Reasoning: {reason})"
    if desc:
        return f"{title}: {desc}"
    return title


class ThemeClusteringEngine:
    """
    Empirical vector theme clustering engine matching SemanticPrism's ThemeClusteringEngine.
    Uses SentenceTransformer embeddings (with deterministic TF-IDF cosine fallback if offline),
    computes dynamic kNN/Leiden modularity partitions, ranks themes by centroid cosine similarity,
    and exports 'clustering_summary.json'.
    """

    def __init__(
        self,
        themes_path: Path,
        output_dir: Path,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        exemplar_count: int = _EXEMPLARS_PER_CLUSTER,
        map_max_themes: int = 150,
        reduce_anchor_count: int = _REDUCE_ANCHOR_THEME_COUNT,
        manifold_edge_threshold: float = 0.35,
        micro_cluster_ratio: float = 0.01,
        device: str = "auto",
        batch_size: Union[int, str] = "auto",
    ):
        self.themes_path = Path(themes_path)
        self.output_dir = Path(output_dir)
        self.master_themes_path = self.output_dir / "master_themes.json"
        self.embedding_model_name = embedding_model_name
        self.exemplar_count = exemplar_count
        self.map_max_themes = map_max_themes
        self.reduce_anchor_count = reduce_anchor_count
        self.manifold_edge_threshold = manifold_edge_threshold
        self.micro_cluster_ratio = micro_cluster_ratio
        self.device = device
        self.batch_size = batch_size

        self.raw_themes: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.partitions: Dict[str, Any] = {}
        self.active_exemplars: List[Dict[str, Any]] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _log_cluster_progress(message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts} | Checkpoint | Phase 2: Clustering] {message}", flush=True)

    def _compute_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Compute L2-normalized embeddings via SentenceTransformer (with exact-string deduplication
        and wave progress logging for large corpora) or TF-IDF fallback, freeing VRAM immediately.
        """
        n_total = len(texts)
        if n_total == 0:
            return np.zeros((0, 384), dtype=np.float32)

        # Deduplicate identical formatted theme strings so repeated themes across large corpora encode once
        unique_texts: List[str] = []
        text_to_uidx: Dict[str, int] = {}
        inverse_indices = np.empty(n_total, dtype=np.int64)
        for idx, t in enumerate(texts):
            u_i = text_to_uidx.get(t)
            if u_i is None:
                u_i = len(unique_texts)
                text_to_uidx[t] = u_i
                unique_texts.append(t)
            inverse_indices[idx] = u_i

        n_unique = len(unique_texts)
        if n_total >= 5000 and n_unique < n_total:
            self._log_cluster_progress(
                f"Deduplicated {n_total} raw themes -> {n_unique} unique theme strings for embedding."
            )

        try:
            import torch
            from sentence_transformers import SentenceTransformer
            models_dir = REPO_ROOT / "models" / "embeddings"
            models_dir.mkdir(parents=True, exist_ok=True)
            target_dev = get_optimal_device(self.device)
            free_cuda_b: Optional[int] = None
            # If the Stage 1 generative LLM occupies nearly all CUDA VRAM (< 3.5 GiB free),
            # run SentenceTransformer cleanly on CPU rather than risking CUDA OOM -> TF-IDF degradation.
            if target_dev.type == "cuda" and torch.cuda.is_available():
                try:
                    free_cuda_b, _ = torch.cuda.mem_get_info(target_dev)
                    if free_cuda_b < int(3.5 * (1024 ** 3)):
                        target_dev = torch.device("cpu")
                except Exception:
                    pass
            st_device_str = str(target_dev)
            model = None
            try:
                try:
                    model = SentenceTransformer(self.embedding_model_name, device=st_device_str, local_files_only=True)
                except Exception:
                    try:
                        model = SentenceTransformer(
                            self.embedding_model_name,
                            cache_folder=str(models_dir),
                            device=st_device_str,
                            local_files_only=True,
                        )
                    except Exception:
                        model = SentenceTransformer(
                            self.embedding_model_name,
                            cache_folder=str(models_dir),
                            device=st_device_str,
                            local_files_only=False,
                        )
                if isinstance(self.batch_size, int) and self.batch_size > 0:
                    emb_batch_size = self.batch_size
                elif isinstance(self.batch_size, str) and self.batch_size.strip().isdigit():
                    emb_batch_size = max(1, int(self.batch_size.strip()))
                elif target_dev.type == "cuda":
                    emb_batch_size = 256 if (free_cuda_b is None or free_cuda_b >= int(6.0 * (1024 ** 3))) else 128
                else:
                    emb_batch_size = max(
                        32,
                        resolve_dynamic_batch_size(
                            device=target_dev,
                            requested_batch_size=self.batch_size,
                            items=[{"prompt": t} for t in unique_texts[:2048]],
                            max_batch_size=64,
                        ),
                    )

                wave_size = 16384
                with torch.inference_mode():
                    if n_unique <= wave_size:
                        unique_emb = np.asarray(
                            model.encode(
                                unique_texts,
                                normalize_embeddings=True,
                                batch_size=emb_batch_size,
                                convert_to_numpy=True,
                                show_progress_bar=False,
                            ),
                            dtype=np.float32,
                        )
                    else:
                        emb_chunks: List[np.ndarray] = []
                        for start_i in range(0, n_unique, wave_size):
                            end_i = min(start_i + wave_size, n_unique)
                            chunk_arr = np.asarray(
                                model.encode(
                                    unique_texts[start_i:end_i],
                                    normalize_embeddings=True,
                                    batch_size=emb_batch_size,
                                    convert_to_numpy=True,
                                    show_progress_bar=False,
                                ),
                                dtype=np.float32,
                            )
                            emb_chunks.append(chunk_arr)
                            self._log_cluster_progress(
                                f"Embedded {end_i}/{n_unique} unique themes (batch_size={emb_batch_size}, device={st_device_str})..."
                            )
                        unique_emb = np.vstack(emb_chunks)

                return unique_emb[inverse_indices] if n_unique < n_total else unique_emb
            finally:
                if model is not None:
                    try:
                        model.to("cpu")
                    except Exception:
                        pass
                del model
                clear_device_memory()
        except Exception as emb_err:
            print(f"   -> Warning: SentenceTransformer theme embedding fallback triggered ({emb_err}); using normalized TF-IDF vectors.")
            try:
                from sklearn.decomposition import TruncatedSVD
                from sklearn.feature_extraction.text import TfidfVectorizer
                from sklearn.preprocessing import normalize as sk_normalize

                vec = TfidfVectorizer(token_pattern=r"[a-z0-9]{2,}", max_features=8192, dtype=np.float32)
                X_sparse = vec.fit_transform(unique_texts)
                if X_sparse.shape[1] > 256 and n_unique > 256:
                    svd = TruncatedSVD(n_components=256, random_state=42)
                    unique_dense = sk_normalize(svd.fit_transform(X_sparse), norm="l2").astype(np.float32)
                else:
                    unique_dense = sk_normalize(X_sparse, norm="l2").toarray().astype(np.float32)
                return unique_dense[inverse_indices] if n_unique < n_total else unique_dense
            except Exception:
                vocab: Dict[str, int] = {}
                tokenized: List[List[str]] = []
                for t in unique_texts:
                    raw_words = [w for w in re.findall(r"[a-z0-9]{2,}", t.lower())]
                    feats = list(raw_words) + [f"#{w[:5]}" for w in raw_words if len(w) >= 5]
                    tokenized.append(feats)
                    for w in set(feats):
                        vocab[w] = vocab.get(w, 0) + 1
                terms = sorted(vocab.keys())[:4096]
                if not terms:
                    return np.zeros((n_total, 1), dtype=np.float32)
                term_idx = {w: i for i, w in enumerate(terms)}
                mat = np.zeros((n_unique, len(terms)), dtype=np.float32)
                for d_i, words in enumerate(tokenized):
                    for w in words:
                        if w in term_idx:
                            mat[d_i, term_idx[w]] += 1.0
                idf = np.log((1.0 + n_unique) / (1.0 + np.array([vocab[w] for w in terms], dtype=np.float32))) + 1.0
                mat = mat * idf
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                unique_dense = mat / norms
                return unique_dense[inverse_indices] if n_unique < n_total else unique_dense

    @staticmethod
    def _select_mmr_indices(
        cluster_embs: np.ndarray,
        sims_to_centroid: np.ndarray,
        top_n: int,
        lambda_param: float = 0.50,
        manifold_edge_threshold: float = 0.35,
    ) -> List[int]:
        """
        Select up to top_n local indices from a cluster using vectorized incremental
        Maximal Marginal Relevance (MMR) in O(N_c * top_n) time and O(N_c) memory
        (eliminating dense O(N_c^2) pairwise similarity matrices on large clusters):
          MMR(i) = lambda * sim(i, centroid) - (1 - lambda) * max_{j in S} cos(e_i, e_j)
        """
        n_c = len(sims_to_centroid)
        if n_c == 0 or top_n <= 0:
            return []
        ranked = np.argsort(sims_to_centroid)[::-1]
        if n_c <= top_n:
            return [int(i) for i in ranked]

        mu_c = float(np.mean(sims_to_centroid))
        sigma_c = float(np.std(sims_to_centroid)) if n_c > 1 else 0.0
        core_floor = min(mu_c - 2.0 * max(sigma_c, 0.05), float(manifold_edge_threshold))
        core_mask = sims_to_centroid[ranked] >= core_floor
        core_pool_arr = ranked[core_mask]
        if core_pool_arr.size < top_n:
            core_pool_arr = ranked

        # Cap candidate pool on mega-clusters so MMR diversity search remains instantaneous
        max_pool = max(2048, int(top_n) * 16)
        if core_pool_arr.size > max_pool:
            core_pool_arr = core_pool_arr[:max_pool]

        m = int(core_pool_arr.size)
        target_k = min(int(top_n), m)
        pool_embs = np.asarray(cluster_embs[core_pool_arr], dtype=np.float32)
        pool_rel = np.asarray(sims_to_centroid[core_pool_arr], dtype=np.float32)

        is_selected = np.zeros(m, dtype=bool)
        is_selected[0] = True
        selected_pool_pos: List[int] = [0]
        max_red = np.clip(pool_embs @ pool_embs[0], -1.0, 1.0)

        while len(selected_pool_pos) < target_k:
            scores = (lambda_param * pool_rel) - ((1.0 - lambda_param) * max_red)
            scores[is_selected] = -np.inf
            best_pos = int(np.argmax(scores))
            if is_selected[best_pos]:
                break
            is_selected[best_pos] = True
            selected_pool_pos.append(best_pos)
            if len(selected_pool_pos) < target_k:
                new_sims = np.clip(pool_embs @ pool_embs[best_pos], -1.0, 1.0)
                np.maximum(max_red, new_sims, out=max_red)

        return [int(core_pool_arr[pos]) for pos in selected_pool_pos]

    @staticmethod
    def _spherical_centroid_fallback(embeddings: np.ndarray, k: int) -> np.ndarray:
        """
        Deterministic farthest-first spherical centroid clustering fallback when networkx is unavailable
        or the similarity graph is degenerate.
        """
        n = len(embeddings)
        k = max(1, min(k, n))
        if k == 1:
            return np.zeros(n, dtype=int)

        mean_vec = embeddings.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        mean_vec = mean_vec / norm if norm > 0 else mean_vec
        first_seed = int(np.argmax(embeddings @ mean_vec))
        centers = [embeddings[first_seed]]
        min_sims = embeddings @ centers[0]

        for _ in range(1, k):
            next_seed = int(np.argmin(min_sims))
            centers.append(embeddings[next_seed])
            min_sims = np.maximum(min_sims, embeddings @ centers[-1])

        cent_mat = np.vstack(centers)
        labels = np.argmax(embeddings @ cent_mat.T, axis=1).astype(int)

        for _ in range(3):
            new_centers = []
            for cid in range(k):
                mask = labels == cid
                if np.any(mask):
                    c_vec = embeddings[mask].mean(axis=0)
                    c_norm = np.linalg.norm(c_vec)
                    new_centers.append(c_vec / c_norm if c_norm > 0 else c_vec)
                else:
                    new_centers.append(cent_mat[cid])
            cent_mat = np.vstack(new_centers)
            labels = np.argmax(embeddings @ cent_mat.T, axis=1).astype(int)

        remap = {old_id: new_id for new_id, old_id in enumerate(sorted(set(int(x) for x in labels)))}
        return np.array([remap[int(x)] for x in labels], dtype=int)

    @staticmethod
    def _partition_knn_manifold(
        node_embs: np.ndarray,
        manifold_edge_threshold: float,
        node_weights: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Builds a sparse cosine kNN manifold graph over `node_embs` (`[M, D]`, `M <= 8192`) using
        bounded-memory row tiles (zero full `M x M` allocation) and partitions it via C++ Leiden
        (`igraph` + `leidenalg`), falling back to `nx.community.louvain_communities` /
        `greedy_modularity_communities`.
        Returns `(labels_array, effective_tau)`.
        """
        m = int(node_embs.shape[0])
        if m <= 1:
            return np.zeros(m, dtype=int), float(manifold_edge_threshold)

        # 1. Estimate background similarity (mu_bg, sigma_bg) from stratified sample <= 4096
        sample_m = min(m, 4096)
        sample_idx = np.linspace(0, m - 1, sample_m, dtype=int) if sample_m < m else np.arange(m)
        sample_vecs = node_embs[sample_idx]
        sample_sim = np.clip(sample_vecs @ sample_vecs.T, -1.0, 1.0)
        triu_r, triu_c = np.triu_indices(sample_m, k=1)
        bg_vals = sample_sim[triu_r, triu_c]
        mu_bg = float(np.mean(bg_vals)) if bg_vals.size > 0 else 0.0
        sigma_bg = float(np.std(bg_vals)) if bg_vals.size > 1 else 0.0
        del sample_sim, bg_vals

        # 2. Tiled exact top-k neighbor search (tile_size=1024 -> <= 33 MB per tile)
        k_neighbors = int(np.clip(round(2 * math.log2(max(2, m))), 2, min(30, m - 1)))
        nbr_indices = np.empty((m, k_neighbors), dtype=np.int32)
        nbr_sims = np.empty((m, k_neighbors), dtype=np.float32)

        tile_size = 1024
        for start_i in range(0, m, tile_size):
            end_i = min(start_i + tile_size, m)
            b_len = end_i - start_i
            sim_tile = np.clip(node_embs[start_i:end_i] @ node_embs.T, -1.0, 1.0)
            sim_tile[np.arange(b_len), np.arange(start_i, end_i)] = -2.0

            if k_neighbors < m - 1:
                cand_cols = np.argpartition(sim_tile, -k_neighbors, axis=1)[:, -k_neighbors:]
                cand_vals = np.take_along_axis(sim_tile, cand_cols, axis=1)
                order_in_cand = np.argsort(-cand_vals, axis=1)
                nbr_indices[start_i:end_i] = np.take_along_axis(cand_cols, order_in_cand, axis=1)
                nbr_sims[start_i:end_i] = np.take_along_axis(cand_vals, order_in_cand, axis=1)
            else:
                order_all = np.argsort(-sim_tile, axis=1)[:, :k_neighbors]
                nbr_indices[start_i:end_i] = order_all
                nbr_sims[start_i:end_i] = np.take_along_axis(sim_tile, order_all, axis=1)

        top1_arr = nbr_sims[:, 0]
        p20_top1 = float(np.percentile(top1_arr, 20)) if top1_arr.size > 0 else float(manifold_edge_threshold)
        tau_eff = max(mu_bg + 0.5 * sigma_bg, min(float(manifold_edge_threshold), p20_top1))

        # 3. Collect deduplicated undirected edge weights
        log_mass: Optional[np.ndarray] = None
        if node_weights is not None:
            log_mass = np.sqrt(np.maximum(1.0, np.log1p(np.asarray(node_weights, dtype=np.float32))))

        edge_weights_map: Dict[Tuple[int, int], float] = {}
        for i in range(m):
            for rank_idx in range(k_neighbors):
                j = int(nbr_indices[i, rank_idx])
                if j < 0 or j == i:
                    continue
                w = float(nbr_sims[i, rank_idx])
                if w >= tau_eff or (rank_idx == 0 and w > mu_bg):
                    excess_w = max(1e-4, w - tau_eff + 0.05)
                    if log_mass is not None:
                        excess_w *= float(log_mass[i] * log_mass[j])
                    u, v = (i, j) if i < j else (j, i)
                    prev_w = edge_weights_map.get((u, v), 0.0)
                    if excess_w > prev_w:
                        edge_weights_map[(u, v)] = excess_w

        if not edge_weights_map:
            fallback_k = max(1, min(8, int(round(math.sqrt(m / 2.0))) or 1))
            return ThemeClusteringEngine._spherical_centroid_fallback(node_embs, fallback_k), tau_eff

        labels = np.zeros(m, dtype=int)

        # Primary: Fast C++ igraph + leidenalg (runs in milliseconds without Python graph bloat)
        if _ig is not None and _leidenalg is not None:
            try:
                edges_list = list(edge_weights_map.keys())
                weights_list = [edge_weights_map[e] for e in edges_list]
                ig_g = _ig.Graph(n=m, edges=edges_list, directed=False)
                part = _leidenalg.find_partition(
                    ig_g,
                    _leidenalg.ModularityVertexPartition,
                    weights=weights_list,
                    seed=42,
                )
                comms = [list(comp) for comp in part if comp]
                if comms:
                    for c_idx, comm in enumerate(comms):
                        labels[comm] = c_idx
                    return labels, tau_eff
            except Exception:
                pass

        # Fallback: NetworkX Louvain (fast O(E)) -> Greedy Modularity
        import networkx as nx
        graph = nx.Graph()
        graph.add_nodes_from(range(m))
        graph.add_weighted_edges_from((u, v, w) for (u, v), w in edge_weights_map.items())
        try:
            communities = list(nx.community.louvain_communities(graph, weight="weight", seed=42))
        except Exception:
            communities = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
        for c_idx, comm in enumerate(communities):
            for node_idx in comm:
                labels[int(node_idx)] = c_idx
        return labels, tau_eff

    def _build_partition_dict(
        self,
        name: str,
        labels: np.ndarray,
        raw_themes: List[Dict[str, Any]],
        embeddings: np.ndarray,
        effective_edge_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        if effective_edge_threshold is None:
            effective_edge_threshold = self.manifold_edge_threshold
        unique_ids = sorted(set(int(x) for x in labels))
        clusters: Dict[int, Dict[str, Any]] = {}
        n_total = max(1, len(raw_themes))
        compact_large_corpus = n_total > 10000
        assignments: List[Dict[str, Any]] = []
        rich_pool_cap = max(2048, self.map_max_themes * 16, self.exemplar_count * 16)

        for new_cid, orig_cid in enumerate(unique_ids):
            idxs_arr = np.flatnonzero(labels == orig_cid)
            n_c = int(idxs_arr.size)
            if n_c == 0:
                continue
            cluster_embs = embeddings[idxs_arr]
            sum_vec = cluster_embs.sum(axis=0, dtype=np.float64)
            r_sum = float(np.linalg.norm(sum_vec))
            centroid = ((sum_vec / r_sum) if r_sum > 0 else cluster_embs.mean(axis=0)).astype(np.float32)

            sims = np.clip(cluster_embs @ centroid, -1.0, 1.0)
            if n_c > 1 and r_sum > 0:
                loo_denom_sq = np.maximum(1e-12, (r_sum ** 2) - (2.0 * r_sum * sims) + 1.0)
                loo_sims = ((r_sum * sims) - 1.0) / np.sqrt(loo_denom_sq)
                loo_sims = np.clip(loo_sims, -1.0, 1.0)
            else:
                loo_sims = sims.copy()

            mean_sim = float(np.mean(sims)) if n_c > 0 else 0.0
            std_sim = float(np.std(sims)) if n_c > 1 else 0.0

            ranked_order = np.argsort(sims)[::-1]
            local_to_item: Dict[int, Dict[str, Any]] = {}

            all_cluster_themes: List[Dict[str, Any]] = []
            for rank_pos, local_pos in enumerate(ranked_order):
                l_idx = int(local_pos)
                r_idx = int(idxs_arr[l_idx])
                sim_val = round(float(sims[l_idx]), 4)
                loo_val = round(float(loo_sims[l_idx]), 4)
                t_obj = raw_themes[r_idx]
                if not compact_large_corpus or rank_pos < rich_pool_cap:
                    item_dict = {
                        "theme_index": r_idx,
                        "title": t_obj.get("title", ""),
                        "description": t_obj.get("description", ""),
                        "reasoning": t_obj.get("reasoning", ""),
                        "similarity_to_centroid": sim_val,
                        "loo_similarity_to_centroid": loo_val,
                    }
                    local_to_item[l_idx] = item_dict
                else:
                    item_dict = {
                        "theme_index": r_idx,
                        "title": t_obj.get("title", ""),
                        "similarity_to_centroid": sim_val,
                        "loo_similarity_to_centroid": loo_val,
                    }
                all_cluster_themes.append(item_dict)

            mmr_exemplar_locals = self._select_mmr_indices(
                cluster_embs, sims, self.exemplar_count, lambda_param=0.50, manifold_edge_threshold=self.manifold_edge_threshold
            )
            top_exemplars = []
            for i in mmr_exemplar_locals:
                if i in local_to_item:
                    top_exemplars.append(local_to_item[i])
                else:
                    r_idx = int(idxs_arr[i])
                    t_obj = raw_themes[r_idx]
                    top_exemplars.append({
                        "theme_index": r_idx,
                        "title": t_obj.get("title", ""),
                        "description": t_obj.get("description", ""),
                        "reasoning": t_obj.get("reasoning", ""),
                        "similarity_to_centroid": round(float(sims[i]), 4),
                        "loo_similarity_to_centroid": round(float(loo_sims[i]), 4),
                    })

            mmr_map_locals = self._select_mmr_indices(
                cluster_embs, sims, min(n_c, max(self.map_max_themes, self.exemplar_count)), lambda_param=0.50, manifold_edge_threshold=self.manifold_edge_threshold
            )
            mmr_themes = []
            for i in mmr_map_locals:
                if i in local_to_item:
                    mmr_themes.append(local_to_item[i])
                else:
                    r_idx = int(idxs_arr[i])
                    t_obj = raw_themes[r_idx]
                    mmr_themes.append({
                        "theme_index": r_idx,
                        "title": t_obj.get("title", ""),
                        "description": t_obj.get("description", ""),
                        "reasoning": t_obj.get("reasoning", ""),
                        "similarity_to_centroid": round(float(sims[i]), 4),
                        "loo_similarity_to_centroid": round(float(loo_sims[i]), 4),
                    })

            lead_title = top_exemplars[0]["title"] if top_exemplars else (all_cluster_themes[0]["title"] if all_cluster_themes else f"Cluster #{new_cid + 1}")
            clusters[new_cid] = {
                "cluster_id": new_cid,
                "label": f"Cluster #{new_cid + 1}: {lead_title}",
                "count": n_c,
                "percentage": round(n_c * 100.0 / n_total, 2),
                "mean_similarity": round(mean_sim, 4),
                "std_similarity": round(std_sim, 4),
                "exemplars": top_exemplars,
                "mmr_themes": mmr_themes,
                "all_themes": all_cluster_themes,
            }

            if not compact_large_corpus:
                for item in all_cluster_themes:
                    assignments.append({
                        "theme_index": item["theme_index"],
                        "title": item["title"],
                        "cluster_id": new_cid,
                        "cluster_label": clusters[new_cid]["label"],
                        "similarity_to_centroid": item["similarity_to_centroid"],
                    })

        return {
            "name": name,
            "cluster_count": len(clusters),
            "effective_edge_threshold": round(float(effective_edge_threshold), 4),
            "clusters": clusters,
            "assignments": sorted(assignments, key=lambda x: x["theme_index"]) if assignments else [],
        }

    def cluster_themes(self) -> Dict[str, Any]:
        if not self.themes_path.exists():
            raise FileNotFoundError(f"Missing themes file: {self.themes_path}")
        with open(self.themes_path, "r", encoding="utf-8") as f:
            self.raw_themes = json.load(f)

        n = len(self.raw_themes)
        if n == 0:
            self.partitions = {}
            self.active_exemplars = []
            return {"partitions": {}, "active_exemplars": [], "raw_themes": []}

        texts = [format_theme_embedding_text(t, mode="adaptive") for t in self.raw_themes]
        self.embeddings = self._compute_embeddings(texts)

        fallback_k = max(1, min(8, int(round(math.sqrt(n / 2.0))) or 1))
        dyn_labels = np.zeros(n, dtype=int)
        tau_eff = float(self.manifold_edge_threshold)
        if n > 2:
            try:
                if n <= 8192:
                    # Direct tiled node-level kNN + Leiden (zero full N x N matrix allocation)
                    dyn_labels, tau_eff = self._partition_knn_manifold(
                        self.embeddings,
                        manifold_edge_threshold=float(self.manifold_edge_threshold),
                    )
                else:
                    # Two-tier Tiled BLAS Spherical Micro-Prototype Coarsening + Weighted Manifold Leiden
                    # for 10k-1M+ themes: bounds RAM to < 150 MB (vs 335+ GB for 160k x 160k dense sim_matrix)
                    # and avoids O(K^2) sequential k-means++ initialization stalls, finishing 160k x 1024d in ~2s.
                    target_m = min(2048, max(512, int(round(6.0 * math.sqrt(n)))))
                    self._log_cluster_progress(
                        f"Quantizing {n} theme vectors into {target_m} spherical micro-prototypes for bounded-RAM Leiden..."
                    )
                    dim = int(self.embeddings.shape[1])
                    rng = np.random.default_rng(42)
                    seed_idx = rng.choice(n, size=target_m, replace=False)
                    proto_mat = self.embeddings[seed_idx].copy()
                    tile_q = 16384
                    proto_assign = np.empty(n, dtype=np.int32)

                    for _iter in range(3):
                        for s_i in range(0, n, tile_q):
                            e_i = min(s_i + tile_q, n)
                            proto_assign[s_i:e_i] = np.argmax(self.embeddings[s_i:e_i] @ proto_mat.T, axis=1)
                        if _iter < 2:
                            sums = np.zeros((target_m, dim), dtype=np.float32)
                            np.add.at(sums, proto_assign, self.embeddings)
                            norms = np.linalg.norm(sums, axis=1, keepdims=True)
                            non_empty = norms.squeeze(-1) > 1e-8
                            proto_mat[non_empty] = sums[non_empty] / norms[non_empty]

                    # Build L2-normalized spherical centroids and multiplicity counts for populated prototypes
                    unique_protos, proto_inv, proto_counts = np.unique(
                        proto_assign, return_inverse=True, return_counts=True
                    )
                    m_eff = int(unique_protos.size)
                    proto_sums = np.zeros((m_eff, dim), dtype=np.float64)
                    np.add.at(proto_sums, proto_inv, self.embeddings)
                    proto_norms = np.linalg.norm(proto_sums, axis=1, keepdims=True)
                    proto_norms[proto_norms == 0] = 1.0
                    proto_embs = (proto_sums / proto_norms).astype(np.float32)
                    del proto_sums, proto_mat

                    self._log_cluster_progress(
                        f"Partitioning {m_eff}-prototype weighted kNN manifold via Leiden..."
                    )
                    proto_comm_labels, tau_eff = self._partition_knn_manifold(
                        proto_embs,
                        manifold_edge_threshold=float(self.manifold_edge_threshold),
                        node_weights=proto_counts,
                    )
                    dyn_labels = proto_comm_labels[proto_inv]

                unique_c, counts_c = np.unique(dyn_labels, return_counts=True)
                if unique_c.size > 2:
                    min_cluster_size = max(2, int(round(n * self.micro_cluster_ratio)))
                    dom_ids = [int(cid) for cid, cnt in zip(unique_c, counts_c) if int(cnt) >= min_cluster_size]
                    if not dom_ids:
                        top_order = np.argsort(counts_c)[::-1][: max(2, min(8, int(unique_c.size)))]
                        dom_ids = [int(unique_c[idx]) for idx in top_order]

                    if 0 < len(dom_ids) < int(unique_c.size):
                        dom_centroids = []
                        for cid in dom_ids:
                            c_embs = self.embeddings[dyn_labels == cid]
                            cent = c_embs.sum(axis=0, dtype=np.float64)
                            norm = float(np.linalg.norm(cent))
                            dom_centroids.append((cent / norm if norm > 0 else c_embs.mean(axis=0)).astype(np.float32))
                        dom_mat = np.vstack(dom_centroids)

                        # Vectorized micro-cluster absorption into dominant macro-centroids
                        dom_mask = np.isin(dyn_labels, dom_ids)
                        non_dom_idx = np.flatnonzero(~dom_mask)
                        if non_dom_idx.size > 0:
                            dom_ids_arr = np.asarray(dom_ids, dtype=int)
                            for s_i in range(0, non_dom_idx.size, 16384):
                                batch_idx = non_dom_idx[s_i : s_i + 16384]
                                best_pos = np.argmax(self.embeddings[batch_idx] @ dom_mat.T, axis=1)
                                dyn_labels[batch_idx] = dom_ids_arr[best_pos]

                # For prototype-coarsened partitions, run one exact spherical Voronoi refinement pass
                # so every individual theme sits in its true nearest macro-cluster centroid
                if n > 8192:
                    final_cids = np.unique(dyn_labels)
                    if final_cids.size > 1:
                        macro_cents = []
                        for cid in final_cids:
                            c_embs = self.embeddings[dyn_labels == cid]
                            cent = c_embs.sum(axis=0, dtype=np.float64)
                            norm = float(np.linalg.norm(cent))
                            macro_cents.append((cent / norm if norm > 0 else c_embs.mean(axis=0)).astype(np.float32))
                        macro_mat = np.vstack(macro_cents)
                        reassigned = np.empty(n, dtype=int)
                        for s_i in range(0, n, 16384):
                            e_i = min(s_i + 16384, n)
                            reassigned[s_i:e_i] = np.argmax(self.embeddings[s_i:e_i] @ macro_mat.T, axis=1)
                        dyn_labels = reassigned

                _, dyn_labels = np.unique(dyn_labels, return_inverse=True)
                dyn_labels = dyn_labels.astype(int)
            except Exception as cluster_err:
                print(f"   -> Warning: Manifold clustering fallback triggered ({cluster_err}); using spherical centroids.")
                dyn_labels = self._spherical_centroid_fallback(self.embeddings, fallback_k)

        self.partitions = {
            "dynamic_leiden": self._build_partition_dict(
                "Dynamic Topological Leiden",
                dyn_labels,
                self.raw_themes,
                self.embeddings,
                effective_edge_threshold=tau_eff,
            ),
        }

        active_part = self.get_active_partition(self.partitions)
        self.active_exemplars = [
            {
                "cluster_id": c_id,
                "theme_count": c_data["count"],
                "percentage": c_data["percentage"],
                "exemplars": c_data["exemplars"],
            }
            for c_id, c_data in sorted(active_part["clusters"].items())
        ]
        self.embeddings = None

        return {
            "partitions": self.partitions,
            "active_exemplars": self.active_exemplars,
            "raw_themes": self.raw_themes,
        }

    def get_active_partition_key(self) -> str:
        return "dynamic_leiden"

    def get_active_partition(self, partitions: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        parts = partitions or self.partitions
        key = self.get_active_partition_key()
        return parts.get(key) or next(iter(parts.values()), {"clusters": {}, "assignments": []})

    def get_map_payload(
        self,
        max_themes_per_cluster: Optional[int] = None,
        payload_format: str = "title_desc",
        max_words_budget: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if max_themes_per_cluster is None:
            max_themes_per_cluster = self.map_max_themes
        active_part = self.get_active_partition()
        payloads = []
        for c_id, c_data in sorted(active_part.get("clusters", {}).items()):
            all_t = c_data.get("all_themes", [])
            source_themes = c_data.get("mmr_themes") or all_t
            candidates = source_themes[:max_themes_per_cluster]
            lines = []
            running_words = 0
            for idx, t in enumerate(candidates, start=1):
                formatted = format_theme_embedding_text(t, mode=payload_format)
                line = f"{idx}. {formatted} (sim={t.get('similarity_to_centroid', 0.0):.3f})"
                line_words = len(line.split())
                if max_words_budget and lines and (running_words + line_words > max_words_budget):
                    break
                lines.append(line)
                running_words += line_words
            payloads.append({
                "cluster_id": c_id,
                "theme_count": len(all_t),
                "displayed_count": len(lines),
                "theme_lines": "\n".join(lines),
            })
        return payloads

    def get_reduce_anchors(self, top_n: int = _REDUCE_ANCHOR_THEME_COUNT) -> Dict[int, List[Dict[str, Any]]]:
        active_part = self.get_active_partition()
        anchors: Dict[int, List[Dict[str, Any]]] = {}
        for c_id, c_data in sorted(active_part.get("clusters", {}).items()):
            source_themes = c_data.get("exemplars") or c_data.get("mmr_themes") or c_data.get("all_themes", [])
            anchors[c_id] = source_themes[:top_n]
        return anchors

    def export_clustering_summary(
        self,
        master_themes: Optional[List[str]] = None,
        master_domain: Optional[str] = None,
        themes_signature: Optional[str] = None,
    ) -> Path:
        if not self.partitions:
            self.cluster_themes()

        active_key = self.get_active_partition_key()
        active_part = self.partitions.get(active_key, {})
        fallback_titles = master_themes or [
            c_data.get("label", "") for _, c_data in sorted(active_part.get("clusters", {}).items())
        ]
        resolved_domain = master_domain or _derive_fallback_domain(fallback_titles)

        if active_part and master_themes:
            active_part["master_domain"] = resolved_domain
            for idx, (c_id, c_data) in enumerate(sorted(active_part.get("clusters", {}).items())):
                if idx < len(master_themes):
                    clean_name = re.sub(r"^(?:Cluster\s*\d+[\s:.-]*|\d+[\s:.-]+)", "", str(master_themes[idx])).strip()
                    c_data["master_theme_name"] = clean_name
                    c_data["label"] = f"Master Theme #{idx + 1}: {clean_name}"

        # For large corpora (>10k themes), serialize a compact summary (omitting the redundant 160k+ `all_themes`
        # arrays, which are already exported in `theme_mapping_clusters.json` and `all_themes.json`) while keeping
        # `self.partitions` intact in memory for `_export_cluster_theme_mapping`.
        n_total = len(self.raw_themes)
        if n_total > 10000:
            serializable_partitions: Dict[str, Any] = {}
            for p_key, p_val in self.partitions.items():
                compact_clusters = {}
                for c_id, c_data in p_val.get("clusters", {}).items():
                    c_copy = {k: v for k, v in c_data.items() if k != "all_themes"}
                    c_copy["all_themes_omitted_for_scale"] = True
                    c_copy["full_mapping_file"] = "theme_mapping_clusters.json"
                    compact_clusters[c_id] = c_copy
                serializable_partitions[p_key] = {
                    k: (compact_clusters if k == "clusters" else v)
                    for k, v in p_val.items()
                    if k != "assignments"
                }
        else:
            serializable_partitions = self.partitions

        summary_payload: Dict[str, Any] = {
            "master_domain": resolved_domain,
            "active_partition": active_key,
            "total_themes": n_total,
            "partitions": serializable_partitions,
        }
        if themes_signature:
            summary_payload["themes_signature"] = themes_signature

        summary_path = self.output_dir / "clustering_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)
        return summary_path
