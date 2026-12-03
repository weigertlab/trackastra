from collections import deque
import logging
from pathlib import Path

import dask.array as da
import networkx as nx
import numpy as np
import pandas as pd
import tifffile
import zarr
from geff import write
from geff_spec import DisplayHint, GeffMetadata
from skimage.measure import regionprops
from skimage.util import map_array
from tqdm import tqdm

try:
    import fastremap
except ImportError:
    fastremap = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _relabel_masks(
    masks: np.ndarray | da.Array,
    label_maps: list[dict[int, int]],
) -> np.ndarray | da.Array:
    """Relabel masks once per frame, preserving lazy Dask execution."""
    mappings = tuple(
        (
            np.asarray(tuple(mapping), dtype=masks.dtype),
            np.asarray(tuple(mapping.values()), dtype=masks.dtype),
        )
        for mapping in label_maps
    )

    def relabel_frame(frame, input_vals, output_vals):
        if len(input_vals) == 0:
            return np.zeros_like(frame)
        if fastremap is not None and np.array_equal(
            input_vals, np.arange(1, len(input_vals) + 1, dtype=masks.dtype)
        ):
            mapping = {0: 0}
            mapping.update(zip(input_vals.tolist(), output_vals.tolist()))
            try:
                return fastremap.remap(frame, mapping)
            except KeyError:
                # The frame contains labels not selected by this mapping.
                pass
        result = np.zeros_like(frame)
        map_array(frame, input_vals, output_vals, out=result)
        return result

    def relabel_block(block, block_info=None):
        result = np.zeros_like(block)
        if block_info is None:
            return result

        t_start = block_info[None]["array-location"][0][0]
        for local_t, frame in enumerate(block):
            input_vals, output_vals = mappings[t_start + local_t]
            result[local_t] = relabel_frame(frame, input_vals, output_vals)
        return result

    if isinstance(masks, da.Array):
        return masks.map_blocks(
            relabel_block,
            dtype=masks.dtype,
            meta=np.array((), dtype=masks.dtype),
        )

    result = np.zeros_like(masks)
    for t, frame in enumerate(masks):
        input_vals, output_vals = mappings[t]
        result[t] = relabel_frame(frame, input_vals, output_vals)
    return result


class FoundTracks(Exception):
    pass


def ctc_to_napari_tracks(segmentation: np.ndarray, man_track: pd.DataFrame):
    """Convert tracks in CTC format to tracks in napari format.

    Args:
        segmentation: Dims time, spatial_0, ... , spatial_n
        man_track: columns id, start, end, parent
    """
    tracks = []
    for t, frame in tqdm(
        enumerate(segmentation),
        total=len(segmentation),
        leave=False,
        desc="Computing centroids",
    ):
        for r in regionprops(frame):
            tracks.append((r.label, t, *r.centroid))

    tracks_graph = {}
    for idx, _, _, parent in tqdm(
        man_track.to_numpy(),
        desc="Converting CTC to napari tracks",
        leave=False,
    ):
        if parent != 0:
            tracks_graph[idx] = [parent]

    return tracks, tracks_graph


class CtcTracklet:
    def __init__(self, parent: int, nodes: list[int], start_frame: int) -> None:
        self.parent = parent
        self.nodes = nodes
        self.start_frame = start_frame

    def __lt__(self, other):
        if self.start_frame < other.start_frame:
            return True
        if self.start_frame > other.start_frame:
            return False
        if self.start_frame == other.start_frame:
            return self.parent < other.parent

    def __str__(self) -> str:
        return f"Tracklet(parent={self.parent}, nodes={self.nodes})"

    def __repr__(self) -> str:
        return str(self)


def ctc_tracklets(G: nx.DiGraph, frame_attribute: str = "time") -> list[CtcTracklet]:
    """Return all CTC tracklets in a graph, i.e.

    - first node after
        - a division (out_degree of parent = 2)
        - an appearance (in_degree=0)
        - a gap closing event (delta_t to parent node > 1)
    - inner nodes have in_degree=1 and out_degree=1, delta_t=1
    - last node:
        - before a division (out_degree = 2)
        - before a disappearance (out_degree = 0)
        - before a gap closing event (delta_t to next node > 1)
    """
    tracklets = []
    # get all nodes with out_degree == 2 (i.e. parent of a tracklet)

    # Queue of tuples(parent id, start node id)
    starts = deque()
    starts.extend([
        (p, d) for p in G.nodes for d in G.successors(p) if G.out_degree[p] == 2
    ])
    # set parent = -1 since there is no parent
    starts.extend([(-1, n) for n in G.nodes if G.in_degree[n] == 0])
    while starts:
        _p, _s = starts.popleft()
        nodes = [_s]
        # build a tracklet
        c = _s
        while True:
            if G.out_degree[c] > 2:
                raise ValueError("More than two daughters!")
            if G.out_degree[c] == 2:
                break
            if G.out_degree[c] == 0:
                break
            t_c = G.nodes[c][frame_attribute]
            suc = next(iter(G.successors(c)))
            t_suc = G.nodes[suc][frame_attribute]
            if t_suc - t_c > 1:
                logger.debug(
                    f"Gap closing edge from `{c} (t={t_c})` to `{suc} (t={t_suc})`"
                )
                starts.append((c, suc))
                break
            # Add node to tracklet
            c = next(iter(G.successors(c)))
            nodes.append(c)

        tracklets.append(
            CtcTracklet(
                parent=_p, nodes=nodes, start_frame=G.nodes[_s][frame_attribute]
            )
        )

    return tracklets


def linear_chains(G: nx.DiGraph):
    """Find all linear chains in a tree/graph, i.e. paths that.

    i) either start/end at a node with out_degree>in_degree or and have no internal branches, or
    ii) consists of a single node or a single splitting node

    Note that each chain includes its start/end node, i.e. they can be appear in multiple chains.
    """
    # get all nodes with out_degree>in_degree (i.e. start of chain)
    nodes = tuple(n for n in G.nodes if G.out_degree[n] > G.in_degree[n])
    # single nodes are those that are not starting a linear chain
    # single_nodes = tuple(n for n in G.nodes if G.out_degree[n] == G.in_degree[n] == 0)
    single_nodes = tuple(
        n for n in G.nodes if G.in_degree[n] == 0 and G.out_degree[n] != 1
    )

    for ni in single_nodes:
        yield [ni]

    for ni in nodes:
        neighs = tuple(G.neighbors(ni))
        for child in neighs:
            path = [ni, child]
            while len(childs := tuple(G.neighbors(path[-1]))) == 1:
                path.append(childs[0])
            yield path


def graph_to_napari_tracks(
    graph: nx.DiGraph,
    properties: list[str] = [],
):
    """Convert a track graph to napari tracks."""
    # each tracklet is a linear chain in the graph
    chains = tuple(linear_chains(graph))

    track_end_to_track_id = dict()
    labels = []
    for i, cs in enumerate(chains):
        label = i + 1
        labels.append(label)
        # if len(cs) == 1:
        #     print(cs)
        #     # Non-connected node
        #     continue
        end = cs[-1]
        track_end_to_track_id[end] = label

    tracks = []
    tracks_graph = dict()
    tracks_props = {p: [] for p in properties}

    for label, cs in tqdm(zip(labels, chains), total=len(chains)):
        start = cs[0]
        if start in track_end_to_track_id and len(cs) > 1:
            tracks_graph[label] = track_end_to_track_id[start]
            nodes = cs[1:]
        else:
            nodes = cs

        for c in nodes:
            node = graph.nodes[c]
            t = node["time"]
            coord = node["coords"]
            tracks.append([label, t, *list(coord)])

            for p in properties:
                tracks_props[p].append(node[p])

    tracks = np.array(tracks)
    return tracks, tracks_graph, tracks_props


def _check_ctc_df(df: pd.DataFrame, masks: np.ndarray | da.Array) -> bool:
    """Sanity check of all labels in a CTC dataframe are present in the masks."""
    # Empty graph output is valid when every frame is background.
    if len(df) == 0:
        if isinstance(masks, da.Array):
            return bool(da.all(masks == 0).compute())
        return bool(np.all(masks == 0))
    if masks.shape[0] == 0:
        return False
    if df[["t1", "t2"]].isna().any().any():
        return False
    if (
        (df["t1"] < 0).any()
        or (df["t2"] < df["t1"]).any()
        or (df["t2"] >= masks.shape[0]).any()
    ):
        return False

    for t in range(df.t1.min(), df.t2.max() + 1):
        mask_t = masks[t]
        if isinstance(mask_t, da.Array):
            mask_t = mask_t.compute()
        if not _check_ctc_frame(df, mask_t, t):
            return False
    return True


def _check_ctc_frame(df: pd.DataFrame, mask: np.ndarray, t: int) -> bool:
    """Sanity check that all CTC labels at one time point occur in its mask."""
    sub = df[(df.t1 <= t) & (df.t2 >= t)]
    sub_lab = set(sub.label)
    # Find present labels without allocating an array up to the maximum label value.
    labels = fastremap.unique(mask) if fastremap is not None else np.unique(mask)
    masks_lab = set(labels.tolist()) - {0}
    if not sub_lab.issubset(masks_lab):
        print(f"Missing labels in masks at t={t}: {sub_lab - masks_lab}")
        return False
    return True


def graph_to_edge_table(
    graph: nx.DiGraph,
    frame_attribute: str = "time",
    edge_attribute: str = "weight",
    outpath: Path | None = None,
) -> pd.DataFrame:
    """Write edges of a graph to a table.

    The table has columns `source_frame`, `source_label`, `target_frame`, `target_label`, and `weight`.
    The first line is a header. The source and target are the labels of the objects in the
    input masks in the designated frames (0-indexed).

    Args:
        graph: With node attributes `frame_attribute`, `edge_attribute` and 'label'.
        frame_attribute: Name of the frame attribute 'graph`.
        edge_attribute: Name of the score attribute in `graph`.
        outpath: If given, save the edges in CSV file format.

    Returns:
        pd.DataFrame: Edges DataFrame with columns ['source_frame', 'source', 'target_frame', 'target', 'weight']
    """
    rows = []
    for edge in graph.edges:
        source = graph.nodes[edge[0]]
        target = graph.nodes[edge[1]]

        source_label = int(source["label"])
        source_frame = int(source[frame_attribute])
        target_label = int(target["label"])
        target_frame = int(target[frame_attribute])
        weight = float(graph.edges[edge][edge_attribute])

        rows.append([source_frame, source_label, target_frame, target_label, weight])

    df = pd.DataFrame(
        rows,
        columns=[
            "source_frame",
            "source_label",
            "target_frame",
            "target_label",
            "weight",
        ],
    )
    df = df.sort_values(
        by=["source_frame", "source_label", "target_frame", "target_label"],
        ascending=True,
    )

    if outpath is not None:
        outpath = Path(outpath)
        outpath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        df.to_csv(outpath, index=False, header=True, sep=",")

    return df


def graph_to_ctc(
    graph: nx.DiGraph,
    masks_original: np.ndarray | da.Array,
    check: bool = True,
    frame_attribute: str = "time",
    outdir: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray | da.Array]:
    """Convert graph to ctc track Dataframe and relabeled masks.

    Args:
        graph: with node attributes `frame_attribute` and "label"
        masks_original: list of masks with unique labels
        check: Check CTC format
        frame_attribute: Name of the frame attribute in the graph nodes.
        outdir: path to save results in CTC format.

    Returns:
        pd.DataFrame: track dataframe with columns ['track_id', 't_start', 't_end', 'parent_id']
        np.ndarray: masks with unique color for each track
    """
    # each tracklet is a linear chain in the graph
    tracklets = ctc_tracklets(graph, frame_attribute=frame_attribute)

    rows = []
    label_maps = [dict() for _ in range(len(masks_original))]
    # To map parent references to tracklet ids. -1 means no parent, which is mapped to 0 in CTC format.
    node_to_tracklets = dict({-1: 0})

    # Sort tracklets by parent id
    for i, _tracklet in tqdm(
        enumerate(sorted(tracklets)),
        total=len(tracklets),
        desc="Converting graph to CTC results",
    ):
        _parent = _tracklet.parent
        _nodes = _tracklet.nodes
        label = i + 1

        _start, end = _nodes[0], _nodes[-1]

        t1 = _tracklet.start_frame
        # t1 = graph.nodes[start][frame_attribute]
        t2 = graph.nodes[end][frame_attribute]

        node_to_tracklets[end] = label

        # relabel masks
        for _n in _nodes:
            node = graph.nodes[_n]
            t = node[frame_attribute]
            lab = node["label"]
            previous = label_maps[t].setdefault(lab, label)
            if previous != label:
                raise RuntimeError(f"Overlapping masks at t={t}, label={lab}")

        rows.append([label, t1, t2, node_to_tracklets[_parent]])

    df = pd.DataFrame(rows, columns=["label", "t1", "t2", "parent"], dtype=int)
    masks = _relabel_masks(masks_original, label_maps)

    if check and outdir is None and not _check_ctc_df(df, masks):
        raise RuntimeError("CTC track labels are missing from the output masks")

    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(
            # mode=775,
            parents=True,
            exist_ok=True,
        )
        df.to_csv(outdir / "man_track.txt", index=False, header=False, sep=" ")
        for i, m in tqdm(enumerate(masks), total=len(masks), desc="Saving masks"):
            if isinstance(m, da.Array):
                m = m.compute()
            if check and not _check_ctc_frame(df, m, i):
                raise RuntimeError("CTC track labels are missing from the output masks")
            tifffile.imwrite(
                outdir / f"man_track{i:04d}.tif",
                m,
                compression="zstd",
            )

    return df, masks


def ctc_to_graph(df: pd.DataFrame, frame_attribute: str = "time"):
    """From a ctc dataframe, create a digraph with frame_attribute and label as node attributes.

    Args:
        df: pd.DataFrame with columns `label`, `t1`, `t2`, `parent` (man_track.txt)
        frame_attribute: Name of the frame attribute in the graph nodes.

    Returns:
        graph: The track graph
    """
    graph = nx.DiGraph()

    t1 = df.t1.min()
    t2 = df.t2.max()

    for t in tqdm(range(t1, t2 + 1)):
        obs = df[(df.t1 <= t) & (df.t2 >= t)]
        for row in obs.itertuples():
            label, t1, t2, parent = row.label, row.t1, row.t2, row.parent
            # add label as node if not already in graph
            if not graph.has_node(label):
                attrs = {"label": label, frame_attribute: t}
                graph.add_node(label, **attrs)

            if parent != 0:
                graph.add_edge(parent, label)

    return graph


def apply_solution_graph_to_masks(
    solution_graph,
    masks_original: np.ndarray | da.Array,
    frame_attribute="time",
) -> np.ndarray | da.Array:
    """Apply a solution track graph to masks, i.e. keep only the masks contained in the graph.

    Args:
        solution_graph: A solution track graph with node attributes `label` and `time`.
        masks_original: Array of masks with shape (time, (z), y, x).

    Returns:
        The masks corresponding to the solution graph.
    """
    label_maps = [dict() for _ in range(len(masks_original))]
    for _n in solution_graph.nodes:
        node = solution_graph.nodes[_n]
        t = node[frame_attribute]
        lab = node["label"]
        label_maps[t][lab] = lab

    return _relabel_masks(masks_original, label_maps)


def split_coords_attr(graph: nx.DiGraph, position_attr: str = "coords"):
    """Split coordinate list into z, y, x attributes."""
    for node_id in tqdm(
        graph.nodes, desc="Splitting coordinates to scalars", leave=False
    ):
        coords = graph.nodes[node_id].get(position_attr)
        if coords is not None:
            if len(coords) < 2 or len(coords) > 3:
                raise ValueError(
                    f"Expected coords to have 2 or 3 elements, got {len(coords)} for node {node_id}"
                )
            if len(coords) >= 2:
                graph.nodes[node_id]["x"] = coords[-1]
                graph.nodes[node_id]["y"] = coords[-2]
            if len(coords) == 3:
                graph.nodes[node_id]["z"] = coords[-3]

    return graph


def write_to_geff(
    graph: nx.DiGraph,
    masks: np.ndarray,
    outdir: Path,
    tracking_graph_name: str = "tracking_graph.geff",
    position_attr: str = "coords",
):
    """Write to the graph exchange file format (GEFF).

    Corresponding masks are written to the same zarr group.
    https://live-image-tracking-tools.github.io/geff/

    Args:
        graph: A track graph with node attributes `label` and `time`.
        masks: Array of masks with shape (time, (z), y, x).
        outdir: Path to overall output zarr file. Should have .zarr file extension.
        tracking_graph_name: Name of the tracking graph file.
        position_attr: Name of the node attribute that contains the position.
    """
    root = zarr.open_group(outdir, mode="w")
    if masks.ndim == 3:
        chunks = (1, 512, 512)
    elif masks.ndim == 4:
        chunks = (1, 32, 256, 256)
    else:
        raise ValueError(f"Expected 2D or 3D masks, got shape {masks.shape}")
    chunks = tuple(min(c, s) for c, s in zip(chunks, masks.shape))
    segmentation = root.create(
        "segmentation", shape=masks.shape, dtype=masks.dtype, chunks=chunks
    )
    if isinstance(masks, da.Array):
        for t, mask in enumerate(masks):
            segmentation[t] = mask.compute()
    else:
        segmentation[:] = masks

    if masks.ndim == 3:
        axis_names = ["time", "y", "x"]
        axis_types = ["time", "space", "space"]
        axis_units = ["frame", "pixel", "pixel"]
        display_hints = DisplayHint(
            display_horizontal="x",
            display_vertical="y",
            display_time="time",
        )
    elif masks.ndim == 4:
        axis_names = ["time", "z", "y", "x"]
        axis_types = ["time", "space", "space", "space"]
        axis_units = ["frame", "pixel", "pixel", "pixel"]
        display_hints = DisplayHint(
            display_horizontal="x",
            display_vertical="y",
            display_depth="z",
            display_time="time",
        )
    else:
        raise ValueError(f"Unsupported number of dimensions: {masks.ndim}")

    # Work on a copy to avoid mutating the caller's graph.
    graph = graph.copy()

    # Split the coordinate list into individual x, y, (z) scalar properties
    # and remove the original list attribute to avoid redundancy in the output.
    graph = split_coords_attr(graph, position_attr=position_attr)
    for node_id in graph.nodes:
        graph.nodes[node_id].pop(position_attr, None)

    # node/edge props metadata are populated by the geff write backend;
    # the empty dicts here are required by the GeffMetadata constructor.
    metadata = GeffMetadata(
        directed=True,
        node_props_metadata={},
        edge_props_metadata={},
        display_hints=display_hints,
    )

    write(
        graph=graph,
        store=Path(outdir) / tracking_graph_name,
        metadata=metadata,
        axis_types=axis_types,
        axis_names=axis_names,
        axis_units=axis_units,
    )
