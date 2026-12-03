import logging

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from skimage.measure import label, regionprops_table

logger = logging.getLogger(__name__)


# from https://github.com/Janelia-Trackathon-2023/traccuracy/blob/main/src/traccuracy/loaders/_ctc.py
def _check_ctc(tracks: pd.DataFrame, detections: pd.DataFrame, masks: np.ndarray):
    """Sanity checks for valid CTC format.

    Hard checks (throws exception):
    - Tracklet IDs in tracks file must be unique and positive
    - Tracklet intervals must be valid and lie within the mask time axis
    - Parent tracklet IDs must exist in the tracks file
    - Intertracklet edges must be directed forward in time.
    - In each time point, the set of segmentation IDs present in the detections
      must equal the set of tracklet IDs in the tracks file that overlap it.

    Soft checks (prints warning):
    - No duplicate tracklet IDs (non-connected pixels with same ID) in a single timepoint.

    Args:
        tracks (pd.DataFrame): Tracks in CTC format with columns Cell_ID, Start, End, Parent_ID.
        detections (pd.DataFrame): Detections extracted from masks, containing columns
            segmentation_id, t.
        masks (np.ndarray): Set of masks with time in the first axis.

    Raises:
        ValueError: If any of the hard checks fail.
    """
    logger.debug("Running CTC format checks")
    tracks = tracks.copy()
    tracks.columns = ["Cell_ID", "Start", "End", "Parent_ID"]

    missing_columns = {"segmentation_id", "t"} - set(detections.columns)
    if missing_columns:
        raise ValueError(
            f"Detections are missing required columns: {sorted(missing_columns)}"
        )
    if masks.ndim < 2:
        raise ValueError("Masks must have a time axis and at least one spatial axis.")
    if masks.shape[0] == 0:
        if not tracks.empty or not detections.empty:
            raise ValueError(
                "Tracks and detections must be empty when masks have no frames."
            )
        return

    if not tracks.empty:
        if tracks["Cell_ID"].isna().any() or (tracks["Cell_ID"] < 1).any():
            raise ValueError("Cell_IDs in tracks file must be positive integers.")
        if tracks["Cell_ID"].duplicated().any():
            raise ValueError("Cell_IDs in tracks file must be unique integers.")
        if tracks[["Cell_ID", "Start", "End", "Parent_ID"]].isna().any().any():
            raise ValueError("Track IDs, intervals, and parent IDs cannot be missing.")
        for column in ("Cell_ID", "Start", "End", "Parent_ID"):
            values = tracks[column].to_numpy()
            if not np.equal(values, np.floor(values)).all():
                raise ValueError(f"{column} values in tracks file must be integers.")

        if (tracks["Start"] < 0).any() or (tracks["End"] < tracks["Start"]).any():
            raise ValueError("Tracklet intervals must satisfy 0 <= Start <= End.")
        if (tracks["End"] >= masks.shape[0]).any():
            raise ValueError(
                "Tracklet End frame must be within the mask time axis "
                f"(0 to {masks.shape[0] - 1})."
            )

        track_ids = set(tracks["Cell_ID"])
        for _, row in tracks.iterrows():
            parent_id = row["Parent_ID"]
            if parent_id == 0:
                continue
            if parent_id not in track_ids:
                raise ValueError(f"Parent_ID {parent_id} is not present in tracks.")
            if parent_id == row["Cell_ID"]:
                raise ValueError(f"Tracklet {row['Cell_ID']} cannot be its own parent.")
            parent_end = tracks.loc[tracks["Cell_ID"] == parent_id, "End"].iloc[0]
            if parent_end >= row["Start"]:
                raise ValueError(
                    f"Invalid tracklet connection: Daughter tracklet with ID {row['Cell_ID']} "
                    f"starts at t={row['Start']}, "
                    f"but parent tracklet with ID {parent_id} only ends at t={parent_end}."
                )

    if not detections.empty and (
        not is_numeric_dtype(detections["t"])
        or not is_numeric_dtype(detections["segmentation_id"])
    ):
        raise ValueError("Detection segmentation IDs and time points must be numeric.")
    if not detections.empty and detections[["segmentation_id", "t"]].isna().any().any():
        raise ValueError(
            "Detection segmentation IDs and time points cannot be missing."
        )
    if detections.duplicated(["segmentation_id", "t"]).any():
        raise ValueError(
            "Detection segmentation IDs must be unique within each time point."
        )
    if len(detections) and (
        (detections["t"] < 0).any() or (detections["t"] >= masks.shape[0]).any()
    ):
        raise ValueError("Detection time points must be within the mask time axis.")

    for t in range(masks.shape[0]):
        track_ids = set(
            tracks.loc[
                (tracks["Start"] <= t) & (tracks["End"] >= t), "Cell_ID"
            ]
        )
        det_ids = set(detections.loc[detections["t"] == t, "segmentation_id"])
        if not track_ids.issubset(det_ids):
            raise ValueError(f"Missing IDs in masks at t={t}: {track_ids - det_ids}")
        if not det_ids.issubset(track_ids):
            raise ValueError(
                f"IDs {det_ids - track_ids} at t={t} not represented in tracks file."
            )

    for t, frame in enumerate(masks):
        _, n_components = label(frame, return_num=True)
        n_labels = len(detections[detections["t"] == t])
        if n_labels < n_components:
            logger.warning(f"{n_components - n_labels} non-connected masks at t={t}.")


def _get_node_attributes(masks):
    """Calculates x,y,z,t,label for each detection in a movie.

    Args:
        masks (np.ndarray): Set of masks with time in the first axis

    Returns:
        pd.DataFrame: Dataframe with one detection per row. Columns
            segmentation_id, x, y, z, t
    """
    data_df = pd.concat([
        _detections_from_image(masks, idx) for idx in range(masks.shape[0])
    ]).reset_index(drop=True)
    data_df = data_df.rename(
        columns={
            "label": "segmentation_id",
            "centroid-2": "z",
            "centroid-1": "y",
            "centroid-0": "x",
        }
    )
    data_df["segmentation_id"] = data_df["segmentation_id"].astype(int)
    data_df["t"] = data_df["t"].astype(int)
    return data_df


def _detections_from_image(stack, idx):
    """Return the unique track label, centroid and time for each track vertex.

    Args:
        stack (np.ndarray): Stack of masks
        idx (int): Index of the image to calculate the centroids and track labels

    Returns:
        pd.DataFrame: The dataframe of track data for one time step (specified by idx)
    """
    props = regionprops_table(
        np.asarray(stack[idx, ...]), properties=("label", "centroid")
    )
    props["t"] = np.full(props["label"].shape, idx)
    return pd.DataFrame(props)
