import argparse
import os
import tomllib
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack, join
from astropy.io import fits


parser = argparse.ArgumentParser(description="Run the full data reduction pipeline.")
parser.add_argument(
    "-c",
    "--config_path",
    type=str,
    metavar="config_path",
    help="The path of the configuration file used to setup the fits.",
    default="/media/sharedData/python/py3.13_PIE/code/PASSAGE_scripts/1__extraction/config_files/CINECA_config_par682.toml",
)
args = parser.parse_args()

with open(args.config_path, "rb") as f:
    config = tomllib.load(f)

# print(config)

import multiprocessing

root_dir = Path("/media/sharedData/data/2026_05_20_parallel_fields")
# root_dir = Path(os.path.expandvars(config["general"].get("root_dir", Path.cwd())))
field = config["general"].get("field")

field_name = f"{config["general"].get("field_prefix")}-{field}".lower()

reduction_ver = config["general"].get("reduction_ver", "1.0.0")

reduction_dir = root_dir / reduction_ver / field_name

grizli_home_dir = reduction_dir / "grizli_home"
prep_dir = grizli_home_dir / "Prep"
extractions_dir = grizli_home_dir / "Extractions"
cat_dir = extractions_dir / "catalogues"
cat_dir.mkdir(exist_ok=True, parents=True)

if __name__ == "__main__":

    output_dir = grizli_home_dir / "pygcg_data" / field_name / "pyGCG_outputs"
    reconciled = Table.read(output_dir / f"reconciled_1.fits")

    reconciled["artefact_flag"] = reconciled["UNRELIABLE_REDSHIFT"] & np.all(
        np.lib.recfunctions.structured_to_unstructured(
            np.array(
                reconciled[
                    "F115W,117.0_QUALITY",
                    "F150W,117.0_QUALITY",
                    "F200W,117.0_QUALITY",
                    "F115W,208.0_QUALITY",
                    "F150W,208.0_QUALITY",
                    "F200W,208.0_QUALITY",
                ]
            )
        )
        == b"Unusable",
        axis=1,
    )

    seg_img_path = Path(
        "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
        "grizli_home/Prep/passage-par682-ir_seg_1G.fits"
    )

    seg_map = fits.getdata(seg_img_path)
    u, counts = np.unique(seg_map, return_counts=True)

    bad_ids = reconciled["SEG_ID"][reconciled["artefact_flag"]]

    bv_noise = [
        273,
        278,
        335,
        352,
        4566,
        4875,
        5201,
        1413,
        2969,
        980,
        2359,
        3297,
        4730,
        4961,
        4962,
        4963,
        4964,
        5182,
    ]

    bad_ids = np.concatenate([bad_ids, bv_noise])
    print (bad_ids)

    bad_seg_map = seg_map.copy()
    bad_seg_map[np.logical_not(np.isin(seg_map, bad_ids))] = 0

    bad_ids, bad_area = np.unique(bad_seg_map, return_counts=True)

    print ((bad_area<100).sum())

    filtered_bad_ids = bad_ids[bad_area<100]

    bad_seg_map = seg_map.copy()
    bad_seg_map[np.logical_not(np.isin(seg_map, filtered_bad_ids))] = 0

    # import matplotlib.pyplot as plt
    # plt.imshow(bad_seg_map)
    # plt.show()

    # for i, a in zip(u[np.isin(u, bad_ids)], counts[np.isin(u, bad_ids)]):
        # if (a>100) and (a<500):
        #     print (i, a)
    # print (counts[np.isin(u, bad_ids)])

    # from pygrife.GUI import run_GUI

    # run_GUI(
    #     "viewer",
    #     in_dir=(
    #         "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2"
    #         "/passage-par682/grizli_home/Prep"
    #     ),
    #     seg_img_path=(
    #         "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
    #         "grizli_home/Prep/passage-par682-ir_seg_1H.fits"
    #     ),
    #     stack_img_path=(
    #         "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
    #         "grizli_home/Prep/passage-par682-ir_drc_sci.fits"
    #     ),
    #     r_img_path=(
    #         "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
    #         "grizli_home/Prep/passage-par682-f200wn-clear_drc_sci.fits"
    #     ),
    #     g_img_path=(
    #         "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
    #         "grizli_home/Prep/passage-par682-f150wn-clear_drc_sci.fits"
    #     ),
    #     b_img_path=(
    #         "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
    #         "grizli_home/Prep/passage-par682-f115wn-clear_drc_sci.fits"
    #     ),
    # )

    whitelist = [
        627,
        1307,
        1308,
        1427,
        1581,
        1582,
        2039,
        2758,
    ]

    print(len(u[(counts > 5) & np.logical_not(np.isin(u, bad_ids))]))

    seg_map[np.isin(seg_map, filtered_bad_ids)] = 0

    import numpy as np
    from scipy.ndimage import distance_transform_edt

    def merge_small_sources(
        segmap: np.ndarray, min_pixels: int = 5, background_label: int = 0
    ) -> np.ndarray:
        """
        Merges sources with fewer than `min_pixels` into the nearest valid neighboring source.

        Parameters
        ----------
        segmap : np.ndarray
            Integer array where distinct non-background integers represent source IDs.
        min_pixels : int, optional
            Minimum size threshold. Sources with pixel count < min_pixels will be merged. Default is 5.
        background_label : int, optional
            Integer label representing background pixels. Default is 0.

        Returns
        -------
        np.ndarray
            A new segmentation map with small sources reassigned to their nearest valid source.
        """
        merged_segmap = segmap.copy()

        # Identify source labels and their pixel counts
        labels, counts = np.unique(segmap, return_counts=True)

        # Find labels for small sources (< min_pixels), ignoring background
        small_labels = labels[(counts < min_pixels) & (labels != background_label)]

        if small_labels.size == 0:
            return merged_segmap

        # Create a boolean mask of valid sources (>= min_pixels)
        valid_mask = (segmap != background_label) & (~np.isin(segmap, small_labels))

        # If no valid sources exist to absorb small ones, return un-merged map
        if not np.any(valid_mask):
            return merged_segmap

        # Compute nearest valid source pixel using Exact Euclidean Distance Transform
        # ~valid_mask sets valid sources as zero-distance reference targets
        _, indices = distance_transform_edt(~valid_mask, return_indices=True)

        # Look up the label of the nearest valid source pixel for each location
        nearest_valid_labels = segmap[tuple(indices)]

        # Reassign pixels belonging to small sources
        small_mask = np.isin(segmap, small_labels)
        merged_segmap[small_mask] = nearest_valid_labels[small_mask]

        return merged_segmap

    filtered_seg_map = merge_small_sources(seg_map)

    # filtered_seg_map[(np.isin(seg_map, bad_ids))] = 0.0

    with fits.open(seg_img_path) as seg_hdul:
        seg_hdul[0].data = filtered_seg_map

        seg_hdul.writeto(seg_img_path.with_stem("passage-par682-ir_seg_1H"), overwrite=True)
