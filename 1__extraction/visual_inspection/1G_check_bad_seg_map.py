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

    orig_seg_path = Path(
        "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
        "grizli_home/Prep/passage-par682-ir_seg.fits"
    )
    orig_seg_map = fits.getdata(orig_seg_path)

    seg_img_path = Path(
        "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
        "grizli_home/Prep/passage-par682-ir_seg_1F.fits"
    )
    seg_map = fits.getdata(seg_img_path)

    print(reconciled["artefact_flag"].sum())
    print(reconciled["BAD_SEG_MAP"].sum())

    print(np.isin(reconciled["SEG_ID"][reconciled["BAD_SEG_MAP"]], seg_map).sum())

    bad_seg_ids = reconciled["SEG_ID"][
        reconciled["BAD_SEG_MAP"] & np.logical_not(reconciled["artefact_flag"])
    ]

    old_ids, old_area = np.unique(orig_seg_map, return_counts=True)

    new_ids, new_area = np.unique(seg_map, return_counts=True)
    print(new_area)

    for test_id in bad_seg_ids[np.isin(bad_seg_ids, seg_map)]:
        # print (test_id, new_area[np.isin(new_ids, test_id)], old_area[np.isin(old_ids, test_id)])
        if (
            new_area[np.isin(new_ids, test_id)][0]
            == old_area[np.isin(old_ids, test_id)][0]
        ):
            print(test_id)

    # exit()

    print(bad_seg_ids[np.isin(bad_seg_ids, seg_map)])

    check_merge_idxs = [
        int(i)
        for i, (d, s) in enumerate(reconciled["SEG_ID", "COMMENTS"])
        if (
            # ("merge" in str(s).lower())
            # or
            ("part" in str(s).lower())
        )
    ]

    # print(check_merge_idxs)
    reconciled["SEG_ID", "COMMENTS"][check_merge_idxs].pprint()

    from pygrife.GUI import run_GUI

    run_GUI(
        "viewer",
        in_dir=(
            "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2"
            "/passage-par682/grizli_home/Prep"
        ),
        seg_img_path=(
            "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
            "grizli_home/Prep/passage-par682-ir_seg_1F.fits"
        ),
        stack_img_path=(
            "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
            "grizli_home/Prep/passage-par682-ir_drc_sci.fits"
        ),
        r_img_path=(
            "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
            "grizli_home/Prep/passage-par682-f200wn-clear_drc_sci.fits"
        ),
        g_img_path=(
            "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
            "grizli_home/Prep/passage-par682-f150wn-clear_drc_sci.fits"
        ),
        b_img_path=(
            "/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/"
            "grizli_home/Prep/passage-par682-f115wn-clear_drc_sci.fits"
        ),
    )

    list_to_resegment = [4037, 1900, 2148, 183, 2802]

    known_bad = [
        6724, # overlap with 6698 OIII + Hb
        7506, # dittor for 7507
    ]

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

    stars_or_diffraction_spikes = [
        9702,
        9703,
        7853,
        9686,
        9690,
        7874,
        8218,
        9414,
        9424,
        7626,
        9442,
        8350,
        8344,
        9716,
        9714,
        7892,
        7887,
        8110,
        9725,
        9724,
        8491,
        8076,
        8073,
        7112,
        7664,
        7928,
        7942,
        7991,
        8068,
        9728,
        8058,
        9216,
        9221,
        9306,
        9234,
        9232,
        9222,
        9323,
        9737,
        9730,
        9756,
        9627,
        9491,
        9271,
        9800,
        9806,
        9600,
        9594,
        8582,
        5675,
        7087,
        8504,
        8612,
        8466,
        3044,
        2858,
        1910,
        8955,
        9807,
        9021,
        9036,
        8951,
        8979,
        8882,
        8911,
        8915,
        8925,
    ]