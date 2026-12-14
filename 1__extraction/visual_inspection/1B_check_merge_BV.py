import argparse
import os
import tomllib
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack, join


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

    print(reconciled["artefact_flag"].sum())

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
            "grizli_home/Prep/passage-par682-ir_seg_modified.fits"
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

    list_to_resegment = [
        4037,
        1900,
        2148,
        183,
        2802
    ]
