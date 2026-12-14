import argparse
import os
import tomllib
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack, join

parser = argparse.ArgumentParser(description="Run the full data reduction pipeline.")
parser.add_argument(
    "config_path",
    type=str,
    metavar="config_path",
    help="The path of the configuration file used to setup the fits.",
)
args = parser.parse_args()

with open(args.config_path, "rb") as f:
    config = tomllib.load(f)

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

    compiled_tab_path = cat_dir / f"{field_name}_compiled_{reduction_ver}_pygcg_0.fits"
    try:
        compiled_tab = Table.read(compiled_tab_path)
    except:

        tab_data = []

        with multiprocessing.Pool(multiprocessing.cpu_count() - 2) as pool:

            for row_file in (extractions_dir / "row").glob("*row.fits"):
                pool.apply_async(Table.read, (row_file,), callback=tab_data.append)
            pool.close()
            pool.join()

        print(tab_data)
        compiled_tab = vstack(tab_data)
        compiled_tab.write(compiled_tab_path)

    compiled_tab.sort("id")
    compiled_tab.pprint()

    output_dir = grizli_home_dir / "pygcg_data" / field_name / "pyGCG_outputs"

    PJW_cat_1 = Table.read(output_dir / "pyGCG_class_passage-par682_PJW_1.fits")
    BV_cat_1 = Table.read(output_dir / "pyGCG_class_passage-par682_BV_1.fits")
    BV_cat_2 = Table.read(output_dir / "pyGCG_class_passage-par682_BV_2.fits")

    # PJW_cat_1.pprint()

    already_done = vstack([PJW_cat_1, BV_cat_1, BV_cat_2])

    good_objs = already_done[
        np.logical_not(already_done["UNRELIABLE_REDSHIFT"])
        & np.logical_not(already_done["TENTATIVE_REDSHIFT"])
        # & (already_done["ESTIMATED_REDSHIFT"] > 7)
    ]

    good_objs.pprint()

    import matplotlib.pyplot as plt

    plt.hist(good_objs["ESTIMATED_REDSHIFT"], bins=np.arange(0, 8.1, 0.025))
    plt.show()
    exit()

    already_done_ids = np.unique(already_done["ID"].astype(int))

    # already_done.pprint()
    print(len(already_done_ids))

    compiled_tab = compiled_tab[
        np.logical_not(np.isin(compiled_tab["id"], already_done_ids))
    ]

    compiled_tab.pprint()
    print(len(np.unique(compiled_tab["id"])))

    lines_to_test = ["PaB", "SIII", "SII", "Ha", "OIII", "Hb", "Hg", "OII"]

    sn_arr = np.zeros((len(compiled_tab), len(lines_to_test)))

    for i, l in enumerate(lines_to_test):
        sn_arr[:, i] = compiled_tab[f"sn_{l}"]

    names = ["BV", "PJW"]

    # test_cat = compiled

    phot_cat = Table.read(extractions_dir / f"{field_name}-ir.cat.fits")
    # phot_cat = phot_cat[np.isin(phot_cat["NUMBER"], compiled_tab["id"])]
    phot_cat = join(
        compiled_tab["id", "redshift"],
        phot_cat,
        keys_left=["id"],
        keys_right=["NUMBER"],
        join_type="left",
    )
    # phot_cat["id"] = phot_cat["NUMBER"]
    phot_cat.sort("id")

    phot_cat.pprint()

    # print (np.unique(BV_cat_1["ID"]))

    # First set: 2 lines with SN>3, one of which is SN>5=
    multiple_lines_cat = phot_cat[
        (np.nansum(sn_arr > 5, axis=-1) >= 1) & (np.nansum(sn_arr > 3, axis=-1) >= 2)
    ]
    multiple_lines_cat.pprint()

    for i, cat_ids in enumerate(np.array_split(multiple_lines_cat["id"], len(names))):
        # cat.pprint()
        # print (cat)
        split_cat = multiple_lines_cat[np.isin(multiple_lines_cat["id"], cat_ids)]
        split_cat.pprint()
        split_cat.write(
            cat_dir
            / f"{field_name}_revised_{reduction_ver}_pygcg_multi_lines_{names[i]}.fits",
            overwrite=True,
        )

    # Second set: 1 lines with SN>3
    single_lines_cat = phot_cat[
        (np.nansum(sn_arr > 3, axis=-1) >= 1)
        & (np.logical_not(np.isin(compiled_tab["id"], multiple_lines_cat["id"])))
    ]
    single_lines_cat.pprint()

    for i, cat_ids in enumerate(np.array_split(single_lines_cat["id"], len(names))):
        # cat.pprint()
        # print (cat)
        split_cat = single_lines_cat[np.isin(single_lines_cat["id"], cat_ids)]
        split_cat.pprint()
        split_cat.write(
            cat_dir
            / f"{field_name}_revised_{reduction_ver}_pygcg_single_lines_{names[i]}.fits",
            overwrite=True,
        )

    # Third set: Everything else
    remainder_cat = phot_cat[
        (np.logical_not(np.isin(compiled_tab["id"], multiple_lines_cat["id"])))
        & (np.logical_not(np.isin(compiled_tab["id"], single_lines_cat["id"])))
    ]
    remainder_cat.pprint()

    for i, cat_ids in enumerate(np.array_split(remainder_cat["id"], len(names))):
        # cat.pprint()
        # print (cat)
        split_cat = remainder_cat[np.isin(remainder_cat["id"], cat_ids)]
        split_cat.pprint()
        split_cat.write(
            cat_dir
            / f"{field_name}_revised_{reduction_ver}_pygcg_any_lines_{names[i]}.fits",
            overwrite=True,
        )
