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

    tabs_to_stack = []
    for cat_name in ["PJW_1","BV_1","BV_2", "BV_1_revised", "BV_2_revised", "BV_3_revised", "PJW_1_revised","PJW_2_revised", "PJW_3_revised"]:
        tabs_to_stack.append(Table.read(output_dir / f"pyGCG_class_passage-par682_{cat_name}.fits"))
    # PJW_cat_1.pprint()

    already_done = vstack(tabs_to_stack)
    print (len(already_done))
    already_done.write(output_dir / f"reconciled_1.fits", overwrite=True)

    orig_tab = Table.read("/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/grizli_home/pygcg_data/passage-par682/Prep/passage-par682-ir.cat.fits")

    # z6p = orig_tab[np.isin(orig_tab["NUMBER"], already_done[already_done["ESTIMATED_REDSHIFT"] >= 6]["ID"])]
    # z6p.pprint()
    # z6p.write(output_dir / f"BV_z6p_verification.fits", overwrite=True)

    # z6_7 = orig_tab[np.isin(orig_tab["NUMBER"], already_done[(already_done["ESTIMATED_REDSHIFT"] >= 6) & (already_done["ESTIMATED_REDSHIFT"] < 7)]["ID"])]
    # z6_7.pprint()
    # z6_7.write(output_dir / f"BV_z6_to_7_verification.fits", overwrite=True)

    # z7p = orig_tab[np.isin(orig_tab["NUMBER"], already_done[already_done["ESTIMATED_REDSHIFT"] >= 7]["ID"])]
    # z7p.pprint()
    # z7p.write(output_dir / f"BV_z7p_verification.fits", overwrite=True)

    # all_zinfo = Table.read("/media/sharedData/data/2026_05_20_parallel_fields/2.0.2/passage-par682/grizli_home/Extractions/catalogues/passage-par682_compiled_2.0.2_pygcg_0.fits")

    # z6p_all = orig_tab[np.isin(orig_tab["NUMBER"], all_zinfo[all_zinfo["redshift"] >= 6]["id"])]
    # z6p_all.pprint()
    # z6p_all.write(output_dir / f"BV_z6p_verification_all.fits", overwrite=True)

    # z7p_all = orig_tab[np.isin(orig_tab["NUMBER"], all_zinfo[all_zinfo["redshift"] >= 7]["id"])]
    # z7p_all.pprint()
    # z7p_all.write(output_dir / f"BV_z7p_verification_all.fits", overwrite=True)
    
    # already_done[already_done["ESTIMATED_REDSHIFT"] >= 6].pprint()
    # already_done.write(output_dir / f"BV_z6p_verification.fits", overwrite=True)

    # exit()

    # already_done[already_done["ESTIMATED_REDSHIFT"] >= 7].pprint()
    # already_done.write(output_dir / f"BV_z7p_verification.fits", overwrite=True)
    # exit()

    good_objs = already_done[
        np.logical_not(already_done["UNRELIABLE_REDSHIFT"])
        & np.logical_not(already_done["TENTATIVE_REDSHIFT"])
        # & (already_done["ESTIMATED_REDSHIFT"] > 6)
    ]

    good_objs.pprint()

    good_objs[(good_objs["ESTIMATED_REDSHIFT"] > 7)].pprint()
    good_objs[(good_objs["ESTIMATED_REDSHIFT"] > 3.15) & (good_objs["ESTIMATED_REDSHIFT"] < 3.4)].pprint()

    import matplotlib.pyplot as plt
    fig, axs = plt.subplots()


    axs.hist(good_objs["ESTIMATED_REDSHIFT"], bins=np.arange(0, 8.1, 0.025))
    axs.set_xlabel("Redshift")
    axs.set_ylabel("Number of Galaxies")

    print (len(good_objs))

    fig, axs = plt.subplots()

    od_subset = good_objs[
        (good_objs["ESTIMATED_REDSHIFT"] > 3.28) & (good_objs["ESTIMATED_REDSHIFT"] < 3.32)
    ]
    # od_subset = good_objs[
    #     (good_objs["ESTIMATED_REDSHIFT"] > 3.2) & (good_objs["ESTIMATED_REDSHIFT"] < 3.25)
    # ]
    od_subset = good_objs[
        (good_objs["ESTIMATED_REDSHIFT"] > 1.825) & (good_objs["ESTIMATED_REDSHIFT"] < 1.85)
    ]
    od_subset.pprint()
    cm = axs.scatter(-od_subset["RA"], od_subset["DEC"],c=od_subset["ESTIMATED_REDSHIFT"], cmap="jet")
    plt.colorbar(cm)
    plt.show()


    exit()
