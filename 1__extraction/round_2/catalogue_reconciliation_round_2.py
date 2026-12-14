import argparse
import os
import tomllib
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack, join
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description="Run the full data reduction pipeline.")
parser.add_argument(
    "--config_path",
    type=str,
    metavar="config_path",
    help="The path of the configuration file used to setup the fits.",
    default="/media/sharedData/python/py3.13_PIE/code/PASSAGE_scripts/1__extraction/config_files/round_2_par682.toml",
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

    # compiled_tab_path = cat_dir / f"{field_name}_compiled_{reduction_ver}_pygcg_0.fits"
    # try:
    #     compiled_tab = Table.read(compiled_tab_path)
    # except:

    #     tab_data = []

    #     with multiprocessing.Pool(multiprocessing.cpu_count() - 2) as pool:

    #         for row_file in (extractions_dir / "row").glob("*row.fits"):
    #             pool.apply_async(Table.read, (row_file,), callback=tab_data.append)
    #         pool.close()
    #         pool.join()

    #     print(tab_data)
    #     compiled_tab = vstack(tab_data)
    #     compiled_tab.write(compiled_tab_path)

    # compiled_tab.sort("id")
    # compiled_tab.pprint()

    output_dir = grizli_home_dir / "pygcg_data" / field_name / "pyGCG_outputs"

    round_2 = Table.read(output_dir / "pyGCG_class_passage-par682_PJW_round_2.fits")

    round_1 = Table.read(
        Path(str(output_dir).replace("2.0.3", "2.0.2")) / "reconciled_1.fits"
    )

    orig_tab = Table.read(prep_dir / "passage-par682_phot.fits")
    # orig_tab.pprint()
    round_1.pprint()

    round_1 = round_1[
        np.isin(round_1["ID"], orig_tab["id"])
        & np.logical_not(np.isin(round_1["ID"], round_2["ID"]))
    ]
    round_1.pprint()

    # print (*zip(np.unique(np.array(round_1["ID"]), return_counts=True)))
    unique, counts = np.unique(np.array(round_1["ID"]), return_counts=True)

    duplicates = Table.read(
        Path(str(output_dir).replace("2.0.3", "2.0.2"))
        / "pyGCG_class_passage-par682_duplicates.fits"
    )
    duplicates = duplicates[np.isin(duplicates["ID"], unique[counts != 1])]

    round_1 = round_1[np.isin(round_1["ID"], unique[counts == 1])]

    # for i, c in zip(unique, counts):
    # if c>1: #and (i in round_2["ID"]):
    # print (i)
    # round_1[round_1["ID"]==i].pprint()

    round_1 = vstack([round_1, duplicates])

    unique, counts = np.unique(np.array(round_1["ID"]), return_counts=True)

    # round_1 = round_1[np.isin(round_1["ID"], unique[counts==1])]

    for i, c in zip(unique, counts):
        if c > 1:  # and (i in round_2["ID"]):
            print(i)
            round_1[round_1["ID"] == i].pprint()

    round_1.pprint()

    # exit()

    already_done = vstack([round_1, round_2])
    already_done["ID"] = already_done["ID"].astype(int)
    already_done.sort("ID")
    already_done.pprint()

    matched = join(already_done, orig_tab, keys_left=["ID"], keys_right=["id"])

    matched.pprint()

    good_objs = matched[
        np.logical_not(matched["UNRELIABLE_REDSHIFT"])
        & np.logical_not(matched["TENTATIVE_REDSHIFT"])
        & (already_done["ESTIMATED_REDSHIFT"] < 4)
    ]

    # plt.scatter(good_objs["GRIZLI_REDSHIFT"], good_objs["ESTIMATED_REDSHIFT"])
    # plt.show()
    from plotutils import formatting
    from matplotlib import colors
    formatting.setup_aanda_style()

    boolean_cmap = colors.ListedColormap(["C0", "C1"])

    fig, axs = plt.subplots(2, 1, sharex=True, constrained_layout=True, figsize=(formatting.aanda_textwidth, 5))

    kwargs = dict(
        # cmap="plasma",
        # cmap="RdYlBu",
        cmap=boolean_cmap,
        c=good_objs["TENTATIVE_REDSHIFT"],
        # vmax=2
    )

    axs[0].scatter(
        good_objs["ESTIMATED_REDSHIFT"],
        good_objs["RA"],
        # c=good_objs["DEC"],
        **kwargs,
    )
    axs[1].scatter(
        good_objs["ESTIMATED_REDSHIFT"],
        good_objs["DEC"],
        # c=good_objs["RA"],
        **kwargs,
    )

    axs[1].set_xlabel("Redshift")
    axs[0].set_ylabel("RA")
    axs[1].set_ylabel("Dec")
    # plt.show()

    # tabs_to_stack = []
    # for cat_name in ["PJW_1","BV_1","BV_2", "BV_1_revised", "BV_2_revised", "BV_3_revised", "PJW_1_revised","PJW_2_revised", "PJW_3_revised"]:
    #     tabs_to_stack.append(Table.read(output_dir / f"pyGCG_class_passage-par682_{cat_name}.fits"))
    # # PJW_cat_1.pprint()

    # already_done = vstack(tabs_to_stack)
    # print (len(already_done))
    # already_done.write(output_dir / f"reconciled_1.fits", overwrite=True)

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

    good_objs = matched[
        np.logical_not(matched["UNRELIABLE_REDSHIFT"])
        # & np.logical_not(already_done["TENTATIVE_REDSHIFT"])
        # & (already_done["ESTIMATED_REDSHIFT"] > 6)
    ]
    # good_objs.write(output_dir / f"par682_preliminary_v1.fits", overwrite=True)

    good_objs.pprint()

    # good_objs[(good_objs["ESTIMATED_REDSHIFT"] > 7)].pprint()
    good_objs[
        (good_objs["ESTIMATED_REDSHIFT"] > 3.1)
        & (good_objs["ESTIMATED_REDSHIFT"] < 3.5)
    ].pprint()

    fig, axs = plt.subplots()

    axs.hist(good_objs["ESTIMATED_REDSHIFT"], bins=np.arange(0, 8.1, 0.025))
    axs.set_xlabel("Redshift")
    axs.set_ylabel("Number of Galaxies")
    plt.show()

    # print (len(good_objs))
    # print (len(np.unique(good_objs["ID"])))

    fig, axs = plt.subplots()

    # od_subset = good_objs[
    #     (good_objs["ESTIMATED_REDSHIFT"] > 3.275) & (good_objs["ESTIMATED_REDSHIFT"] < 3.325)
    # ]
    # od_subset = good_objs[
    #     (good_objs["ESTIMATED_REDSHIFT"] > 3.2) & (good_objs["ESTIMATED_REDSHIFT"] < 3.25)
    # ]
    # od_subset = good_objs[
    #     (good_objs["ESTIMATED_REDSHIFT"] > 1.825) & (good_objs["ESTIMATED_REDSHIFT"] < 1.85)
    # ]
    od_subset.pprint()
    cm = axs.scatter(-od_subset["RA"], od_subset["DEC"],c=od_subset["ESTIMATED_REDSHIFT"], cmap="jet")
    plt.colorbar(cm)
    plt.show()

    # exit()
