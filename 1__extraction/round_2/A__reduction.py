"""An example workflow for reducing NIRISS/WFSS data from GLASS-JWST ERS."""

import argparse
import os
import tomllib
from pathlib import Path

import numpy as np
from astropy.table import Table

parser = argparse.ArgumentParser(description="Run the full data reduction pipeline.")
parser.add_argument(
    "-config_path",
    type=str,
    metavar="config_path",
    help="The path of the configuration file used to setup the fits.",
    default="code/PASSAGE_scripts/1__extraction/config_files/round_2_par682.toml"
)
args = parser.parse_args()

with open(args.config_path, "rb") as f:
    config = tomllib.load(f)

# detect if run through mpiexec/mpirun
MPI_avail = False
try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    mpi_rank = comm.Get_rank()
    mpi_size = comm.Get_size()

    MPI_avail = True

except ImportError:
    print("Could not import MPI")
    mpi_rank = 0
    mpi_size = 1

has_astroclour = False
try:
    import astrocolour

    has_astroclour = True
except:
    pass

print(f"MPI: {mpi_rank=}, {mpi_size=}")

# Latest context
os.environ["CRDS_CONTEXT"] = f"jwst_{config["calibrations"].get("crds_ver", 1535)}.pmap"
os.environ["CRDS_SERVER_URL"] = config["calibrations"].get(
    "crds_server_url", "https://jwst-crds.stsci.edu"
)
os.environ["CRDS_MODE"] = config["calibrations"].get("crds_mode", "auto")
# Set to "NGDEEP" to use those calibrations
os.environ["NIRISS_CALIB"] = config["calibrations"].get(
    "niriss_calib", "CONF/CUSTOM/COMBINE_NGDEEP_A_GRIZLI_{1}_{0}_V1.conf"
)

if mpi_rank == 0:
    # Symlink the custom configuration files.
    # The format for these is pretty self explanatory, and the current set
    # combines the NGDEEP configuration for the first order, with the grizli defaults
    # for all other orders.
    for orig in (Path(__file__).parent / "conf_data").glob("*"):
        if not (Path(os.getenv("GRIZLI")) / "CONF" / orig.name).exists():
            (Path(os.getenv("GRIZLI")) / "CONF" / orig.name).symlink_to(
                orig, target_is_directory=orig.is_dir()
            )
if MPI_avail:
    comm.Barrier()

# https://github.com/PJ-Watson/niriss-tools
from wfss_tools.pipeline import (
    gen_associations,
    process_using_aws,
    queryMAST,
    recursive_merge,
    stsci_det1,
)

root_dir = Path(os.path.expandvars(config["general"].get("root_dir", Path.cwd())))
field = config["general"].get("field")

field_name = f"{config["general"].get("field_prefix")}-{field}".lower()

field_obs_IDs = config["general"].get("field_obs_ids")
proposal_IDs = config["general"].get("proposal_ids")

reduction_ver = config["general"].get("reduction_ver", "1.0.0")

reduction_dir = root_dir / reduction_ver / field_name
reduction_dir.mkdir(exist_ok=True, parents=True)

# Guard against running offline processing without the required files
# in place. Slightly messy since this has to kill all MPI processes.
offline_needed = False
if mpi_rank == 0:
    if (not len(list(reduction_dir.glob(f"{field_name}.*.radec"))) > 0) and (
        config["general"].get("process_offline", False)
    ):
        print(
            "You are attempting to run the processing in offline mode, ",
            "but the required files are not available. Either set",
            "`process_offline = false` under `[general]` in the config",
            "file, or run `A__offline_preprocess.py` first.",
            sep="\n",
        )
        offline_needed = True

if MPI_avail:
    offline_needed = comm.bcast(offline_needed, root=0)

if offline_needed:
    exit()

# Cleaner way to point to files than hardcode in config
if config["general"].get("process_offline", False):
    poss_radec = list(reduction_dir.glob(f"{field_name}.*.radec"))
    poss_radec.sort()
    if config["grizli_processing"].get("master_radec") is None:
        config["grizli_processing"]["master_radec"] = str(poss_radec[0])

if __name__ == "__main__":

    level_1_dir = reduction_dir / "Level1"

    import logging

    import grizli
    from astropy.io import fits
    from grizli import fitting, jwst_utils, multifit, prep, utils
    from grizli.pipeline import auto_script

    print("Grizli version: ", grizli.__version__)

    # Quiet JWST log warnings
    jwst_utils.QUIET_LEVEL = logging.INFO
    jwst_utils.set_quiet_logging(jwst_utils.QUIET_LEVEL)

    # Setup the grizli directory structure
    grizli_home_dir = reduction_dir / "grizli_home"
    prep_dir = grizli_home_dir / "Prep"
    extractions_dir = grizli_home_dir / "Extractions"

    if mpi_rank == 0:
        # Set up the grizli directory structure
        grizli_home_dir.mkdir(exist_ok=True, parents=True)
        prep_dir.mkdir(exist_ok=True)
        (grizli_home_dir / "RAW").mkdir(exist_ok=True)
        (grizli_home_dir / "visits").mkdir(exist_ok=True)
        extractions_dir.mkdir(exist_ok=True)
    if MPI_avail:
        comm.Barrier()

    # As PASSAGE was not ingested into the DJA in the same way as
    # other fields (e.g. GLASS), we have to create an association
    # table ourselves. This contains info on the instrument, filters,
    # footprints, and filenames per group
    assoc_dict = gen_associations(level_1_dir, field_name)

    if not (prep_dir / f"{field_name}-ir_drc_sci.fits").is_file():

        if mpi_rank == 0:
            process_using_aws(
                grizli_home_dir,
                level_1_dir,
                assoc_dict,
                field_name=field_name,
                proposal_id=proposal_IDs,
                process_visit_kwargs=config.get("grizli_processing", {}),
                **config.get("mosaics", {}),
            )

    if MPI_avail:
        comm.Barrier()


    # # No need to remake the HST mosaics, the only thing that differs
    # # is the WCS coordinate centre (by a negligible amount)
    # if mpi_rank==0:
    #     from astropy.wcs import WCS
    #     ref_hdr = fits.getheader(prep_dir / f"{field_name}-ir_drc_sci.fits")
    #     ref_wcs = WCS( ref_hdr)
    #     print (ref_wcs)
    #     # print (dir(ref_wcs))
    #     for file in prep_dir.glob(f"{field_name}-f*_drc_*.fits"):
    #         with fits.open(file) as hdul:
    #             file_wcs = WCS( hdul[0].header)
    #             print (file_wcs.wcs == ref_wcs.wcs)

    #             if file_wcs.wcs!=ref_wcs.wcs:
    #                 hdul[0].header["CRVAL1"] = ref_hdr["CRVAL1"]
    #                 hdul[0].header["CRVAL2"] = ref_hdr["CRVAL2"]
    #                 hdul[0].header["LATPOLE"] = ref_hdr["LATPOLE"]

    #             # print (file.name, file_wcs.wcs==ref_wcs.wcs)
    #             hdul.writeto(file, overwrite=True)
    #         # print (dir(file_wcs))
    #         # exit()

        

    # exit()

    os.chdir(prep_dir)

    if config["subtract_diffuse"].get("run_subtract", False):
        try:
            hdr = fits.getheader(prep_dir / f"{field_name}-ir_drc_sci.fits")
            assert hdr.get("GRBKGSUB", False), "Running grism background subtraction"
        except:
            if mpi_rank == 0:
                from wfss_tools.pipeline import grism_background_subtraction

                grism_background_subtraction(
                    field_root=field_name,
                    grism_prep_kwargs=config["grism_prep"],
                    **config["subtract_diffuse"],
                )
            else:
                pass

    if MPI_avail:
        comm.Barrier()

    if (
        (mpi_rank == 0)
        and (config["general"].get("save_colour_image", False))
        and (not (prep_dir / f"{field_name}_rgb_direct.png").is_file())
        and (has_astroclour)
    ):

        import astropy.visualization as astrovis
        import matplotlib.pyplot as plt
        from astrocolour import ColourImage
        from astrocolour.utils import RawAsinhTransform

        cimg = ColourImage(
            [
                fits.getdata(filepath)
                for filepath in prep_dir.glob(f"{field_name}-f*_drc_sci.fits")
            ],
            transformation_kwargs=dict(
                transformation=RawAsinhTransform(
                    astrovis.ManualInterval(-0.01, 10), 0.05
                )
            ),
        )

        plt.imsave(
            prep_dir / f"{field_name}_rgb_direct.png", cimg, origin="lower", dpi=300
        )
        cimg.adjust_saturation()
        cimg = np.clip(cimg, 0, 1)
        plt.imsave(
            prep_dir / f"{field_name}_rgb_direct_saturation.png",
            cimg,
            origin="lower",
            dpi=300,
        )

    # Require photometric catalogue
    if (not (Path.cwd() / f"{field_name}_phot.fits").is_file()) and (mpi_rank == 0):

        multiband_catalog_args = auto_script.get_yml_parameters()[
            "multiband_catalog_args"
        ]

        catalog_kwargs = recursive_merge(
            multiband_catalog_args, config["multiband_catalogue"]
        )

        # Require detection catalogue first
        if (not (Path.cwd() / f"{field_name}-ir.cat.fits").is_file()) & (
            config["multiband_catalogue"].get("force_seg_map", None) is not None
        ):

            from astropy.wcs import WCS
            from wfss_tools.isophotal import reproject_image
            from wfss_tools.pipeline import regen_catalogue

            # The point of this is to align to the v0.5 reduction seg map
            old_seg_name = Path(
                config["multiband_catalogue"].get("force_seg_map", None)
            )

            aligned_seg_name = prep_dir / f"aligned_{old_seg_name.name}"

            reproject_image(
                old_seg_name,
                aligned_seg_name,
                WCS(fits.getheader(f"{field_name}-ir_drc_sci.fits")),
                fits.getdata(f"{field_name}-ir_drc_sci.fits").shape,
                method="interp",
                order="nearest-neighbor",
            )

            segment_map = fits.getdata(aligned_seg_name)

            use_regen_seg = np.asarray(segment_map).astype(np.int32)

            catalog_kwargs["run_detection"] = False
            catalog_kwargs.pop("force_seg_map")

            new_cat = regen_catalogue(
                use_regen_seg, root=f"{field_name}-ir", **catalog_kwargs
            )

        phot_cat = auto_script.multiband_catalog(
            field_root=field_name,
            **catalog_kwargs,
        )

    if MPI_avail:
        comm.Barrier()


    # Link all old rate files
    if mpi_rank == 0:
        old_dir = Path(str(prep_dir).replace("2.0.3", "2.0.2"))
        files_to_link = []
        patterns = [
            "*rate.fits",
        ]
        for p in patterns:
            files_to_link.extend(old_dir.glob(p))
        for file in files_to_link:
            if not (prep_dir / file.name).is_file():
                (prep_dir / file.name).symlink_to(file)
                # print (prep_dir/file.name, file)

    if MPI_avail:
        comm.Barrier()

    # exit()

    os.chdir(prep_dir)

    rate_files = [str(s) for s in Path.cwd().glob("*_rate.fits")][:]
    grism_files = [str(s) for s in Path.cwd().glob("*GrismFLT.fits")][:]

    rate_files_info = {"CLEAR": [], "GR150R": [], "GR150C": [], "GRISM": []}
    for file in rate_files:
        hdr = fits.getheader(file)
        filt = hdr["FILTER"]
        rate_files_info[filt].append(file)
        if filt.startswith("GR"):
            rate_files_info["GRISM"].append(file)

    # if (len(grism_files) == 0) and (mpi_rank == 0):
    if mpi_rank==0:

        grism_prep_kwargs = auto_script.get_yml_parameters()["grism_prep_args"]
        kwargs = recursive_merge(grism_prep_kwargs, config["grism_prep"])

        if config["general"].get("low_memory", True):


            for chunk_i, grism_subset in enumerate(
                np.array_split(rate_files_info["GRISM"], 72)
            ):

                # print (grism_subset)
                # exit()

                test_files = [(prep_dir / str(Path(r).name).replace("_rate", ".01.GrismFLT")).is_file() for r in grism_subset]
                if all(test_files):
                    continue

                print (grism_subset)
                # exit()

                os.chdir(prep_dir)
                direct_copy = rate_files_info["CLEAR"].copy()
                direct_copy.extend([str(f) for f in grism_subset])
                kwargs["files"] = direct_copy
                # grism_prep_wrapper(
                #     rate_files=direct_copy,
                #     grism_prep_kwargs=kwargs["grism_prep_args"],
                #     cpu_count=cpu_count,
                #     flt_pad=flt_pad,
                # )
                grp = auto_script.grism_prep(field_root=field_name, **kwargs)

                del grp

            # visits, groups, info = auto_script.load_visits_yaml(
            #     Path.cwd() / f"{field_name}_visits.yaml"
            # )

            # for pupil in np.unique(info["PUPIL"]):
            #     os.chdir(prep_dir)
            #     pupil_rate_files = [
            #         str(Path.cwd() / f) for f in info[info["PUPIL"] == pupil]["FILE"]
            #     ]
            #     kwargs["files"] = pupil_rate_files[:]

            #     # grp = auto_script.grism_prep(field_root=field_name, **kwargs)
            #     for subfiles in np.array_split(pupil_rate_files, 18):
            #         kwargs["files"] = list(subfiles[:])

            #         print (kwargs)
            #         # exit()

            #         grp = auto_script.grism_prep(field_root=field_name, **kwargs)
            #         # os.chdir(prep_dir)
            #     # print (pupil_rate_files, len(pupil_rate_files))
            #     # exit()
            #     # kwargs["files"] = pupil_rate_files[:]

            #     # grp = auto_script.grism_prep(field_root=field_name, **kwargs)
        else:

            grism_prep_kwargs["files"] = rate_files[:]

            grp = auto_script.grism_prep(field_root=field_name, **kwargs)

    exit()

    # Ensure that all processed files are correctly linked to the
    # Extractions directory
    if mpi_rank == 0:
        files_to_link = []
        patterns = [
            "*drc*.fits",
            "*_seg.fits",
            "*GrismFLT.fits",
            "*GrismFLT.pkl",
            "*wcs.fits",
            "*cat.fits",
            "*phot.fits",
        ]
        for p in patterns:
            files_to_link.extend(prep_dir.glob(p))
        for file in files_to_link:
            if not (extractions_dir / file.name).is_file():
                (extractions_dir / file.name).symlink_to(file)

    if MPI_avail:
        comm.Barrier()

    # exit()

    # The usual extraction code follows

    os.chdir(extractions_dir)

    flt_files = [str(s) for s in Path.cwd().glob("*GrismFLT.fits")][:]

    if (mpi_rank == 0) and (config["general"].get("extract_examples", False)):

        # Some examples. If you want to quickly test the reduction,
        # put some IDs and redshift guesses here.
        galaxies = {
            # LCS
            # 614: 3.1,
            # 1615: 1.94,
            # 1516: 2.2,
            # 1633: 1.97,
            # 1855: 2.8,
            # # 3028: 0.87
            # 611: 3.1,
            901: 3.1
        }

        grp = multifit.GroupFLT(
            grism_files=flt_files,
            catalog=f"{field_name}-ir.cat.fits",
            cpu_count=config["extraction"].get("cpu_count", 4),
            sci_extn=1,
            pad=config["grism_prep"].get("pad", 800),
        )

        pline = {
            "kernel": "square",
            "pixfrac": 1.0,
            "pixscale": 0.06,
            "size": 5,
            "wcs": None,
        }
        args = auto_script.generate_fit_params(
            pline=pline,
            field_root=field_name,
            min_sens=0.0,
            min_mask=0.0,
            # Set both of these to True to include photometry in fitting
            include_photometry=False,
            use_phot_obj=False,
            # bad_pa_threshold=10,
            # diff2d=2,
        )

        for filetype in ["beams", "full", "1D", "row", "line", "log_par", "stack"]:
            (extractions_dir / filetype).mkdir(exist_ok=True, parents=True)

        for obj_id, obj_z in galaxies.items():

            if not (
                grizli_home_dir
                / "Extractions"
                / "full"
                / f"{field_name}_{obj_id:0>5}.full.fits"
            ).is_file():

                beams = grp.get_beams(
                    int(obj_id),
                    size=50,
                    min_mask=0,
                    min_sens=0,
                    show_exception=True,
                    beam_id="A",
                )
                mb = multifit.MultiBeam(
                    beams, fcontam=0.2, min_sens=0.0, min_mask=0, group_name=field_name
                )

                # This produces unusual offsets in the emission line maps.
                # Probably a bug in grizli that I don't have the energy to
                # chase down anymore.
                # mb.fit_trace_shift()
                # 2025-12-06: Should be fixed in my fork, but needs more testing

                mb.write_master_fits()

                _ = fitting.run_all_parallel(
                    int(obj_id),
                    # zr=[obj_z - 0.05, obj_z + 0.05],
                    zr=[obj_z - 0.5, obj_z + 0.5],
                    # zr=[0, 5.2],
                    dz=[0.001, 0.0001],
                    verbose=True,
                    get_output_data=True,
                    skip_complete=False,
                    save_figures=True,
                )

                for filetype in [
                    "beams",
                    "full",
                    "1D",
                    "row",
                    "line",
                    "log_par",
                    "stack",
                ]:
                    [
                        p.rename(extractions_dir / filetype / p.name)
                        for p in Path.cwd().glob(f"*{obj_id}.*{filetype}*")
                    ]
