"""
Read in functions for evolution and spectra models. Most of the functions here are
heavily hardcoded and depend on where you downloaded the data. If you need to make
adjustments or add a new model ... Good luck.

Author: Sven Kiefer
E-mail: kiefersv.mail 'at' gmail 'dot' com
"""

import os
import re
import numpy as np
import xarray as xr
from glob import glob

# solar mass to jupiter mass conversion
ms_to_mj = 1047.57

def _read_spectra_sonora_flame_skimmer(folder, filterp):
    """
    Read in Sonora Flame Skimmer spectra which can be downloaded from Zenodo.

    Parameters
    ----------
    folder : str
        Path to the folder containing the .nc files
    filterp : pyphot filter
        The pyphot filter to calculate the photometry for

    Return
    ------
    ds : xarray.DataSet
        A dataset containing the photometry over the Flame Skimmer grid
    """
    # ==== step 1: find grid and set it up ==========================================
    files = glob(folder + "/*.nc")  # grab spectra files
    # This is the hardcoded translation of the file names to parameters
    pattern = re.compile("spectra_logkzz_(?P<k>[\d.]+)_teff_(?P<t>[\d.]+)_grav"
                         "_(?P<g>[\d.]+)_mh_(?P<m>[+-]?[\d.]+)_co_(?P<c>[\d.]+)"
                         "_R3000")
    # initialise all axis of the grid
    k, t, f, g, m, c = set(), set(), set(), set(), set(), set()
    for file in files:
        params = pattern.search(os.path.basename(file)).groupdict()
        k.add(float(params["k"]))
        t.add(float(params["t"]))
        g.add(float(params["g"])*100)
        m.add(float(params["m"]))
        c.add(float(params["c"]))
    k, t, g, m, c = sorted(k), sorted(t), sorted(g), sorted(m), sorted(c)
    dims = ("kzz", "Teff", "gravity", "fsed", "mh", "co")
    # no fsed since there are no clouds
    flux = np.zeros((len(k), len(t), len(g), 1, len(m), len(c)))

    # ==== Step 2: load and prepare spectra =========================================
    for i, file in enumerate(files):
        print(f'\rProgress: {100*i/len(files):05.2f}%', end='')
        # get flux values and apply photometry
        data = xr.open_dataset(file)
        val = filterp.getFlux(data['wavelength'].values*1e4, data['flux_emission'].values*1e-7)
        # find indexing
        params = pattern.search(os.path.basename(file)).groupdict()
        i_k = k.index(float(params["k"]))
        i_t = t.index(float(params["t"]))
        i_g = g.index(float(params["g"])*100)
        i_m = m.index(float(params["m"]))
        i_c = c.index(float(params["c"]))
        # assign values
        flux[i_k, i_t, i_g, 0, i_m, i_c] = val.value

    # ==== Step 3: save results as xarray ===========================================
    flux_grid = xr.Dataset(
        data_vars={"flux": (dims, flux)},
        coords={"kzz": k, "Teff": t, "gravity": g, "fsed": [0], "mh": m, "co": c}
    )
    return flux_grid

def _read_spectra_sonora_diamondback(folder, filterp):
    """
    Read in Sonora Diamondback spectra which can be downloaded from Zenodo.

    Parameters
    ----------
    folder : str
        Path to the folder containing the .spec files
    filterp : pyphot filter
        The pyphot filter to calculate the photometry for

    Return
    ------
    ds : xarray.DataSet
        A dataset containing the photometry over the Diamondback grid
    """
    # ==== step 1: find grid and set it up ==========================================
    files = glob(folder + "/*.spec")  # grab all spectra file
    # read in parameters from hardcoded file names
    pattern = re.compile(r"t(?P<t>[\d.]+)g(?P<g>[\d.]+)(?P<f>f\d+|nc)"
                         r"_m(?P<m>[+-]?[\d.]+)_co(?P<c>[\d.]+)\.spec")
    # initialise all axis of the grid
    t, f, g, m, c = set(), set(), set(), set(), set()
    for file in files:
        params = pattern.search(os.path.basename(file)).groupdict()
        fc = 0 if params["f"] == "nc" else int(params["f"][1:])
        f.add(fc)
        t.add(float(params["t"]))
        g.add(float(params["g"])*100)
        m.add(float(params["m"]))
        c.add(float(params["c"]))
    t, f, g, m, c = sorted(t), sorted(f), sorted(g), sorted(m), sorted(c)
    dims = ("kzz", "Teff", "gravity", "fsed", "mh", "co")
    # no kzz since the models are in chemical equilibrium
    flux = np.zeros((1, len(t), len(g), len(f), len(m), len(c)))

    # ==== Step 2: load and prepare spectra =========================================
    for i, file in enumerate(files):
        params = pattern.search(os.path.basename(file)).groupdict()
        with open(file) as ff:
            print(f'\rProgress: {100*i/len(files):05.2f}%', end='')
            # get flux values and apply photometry
            data = np.genfromtxt(ff, skip_header=3).T
            val = filterp.getFlux(data[0]*1e4, data[1]*1e-7)
            # find index
            fc = 0 if params["f"] == "nc" else int(params["f"][1:])
            i_t = t.index(float(params["t"]))
            i_f = f.index(fc)
            i_g = g.index(float(params["g"])*100)
            i_m = m.index(float(params["m"]))
            i_c = c.index(float(params["c"]))
            # assign values
            flux[0, i_t, i_g, i_f, i_m, i_c] = val.value

    # ==== Step 3: save results as xarray ===========================================
    flux_grid = xr.Dataset(
        data_vars={"flux": (dims, flux)},
        coords={"kzz": [0], "Teff": t, "gravity": g, "fsed": f, "mh": m, "co": c}
    )
    return flux_grid

def _read_evol_sonora_flame_skimmer(folder):
    """
    Read in Sonora Flame Skimmer evolutionary models. This function uses a resampling
    from the published data which is not publicly available (yet). Contact the author
    of this script to get the file.

    Parameters
    ----------
    folder : str
        Path to the folder containing the .nc files

    Return
    ------
    ds : xarray.DataSet
        A dataset containing the evolutionary model from the Flame Skimmer grid
    """
    # ==== Step 1: get grid =============================================================
    fse = xr.open_dataset(folder + '/Flame_Skimmer_evolution_models.nc')
    # read out the coordinates
    mass = fse['mass'].values
    age = fse['age'].values
    mh = fse['mh'].values
    co = fse['co'].values
    # re-assigning the values to account for fsed and name which flame skimmer hasn't
    evoli = np.zeros((len(mass), len(age), 1, len(mh), len(co), 1, 3))
    evoli[:, :, 0, :, :, 0, 0] = fse['evol'].values[:, :, :, :, 0]
    evoli[:, :, 0, :, :, 0, 1] = 10**fse['evol'].values[:, :, :, :, 1]
    evoli[:, :, 0, :, :, 0, 2] = fse['evol'].values[:, :, :, :, 2]

    # ==== Step 3: save results as xarray ===============================================
    dims = ("mass", "age", "fsed", "mh", "co", "name", 'data')
    evol_grid = xr.Dataset(
        data_vars={"params": (dims, evoli)},
        coords={"mass": mass, "age": age, "fsed": [0], "mh": mh, "co": co, "name": ['default'],
                'data': ['Teff', 'gravity', 'radius']}
    )
    return evol_grid

def _read_evol_sonora_diamondback(folder):
    """
    Read in Sonora Diamondback evolutionary models which are available on Zenodo.

    Parameters
    ----------
    folder : str
        Path to the folder containing the .nc files

    Return
    ------
    ds : xarray.DataSet
        A dataset containing the evolutionary model from the Diamondback grid
    """
    # ==== Step 1: get grid =============================================================
    files = glob(folder + '/*_mass') # grab all evolutionary model files
    # read in the hardcoded file names
    pattern = re.compile(r"(?:(?P<name>.*?)_)?(?:f(?P<f>\d+)_)?"
                         r"m(?P<m>[+-]?[\d.]+)_mass$")
    data = []
    # read in the gird dimensions
    for s, fil in enumerate(files):
        params = pattern.search(os.path.basename(fil)).groupdict()
        name = params["name"] or "nc"
        f = int(params["f"]) if params["f"] is not None else 0
        m = float(params["m"])
        with open(fil, "r") as file:
            next(file)  # Skip column header
            for line in file:
                # this skips the mass header lines
                try:
                    values = [float(x) for x in line.split()]
                    if len(values) == 6:
                        data.append(values + [f, m, name])
                except ValueError:
                    continue
    # find unique entries
    dataT = list(map(list, zip(*data)))
    ma = [i*ms_to_mj for i in dataT[0]]
    mass, age, f, m, name = (sorted(set(ma)), sorted(set(dataT[1])),
        sorted(set(dataT[6])), sorted(set(dataT[7])), sorted(set(dataT[8])))

    # ==== Step 2: assign data in dataset ===============================================
    evoli = np.zeros((len(mass), len(age), len(f), len(m), 1, len(name), 4))  # 1 is co

    # loop over all lines and assign the data
    for lin in data:
        # indexing
        i_mass = mass.index(lin[0]*ms_to_mj)
        i_age = age.index(lin[1])
        i_f = f.index(lin[6])
        i_m = m.index(lin[7])
        i_name = name.index(lin[8])
        # values (for reordering and unit conversion)
        lum = lin[2]
        teff = lin[3]
        gravity = 10**lin[4]
        radius = lin[5]
        # assignment
        evoli[i_mass, i_age, i_f, i_m, 0, i_name] = [lum, teff, gravity, radius]

    # ==== Step 3: save results as xarray ===============================================
    dims = ("mass", "age", "fsed", "mh", "co", "name", 'data')
    evol_grid = xr.Dataset(
        data_vars={"params": (dims, evoli)},
        coords={"mass": mass, "age": age, "fsed": f, "mh": m, "co":[1.0], "name": name,
                'data': ['luminosity', 'Teff', 'gravity', 'radius']}
    )
    return evol_grid

def _read_evol_sonora_red_diamondback(folder):
    """
    Read in Sonora Red Diamondback evolutionary models which are available on Zenodo.

    Parameters
    ----------
    folder : str
        Path to the folder containing the .nc files

    Return
    ------
    ds : xarray.DataSet
        A dataset containing the evolutionary model from the Red Diamondback grid
    """
    # ==== Step 1: get grid =============================================================
    files = [
        [folder + '/SonoraVI-RedDiamondback_Zm050_mass', -0.5],
        [folder + '/SonoraVI-RedDiamondback_Zp000_mass', 0],
        [folder + '/SonoraVI-RedDiamondback_Zp050_mass', 0.5]
    ]
    data = []
    # find all parameters
    for s, (fil, m) in enumerate(files):
        with open(fil, "r") as file:
            next(file)  # Skip column header
            for line in file:
                # this skips the mass header lines
                try:
                    values = [float(x) for x in line.split()]
                    if len(values) == 6:
                        data.append(values + [m])
                except ValueError:
                    continue
    # find unique entries
    dataT = list(map(list, zip(*data)))
    ma = [i*ms_to_mj for i in dataT[0]]
    mass, age = sorted(set(ma)), sorted(set(dataT[1]))
    mh = [-0.5, 0, 0.5]

    # ==== Step 2: assign data in dataset ===============================================
    evoli = np.zeros((len(mass), len(age), 1, len(mh), 1, 1, 4))  # 1 is co

    for lin in data:
        # indexing
        i_mass = mass.index(lin[0]*ms_to_mj)
        i_age = age.index(lin[1])
        i_m = mh.index(lin[6])
        # values (for reordering and unit conversion)
        lum = lin[2]
        teff = lin[3]
        gravity = 10**lin[4]
        radius = lin[5] * 9.8
        # assignment
        evoli[i_mass, i_age, 0, i_m, 0, 0] = [lum, teff, gravity, radius]

    # ==== Step 3: save results as xarray ===============================================
    dims = ("mass", "age", "fsed", "mh", "co", "name", 'data')
    evol_grid = xr.Dataset(
        data_vars={"params": (dims, evoli)},
        coords={"mass": mass, "age": age, "fsed": [0], "mh": mh, "co":[1.0], "name": ['default'],
                'data': ['luminosity', 'Teff', 'gravity', 'radius']}
    )
    return evol_grid
