"""
Friend is your happy little helper to get Brown Dwarf masses from age and
flux measurements.

Author: Sven Kiefer
E-mail: kiefersv.mail 'at' gmail 'dot' com
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pyphot.svo import get_pyphot_filter

# all readin functions can be found in the readin.py file
from .readin import (_read_evol_sonora_diamondback, _read_spectra_sonora_diamondback,
                    _read_evol_sonora_red_diamondback, _read_evol_sonora_flame_skimmer,
                    _read_spectra_sonora_flame_skimmer)

class Friend:
    """
    Friend is a helper to convert age and flux measurement of Brown dwarf to masses. To
    do so, it uses evolution models like Sonora. Internally, all quantities have the
    following units:
       - mass: Jupiter mass
       - radius: Jupiter radius
       - age: Gyr
       - distance (dist): pc
       - flux: erg/s/cm2/AA
       - Teff: K
       - gravity: cm2/s
       - metallicity (mh): log relative to solar (solar = 0)
       - carbon to oxygen ratio (co): relative to solar (solar = 1)
       - fsed: unitless

    The most important functions in this class are:
      - mass_estimate
      - mass_estimate_with_error
    Which will allow you to get masses from ages and fluxes, which is the main reason
    this class was written. Another useful function is:
      - produce_fake_data
    """

    # ===================================================================================
    #  Initialisation
    # ===================================================================================

    def __init__(self, grid=None, lsst_filter=None):
        """
        Constructor, if you want to use precalculated data, use grid and lsst_filter.
        If you want to laod in your own data, just keep them None.

        Parameters
        ----------
        grid : str
            Name of the evolution and spectral grid to use. Options are:
              - 'Sonora-Diamondback'
              - 'Sonora-Red-Diamondback'
              - 'Sonora-Flame-Skimmer'
        lsst_filter : str
            Name of LSST filter to use. Options are:
              - 'LSST/LSST.u' or short 'u'
              - 'LSST/LSST.g' or short 'g'
              - 'LSST/LSST.r' or short 'r'
              - 'LSST/LSST.i' or short 'i'
              - 'LSST/LSST.z' or short 'z'
              - 'LSST/LSST.y' or short 'y'
        """

        # Default LSST filter is r
        self.filter = get_pyphot_filter('LSST/LSST.r')
        end = 'r'

        # Path to default data location
        tp = os.path.dirname(__file__) + '/data/'
        if lsst_filter is not None:
            end = '_' + lsst_filter[-1]

        # Default setups available
        if grid is None:
            df = ['default', 0, 0, 0, 1]
            self.flux_grid = None
            self.evol_grid = None
        elif grid == 'Sonora-Diamondback':
            df = ['hybrid', 2, 0, 0, 1]
            self.load_flux_grid(tp + 'Sonora_Diamondback_' + end)
            self.load_evolution_grid(tp + 'Sonora_Diamondback_evolution')
        elif grid == 'Sonora-Red-Diamondback':
            # The Sonora Red Diamondback model uses the same spectra as Diamondback
            df = ['hybrid', 2, 0, 0, 1]
            self.load_flux_grid(tp + 'Sonora_Diamondback_' + end)
            self.load_evolution_grid(tp + 'Sonora_Red_Diamondback_evolution')
        elif grid == 'Sonora-Flame-Skimmer':
            df = ['default', 0, 7, 0, 1]
            self.load_flux_grid(tp + 'Sonora_Flame_Skimmer_' + end)
            self.load_evolution_grid(tp + 'Sonora_Flame_Skimmer_evolution')
        else:
            raise ValueError('Grid not recognized: ' + str(grid))

        # assign default values
        self.name, self.fsed, self.kzz, self.mh, self.co = df

    # ===================================================================================
    #  Core functionalities
    # ===================================================================================

    def mass_estimate(self, age, flux, fsed=None, mh=None, co=None, kzz=None, name=None):
        """
        Estimate mass of brown dwarf from evolution model. This function inverts the
        luminosity calculation from these models.

        Parameters
        ----------
        age : np.ndarray
            Measured ages given in Gyr
        flux : np.ndarray
            Measured fluxes given in erg/s/cm2/AA
        fsed : float, optional
            Cloud settling efficiency of the evolution model
        mh : float, optional
            Metallicity of the evolution model
        co : float, optional
            C/O ratio of the evolution model
        kzz : float, optional
            log10(Kzz) of the evolution model
        name : str, optional
            Name of the evolution model scheme

        Return
        ------
        mass_estimate : np.ndarray
            Mass estimate for each age/flux data point
        """

        # ==== Initialisation
        self.set_inputs(fsed, mh, co, kzz, name)
        # make sure inputs are numpy arrays
        age = np.asarray(age)
        flux = np.asarray(flux)

        # ==== Read out and interpolate necessary model data
        # Evolutionary track
        pe = self.evol_grid.sel(
            name=self.name, co=self.co, mh=self.mh, fsed=self.fsed
        ).interp(
            age=xr.DataArray(age, dims=["points",])
        )
        # Fluxes from models
        mass = pe['mass'].values
        t = pe.sel(data='Teff')['params'].values
        g = pe.sel(data='gravity')['params'].values
        result = self.flux_grid.sel(
            co=self.co, mh=self.mh, kzz=self.kzz, fsed=self.fsed
        ).interp(
            gravity=xr.DataArray(g, dims=["mass", "points"], coords={'mass': mass}),
            Teff=xr.DataArray(t, dims=["mass", "points"], coords={'mass': mass})
        )
        # remove nan values from flux and masses to allow interpolation
        vals = np.nan_to_num(result['flux'].values)

        # ==== interpolate to find the mass
        # find upper boundary mass (also works with a bunch of 0 in front)
        idp = np.clip(np.argmax(vals >= flux[None, :], axis=0), 1, vals.shape[0] - 1)
        idm = idp-1  # lower boundry
        i = np.arange(vals.shape[1])  # array used for interpolation syntax
        # linear interpolation in each coordinate simultaneously
        res = (mass[idm] + (flux - vals[idm, i]) *
               (mass[idp] - mass[idm]) / (vals[idp, i] - vals[idm, i]))
        # handle infinity values
        res = np.nan_to_num(res, posinf=np.nan, neginf=np.nan)

        # ==== Done
        return res

    def mass_estimate_with_error(self, age, error_age, flux, error_flux, fsed=None,
            mh=None, co=None, kzz=None, name='hybrid', mc_samples=10000,
            planet_names=None, file_name=None):
        """
        Estimate mass of brown dwarfs from evolution model including errors. This function
        inverts the luminosity calculation from these models. Errors are estimated using
        Monte-Carlo error estimation.

        Parameters
        ----------
        age : np.ndarray
            Measured ages given in Gyr
        error_age : np.ndarray
            Error of each age measurement in Gyr
        flux : np.ndarray
            Measured fluxes given in erg/s/cm2/AA
        error_flux : np.ndarray
            Error of each flux measurement in erg/s/cm2/AA
        fsed : float, optional
            Cloud settling efficiency of the evolution model
        mh : float, optional
            Metallicity of the evolution model
        co : float, optional
            C/O ratio of the evolution model
        kzz : float, optional
            log10(Kzz) of the evolution model
        name : str, optional
            Name of the evolution model scheme
        mc_samples : int, optional
            Number of mc_samples drawn to estimate error
        planet_names : list, optional
            Name of each planet in the sample. If given, this function also produces
            diagnostic plots.
        file_name : str, optional
            If given, output is also saved in a .dat file

        Return
        ------
        mass_estimate : np.ndarray
            Mass estimate for each age/flux data point given in:
            [median mass, lower limit mass, upper limit mass]
        """

        # ==== Initialisation
        self.set_inputs(fsed, mh, co, kzz, name)
        #  make sure inputs are numpy arrays
        age = np.asarray(age)
        er_age = np.asarray(error_age)
        flux = np.asarray(flux)
        er_flux = np.asarray(error_flux)
        # prepare output array
        mass = np.zeros((len(age), 3))

        # ==== Perform random sampling and error estimation
        for l, _ in enumerate(age):
            print(f'\rProgress: {100*l/len(age):05.2f}%', end='')
            # draw random age and flux values according to error given
            ag = np.maximum(np.random.normal(age[l], er_age[l], mc_samples), 0)
            fl = np.maximum(np.random.normal(flux[l], er_flux[l], mc_samples), 0)
            # get mass estimate of each sample drawn
            ma = self.mass_estimate(
                ag, fl, fsed=self.fsed, mh=self.mh, co=self.co, kzz=self.kzz,
                name=self.name
            )
            # get center estimate of best fit age and flux (only used for diagnostics)
            m_center = self.mass_estimate(
                [age[l]], [flux[l]], fsed=self.fsed, mh=self.mh, co=self.co,
                kzz=self.kzz, name=self.name
            )
            # get median, lower, and upper limit
            m_median = np.nanmedian(ma)
            m_lower, m_upper = np.nanpercentile(ma, [50-34.13, 50+34.13])
            mass[l] = [m_median, m_lower, m_upper]

            # ==== Create Diagnostic plot
            if planet_names is not None:
                plt.figure()
                plt.hist(ma, bins=100, color='gray')
                plt.axvline(m_center, color='red', label='center')
                plt.axvline(m_median, color='k', ls=':', label='median')
                plt.axvline(m_lower, color='k', ls='--', label=r'1$\sigma$ lower')
                plt.axvline(m_upper, color='k', ls='--', label=r'1$\sigma$ upper')
                plt.title(planet_names[l] + f' has M = {m_median:.4}' + r'$_{-' +
                          f'{m_median - m_lower:.4}' + r'}^{+' +
                          f'{m_upper-m_median:.4}' + r'}$')
                plt.legend()
                plt.savefig('diag_plot_' + planet_names[l] + '.png')
                plt.show()

        # ==== If file_name is given, save the results as .dat file
        if file_name is not None:
            with open(file_name, 'w') as f:
                f.write('Planet Name, Age [Gyr], Age Error [Gyr], Flux [erg/cm2/s/AA], '
                        'Flux Error [erg/cm2/s/AA], Mass [Mjup], Mass lower limit [Mjup], '
                        'Mass upper limit [Mjup] \n')
                for i, _ in enumerate(age):
                    # Use generated names
                    if planet_names is not None:
                        f.write(planet_names[i] + ', ' +
                                str(age[i])+ ', ' + str(er_age[i]) + ', ' +
                                str(flux[i]) + ', ' + str(er_flux[i]) + ', ' +
                                str(mass[i, 0]) + ', ' + str(mass[1, 1]) + ', ' +
                                str(mass[i, 2]) + '\n')
                    # use input names
                    else:
                        f.write('Planet_' + str(i) + ', ' +
                                str(age[i])+ ', ' + str(er_age[i]) + ', ' +
                                str(flux[i]) + ', ' + str(er_flux[i]) + ', ' +
                                str(mass[i, 0]) + ', ' + str(mass[1, 1]) + ', ' +
                                str(mass[i, 2]) + '\n')

        # ==== Done :D
        return mass

    # ===================================================================================
    #  Data handling functions
    # ===================================================================================

    def add_filter(self, lsst_filter):
        """
        Add a pyphot filter.

        Parameters
        ----------
        lsst_filter : str
            LSST filter name
        """
        self.filter = get_pyphot_filter(lsst_filter)

    def load_flux_grid(self, grid_file):
        """
        Load previously calculated flux grid.

        Parameters
        ----------
        grid_file : str
            Name of the netcdf xarray datafile
        """
        self.flux_grid = xr.open_dataset(grid_file + '.nc')
        return self.flux_grid

    def load_evolution_grid(self, evolution_file):
        """
        Load previously calculated evolution grid.

        Parameters
        ----------
        evolution_file : str
            Name of the netcdf xarray datafile
        """
        self.evol_grid = xr.open_dataset(evolution_file + '.nc')
        return self.evol_grid

    def add_flux_grid(self, grid, folder, file_name=None):
        """
        Read in spectra files and calculate photometric fluxes.

        Parameters
        ----------
        grid : str
            Name of the spectra grid to be read in. Currently supported:
              - 'Sonora-Diamondback'
              - 'Sonora-Flame-Skimmer'
        folder : str
            Path to the spectra files
        file_name : str, optional
            Name of the file to store the xarray dataset containing the
            photometric flux values.

        Return
        ------
        flux_grid : xarray.DataSet
            Data set containing the flux values form the grid
        """

        # ==== Read in and apply photometric filter
        if grid == 'Sonora-Diamondback':
            self.flux_grid = _read_spectra_sonora_diamondback(folder, self.filter)
        elif grid == 'Sonora-Flame-Skimmer':
            self.flux_grid = _read_spectra_sonora_flame_skimmer(folder, self.filter)
        else:
            raise ValueError('Grid not supported: ' + grid)

        # ==== Save and output
        if file_name is not None:
            self.flux_grid.to_netcdf(file_name + '.nc')
        return self.flux_grid

    def add_evolution_model(self, grid, folder, file_name=None):
        """
        Read in spectra files and calculate photometric fluxes.

        Parameters
        ----------
        grid : str
            Name of the evolution model grid to be read in. Currently supported:
              - 'Sonora-Diamondback'
              - 'Sonora-Red-Diamondback'
              - 'Sonora-Flame-Skimmer'
        folder : str
            Path to the spectra files
        file_name : str, optional
            Name of the file to store the xarray dataset containing the
            photometric flux values.

        Return
        ------
        evolution_grid : xarray.DataSet
            Data set containing the evolutionary values form the grid
        """
        # ==== Read in of evolutionary models
        if grid == 'Sonora-Diamondback':
            self.evol_grid = _read_evol_sonora_diamondback(folder)
            self.default_evol_model = 'hybrid'
        elif grid == 'Sonora-Red-Diamondback':
            self.evol_grid = _read_evol_sonora_red_diamondback(folder)
            self.default_evol_model = 'default'
        elif grid == 'Sonora-Flame-Skimmer':
            self.evol_grid = _read_evol_sonora_flame_skimmer(folder)
            self.default_evol_model = 'default'
        else:
            raise ValueError('Grid not supported: ' + grid)

        # ==== Save and output
        if file_name is not None:
            self.evol_grid.to_netcdf(file_name + '.nc')
        return self.evol_grid

    def set_inputs(self, fsed=None, mh=None, co=None, kzz=None, name=None):
        """
        Generalised function to set model parameters and check if models
        are available.

        Parameters
        ----------
        fsed : float, optional
            Cloud settling efficiency of the evolution model
        mh : float, optional
            Metallicity of the evolution model
        co : float, optional
            C/O ratio of the evolution model
        kzz : float, optional
            log10(Kzz) of the evolution model
        name : str, optional
            Name of the evolution model scheme
        """

        # ==== If a new value is given, replace the old one
        if fsed is not None: self.fsed = fsed
        if mh is not None: self.mh = mh
        if co is not None: self.co = co
        if kzz is not None: self.kzz = kzz
        if name is not None: self.name = name

        # ==== check if models and spectra available
        if self.flux_grid is None:
            raise ValueError("No fluxes available. Have you forgotten to run "
                             "load_spectra_grid?")
        if self.evol_grid is None:
            raise ValueError("No evolution models available. Have you forgotten "
                             "to run load_evol_grid?")

    # ===================================================================================
    #  Analytic Functions
    # ===================================================================================

    def predefined_mass_functions(self, name):
        """
        Predefined mass functions from various sources.

        Parameters
        ----------
        name : str
            Name of the mass function. Currently available are:
              - 'Chabrier_2003'
              - 'Kirkpatrick_2024'

        Return
        ------
        mass_function : function
            The PDF of the mass distribution.

        """
        ms_to_mj = 1047.57  # convertion factor solar to jupiter mass

        if name == 'Chabrier_2003':
            # Citation: https://iopscience.iop.org/article/10.1086/376392
            def mass_function(m):
                ms = m / ms_to_mj  # convert to solar mass
                out = np.zeros_like(m)  # output array for vectorisation
                um = ms > 1  # Upper mass limit
                out[um] = 0.0443/np.log(10) * (ms[um])**(-2.3)
                lm = ms <= 1  # Lower mass limit
                out[lm] = (0.158/ms[um]/np.log(10) * np.exp(-(np.log10(ms[um]) -
                           np.log10(0.079))**2/2/0.69**2))
                return out  # and done

        elif name == 'Kirkpatrick_2024':
            # Citation: https://iopscience.iop.org/article/10.3847/1538-4365/ad24e2
            def mass_function(m):
                ms = m / ms_to_mj  # convert to solar mass
                out = np.zeros_like(m)  # output array for vectorisation
                mask = ms > 0.55  # upper limit
                out[mask] = 0.015*(ms[mask])**2.3
                mask = (0.22 < ms) * (ms <= 0.55)  # middel sector
                out[mask] = 0.0273*(ms[mask])**1.3
                mask = (0.05 < ms) * (ms <= 0.22)  # middel sector
                out[mask] = 0.134*(ms[mask])**0.25
                mask = ms <= 0.05  # lower limit
                out[mask] = 0.0469*(ms[mask])**0.6
                return out  # and done

        else:
            raise ValueError('Unknown mass function: ' + name)

        return mass_function

    def produce_fake_data(self, nr_planets, fsed=None, mh=None, co=None, kzz=None,
            name=None, file_name=None, pdf_sampling=100000, flux_lim=0, flux_error=0,
            mass_function=None, min_mass=0.5, max_mass=80, mass_error=0,
            age_function=None, min_age=0.002, max_age=13, age_error=0,
            distance_function=None, min_distance=2, max_distance=1000, distance_error=0):
        """
        Produce a sample of fake brown dwarfs. The sample can be set by giving a mass
        function, age function, and distance function, and their corresponding boundaries.

        Parameters
        ----------
        nr_planets : int
            Number of fake planets being set up
        fsed : float, optional
            Cloud settling efficiency of the evolution model
        mh : float, optional
            Metallicity of the evolution model
        co : float, optional
            C/O ratio of the evolution model
        kzz : float, optional
            log10(Kzz) of the evolution model
        name : str, optional
            Name of the evolution model scheme
        file_name : str, optional
            If given, the fake planets are saved in a .csv file.
        pdf_sampling : int, optional
            Number of steps between min and max of each function to generate CDF.
            This will determine the resolution of mass, age, and distance sampling.
        flux_lim : float, optional
            Lower limit for the flux, all random samples below are discarded.
        mass_function : function, optional
            A function that takes a mass and returns the probability to find a brown
            dwarf at this mass. Default is a linear distribution between the minimum
            and maximum value.
        min_mass : float, optional
            Minimum mass to sample mass function
        max_mass : float, optional
            Maximum mass to sample mass function
        mass_error : float, optional
            1 sigma error bar for the mass
        age_function : function, optional
            A function that takes an age and returns the probability to find a brown
            dwarf at this age. Default is a linear distribution between the minimum
            and maximum value.
        min_age : float, optional
            Minimum age to sample age function
        max_age : float, optional
            Maximum age to sample age function
        age_error : float, optional
            1 sigma error bar for the age
        distance_function : function, optional
            A function that takes a distance and returns the probability to find a brown
            dwarf at this distance. Default is a linear distribution between the minimum
            and maximum value.
        min_distance : float, optional
            Minimum distance to sample distance function
        max_distance : float, optional
            Maximum distance to sample distance function
        distance_error : float, optional
            1 sigma error bar for the distance

        Return
        ------
        fake planets : np.ndarray
            Information about fake planets in form:
            ['mass', 'age', 'distance', 'temperature', 'gravity', radius']
        """

        # ==== initialisation
        self.set_inputs(fsed, mh, co, kzz, name)
        # default functions if no function is given
        if mass_function is None:  # uniform mass distribution
            mass_function = lambda x: np.ones_like(x) / (max_mass - min_mass)
        if distance_function is None:  # spherically uniform distance distribution
            distance_function = lambda x: (3 * x**2)/(max_distance**3 - min_distance**3)
        if age_function is None:  # uniform age distribution
            age_function = lambda x: np.ones_like(x) / (max_age - min_age)

        # ==== random draw in each function
        funcs = [mass_function, age_function, distance_function]
        minn = [min_mass, min_age, min_distance]
        maxx = [max_mass, max_age, max_distance]
        errors = [mass_error, age_error, distance_error]
        res = np.zeros((len(funcs), 2, nr_planets))
        for i, func in enumerate(funcs):
            # pick random values
            rn = np.random.uniform(0, 1, nr_planets)
            err = np.random.normal(0, errors[i], nr_planets)
            # get cdf
            valeus = np.linspace(minn[i], maxx[i], pdf_sampling)
            cdf = np.cumsum(func(valeus))
            cdf /= cdf[-1]  # normalise
            # sample values
            M_samples = np.interp(rn, cdf, valeus)
            res[i, 0] = np.maximum(M_samples, 0)
            res[i, 1] = err
        # set the values needed for model calculation
        masses, ages, distances = res[0, 0], res[1, 0], res[2, 0]

        # ==== Calculate dependent variables
        result = self.evol_grid.sel(
            name=self.name, mh=self.mh, fsed=self.fsed, co=self.co
        ).interp(
            mass=xr.DataArray(masses, dims="points"),
            age=xr.DataArray(ages, dims="points"),
        )
        temperatures = np.round(result.sel(data='Teff')['params'].values, 0)
        gravities = np.round(result.sel(data='gravity')['params'].values, 0)
        radii = np.round(result.sel(data='radius')['params'].values, 2)
        result = self.flux_grid.sel(
            co=self.co, fsed=self.fsed, mh=self.mh, kzz=self.kzz
        ).interp(
            gravity=xr.DataArray(gravities, dims="points"),
            Teff=xr.DataArray(temperatures, dims="points"),
        )
        # get flux values and prevent nans from non-existing values
        fluxes = np.round(np.nan_to_num(result['flux'].values), 2)

        # ==== Apply errors to values
        masses += res[0, 1]
        ages += res[1, 1]
        distances += res[2, 1]
        # prevent negative values
        masses = np.round(np.maximum(masses, 0), 2)
        ages = np.round(np.maximum(ages, 0), 4)
        distances = np.round(np.maximum(distances, 0), 2)

        # ==== Check if all data have flux values, if not, add some more
        zero_vals = fluxes <= flux_lim
        while zero_vals.sum() > 0:
            nr_of_p = zero_vals.sum()
            # calculate new data
            mpp, app, dpp, tpp, gpp, rpp, fpp = self.produce_fake_data(
                nr_of_p, fsed, mh, co, kzz, name, None, pdf_sampling, flux_lim,
                flux_error, mass_function, min_mass, max_mass, mass_error,
                age_function, min_age, max_age, age_error, distance_function,
                min_distance, max_distance, distance_error
            ).T
            # replace zero values
            masses[zero_vals] = mpp
            ages[zero_vals] = app
            distances[zero_vals] = dpp
            temperatures[zero_vals] = tpp
            gravities[zero_vals] = gpp
            radii[zero_vals] = rpp
            fluxes[zero_vals] = fpp
            # check if any of the new ones are still zero
            zero_vals = fluxes <= 0

        fluxes += np.random.normal(0, flux_error, nr_planets)
        fluxes = np.round(np.maximum(fluxes, 0), 2)

        # ==== Save data if file name is given
        if file_name is not None:
            with open(file_name + '.csv', 'w') as f:
                f.write('Planet Name, Mass [Mjup], Mass Error [Mjup], Age [Gyr], '
                        'Age Error [Gyr], Distance [pc], Distance Error [pc], Teff [K], '
                        'Gravity [cm2/s], Radius [Rjup], Flux [erg/cm2/s/AA], '
                        'Flux Error [erg/cm2/s/AA], \n')
                for i in range(nr_planets):
                    f.write('Planet_' + str(i) + ', ' +
                            str(masses[i])+ ', ' + str(mass_error) + ', ' +
                            str(ages[i]) + ', ' + str(age_error) + ', ' +
                            str(distances[i]) + ', ' + str(distance_error) + ', ' +
                            str(temperatures[i]) + ', ' + str(gravities[i]) + ', ' +
                            str(radii[i]) + ', ' + str(fluxes[i]) + ', ' +
                            str(flux_error) + '\n')

        return np.asarray([masses, ages, distances, temperatures, gravities, radii, fluxes]).T
