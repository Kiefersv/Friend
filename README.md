Welcome Friend
=================

This small module allows you to convert brown dwarf age and flux measurements to masses based on evolutionary models. Currently, the following models are supported:
 - Sonora Diamondback: [Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ad71d5), [Data](https://zenodo.org/records/12735103)
 - Sonora Red Diamondback: [Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ae1015), [Data](https://zenodo.org/records/17343710)
 - Sonora Flame Skimmer: [Paper](https://arxiv.org/abs/2608.06454), [Data](https://zenodo.org/records/20030439)


Install and Quick Start
-----------
To install this friendly module, use:
```
git clone https://github.com/Kiefersv/Friend.git
cd Friend
pip3 install -e .
```

To use this friendly module to estimate masses, here some quick examples:
```
import numpy as np
from friend import Friend

# This is how your data could look like:
data = np.asarray([
    # Age, Age error, Flux, Flux error
    [ 3.9, 0.1,       270,  2.7],  # Planet A
    [ 1.9, 0.1,       140,  1.4],  # Planet B
])
age = data.T[0]
age_error = data.T[1]
flux = data.T[2]
flux_error = data.T[3]

# Initialise Friend with the Sonora Diamondback model and the LSST filter.
fr = Friend('Sonora-Diamondback', 'LSST/LSST.r')

# A simple mass estimate can be found through:
mass_no_error = fr.mass_estimate(age, flux)

# If you want errors as well, you can use
mass_with_error = fr.mass_estimate_with_error(
    age, age_error, flux, flux_error
)
# 
```

Choosing Models
---------------
There are two things to consider when choosing a model. First, which model family to use (e.g. Sonora Diamondback, Sonora Flame Skimmer, etc.). Second, the parameters within a model grid. Most evolutionary grids span a range of possible planetary configurations. Currently supported (if the evolution model includes them) are:
- metallicity (mh)
- C/O ratio (co)
- Eddy diffusion coefficient (kzz) - Flame Skimmer only
- Cloud settling efficiency (fsed) - Diamondback and Red-Diamondback only
- Type of model used (name) - Diamondback only

Default values are set automatically when a specific evolutionary model is initialised via its tag (e.g. Friend('Sonora-Diamondback'))

Calculating your own Flux Grid
------------------------------
Currently, all LSST filter are precalculated and ready to use. If you want to use another instrument, you can produce your own photometric flux dataset and use this instead. To do this, you need to download the spectra files from the original models. Then you can calculate the new datasets like:
```
# set the filter you want from the SVO database
fr.add_filter('JWST/NIRISS.F115W')

# add the flux grid to your files
fr.add_flux_grid(
    grid='Sonora-Diamondback', folder='../sonora', file_name='Sonora_Diamondback_JWST_F115'
 )
```
Once the grids are calculated, you can load them in:
```
fr.load_flux_grid('Sonora_Diamondback_JWST_F115')
```
The same is true for evolutionary models. However, there is no real need to re-calculate the already available grids. If you want to a new evolutionary model, take a look at the readin.py file and create a function similar to what you find there. If you do so, please push these additions to this library since it will help others to benefit from your work!

Creating Fake Data
------------------
To create a fake data set you can use the produce_fake_data function. At its core, you can simply run:
```
nr_of_fake_brown_dwarfs = 100
fake_brown_dwarf_array = fr.produce_fake_data(nr_of_fake_brown_dwarfs)
```
This will produce a numpy array with 100 fake brown dwarfs. However, it is recommended to use more settings to create a dataset to your liking:
```
# Friend comes with predefined mass functions
mass_function = fr.predefined_mass_functions('Kirkpatrick_2024')

# Define the upper and lower limits for your sample
minimum_mass = 20       # In Mjup
maximum_mass = 80       # in Mjup
minimum_age = 0.1       # In Gyr
maximum_age = 10        # in Gyr
minimum_distance = 2    # in pc
maximum_distance = 300  # in pc

# define the expected measurmenet error
mass_error = 0.1      # in Mjup
age_error = 0.1       # in Gyr
distance_error = 0.1  # in pc
flux_error = 3        # in erg/s/cm2/AA

# If you suspect an underlying distribution, define it! Here is the example 
# for a production rate of brown dwarfs that increases linearly over time. 
# While this is technically a PDF, it does not need to be normalised, as this 
# is done internally.
def age_function(age):
    return 1 + 3 * age / 10

# sample parameters
nr_of_fake_brown_dwarfs = 100
flux_limit = 100         # Planets with lwoer flux values are excluded
pdf_sampling = 10000     # how well the error is sampled
file_name = 'Fake_Data'  # file to store the fake data set

fake_brown_dwarf_array = fr.produce_fake_data(
    nr_of_fake_brown_dwarfs, file_name=file_name, pdf_sampling=pdf_sampling, 
    flux_lim=flux_limit, flux_error=flux_error, mass_function=mass_function, 
    min_mass=minimum_mass, max_mass=maximum_mass, mass_error=mass_error,
    age_function=age_function, min_age=minimum_age, max_age=maximum_age, 
    age_error=age_error, min_distance=minimum_distance, 
    max_distance=maximum_distance, distance_error=distance_error
)

```

Error Diagnostics
-----------------
Friend includes several quality of life functions that help you handle the data. When given the planet's names (planet_names) the mass estimation with errors will produce diagnostic plots showing the quality of the fit. This is highly recommended since the quality of fit can vary and might not be sufficiently accurate at the edges of the evolutionary model.

```
# Give planet_names to automatically produce diagnostic plots
mass_with_error = fr.mass_estimate_with_error(
    age, age_error, flux, flux_error, planet_names=['Planet A', 'Planet B']
)
```
