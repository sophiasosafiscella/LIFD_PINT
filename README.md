# LIFD_PINT
Repository for the codes used in the paper "The NANOGrav 15 yr Dataset: Modified Functional Forms for Profile-Evolution Time Delays in Pulsar Timing Models"

## Input Data
The input data for these scripts are:
- The TOA (.tim) and parameter (.par) files, and 1-dimensional templates from the NANOGrav 9-, 11-, 12.5-, and 15-year data sets, which can be downloaded from NANOGrav's respective repositories. For example, the NANOGrav 15-year datasetis available from https://zenodo.org/records/16051178.
- The pulsars' `.ff` files (containing the time- and frequency-resolved pulse profiles).
- The simulated pulse profiles and resulting TOAs.

Due to storage contrains, the last two items are not included in this repository, but we are happy to provide them upon request at the corresponding author's email (sophia.sosa@nanograv.org).

## Scripts

### PINT classes
The new PE models are implemented into new `PINT` classes in the files `IFD_class.py` and `LIFD_class.py`.

### Analysis
The main scripts to run the analysis are:
- `recalculate_DM.py` - finds the optimal DM for a pulsar using S/N maximization with the Brent algorithm. It requires the pulsar's `.ff` files/
- `6_fit_PE_models.py` - Fits three chromatic (frequency-dependent) profile-evolution delay models (FD, IFD, LIFD) to the same dataset, and produces a comparison plot of the recovered profile-evolution delay vs. observing
frequency for all three. The input data are the `.tim` and `.par` files.
- `9_10_fit_simulations.py` - Same as the previous script, but the input data are the `.tim` and `.par` files of the simulated datasets.

### Plotting scripts
Once the FD/IFD/LIFD models have been fitted using real/simualated data, the PE delay curves and DMX timeseries of the resulting models can be plotted using the scripts in the `simulations` folder. The number preceding the name of each script corresponds to the figure number in the paper.