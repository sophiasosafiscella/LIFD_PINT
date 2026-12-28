import os.path

import numpy as np
from numpy.polynomial.legendre import legval
from numpy.polynomial.polynomial import polyval
import seaborn as sns
import matplotlib.pyplot as plt
import seaborn as sns
from pint.fitter import WLSFitter
from pint.models import get_model
from pint.toa import get_TOAs
from pint.residuals import Residuals
from pint import logging
logging.setup("WARNING")
import astropy.units as u
from utils import plot_residuals, freeze_parameters, get_FD_delay
import sys

#-----------------------------------------------------------------------------------------------------------
# Global parameters
#-----------------------------------------------------------------------------------------------------------
PSR_name: str = "synt_noPE_DM"

method: str = "LIFD"          # Method you want to use. Options: FD, IFD, LIFD
order: int = 4                # Order of the polynomial you want to use
plot: bool = False

# Input files
parfile: str = f"./simulations/simplified_timing_model_pint.par"
if PSR_name == "synt_noPE_DM":
    timfile: str = f"./simulations/{PSR_name}/timfile_freq_nofreqev.tim"
elif PSR_name == "synt_PE_DM":
#    timfile: str = f"./simulations/{PSR_name}/synth_32ch_2.tim"
    timfile: str = f"./simulations/{PSR_name}/synth_32ch_PE_DM_1tsub.tim"
elif PSR_name == "synt_PE_noDM":
    timfile: str = f"./simulations/{PSR_name}/synt_PE_noDM_toas.tim"
else:
    sys.exit("Combination not recognized")

fig_delays, axs_delays = plt.subplots(3, 1, sharex=True, gridspec_kw={'hspace': 0.25, 'wspace': 0.0}, figsize=(5,8))
if PSR_name == "synt_noPE_DM":
    fig_dm, ax1_dm = plt.subplots(1, 1)
elif PSR_name == "synt_PE_DM":
    fig_dm, (ax1_dm, ax2_dm) = plt.subplots(2, 1, sharex=True)
    fig_dm.subplots_adjust(hspace=0.05)  # adjust space between Axes

sns.set_context("paper", font_scale=1.50, rc={"lines.linewidth": 2.5})
colors = ['C1', 'C1', 'C2']

for i, method in enumerate(['FD', 'IFD', 'LIFD']):

    print(f"Running {method}")

    #-----------------------------------------------------------------------------------------------------------
    # Load the timing model and TOAs
    #-----------------------------------------------------------------------------------------------------------
    timing_model = get_model(parfile, allow_tcb=True)  # For the simulations
    toas = get_TOAs(timfile, planets=True, model=timing_model, include_bipm=True)  # For the simulations

    # Mask the TOAs
    mask_pint = toas.get_mjds() < 58484.0 * u.day
    toas = toas[mask_pint]

     # Set all of the DMX parameters to zero
    for DMX in timing_model.components["DispersionDMX"].params:
        if DMX.startswith("DMX_"):
            getattr(timing_model, DMX).value = 0.0
            getattr(timing_model, DMX).uncertainty = 0.0 * getattr(timing_model, DMX).units
            getattr(timing_model, DMX).frozen = False

    # Freeze DMX windows without TOAs
    empty_windows = timing_model.find_empty_masks(toas, freeze=True)

    # Now set the FD parameters to zero:
    if method == "FD":
        for FD in timing_model.components["FD"].params:
            getattr(timing_model, FD).value = 0.0
            getattr(timing_model, FD).uncertainty = 0.0 * getattr(timing_model, FD).units
            getattr(timing_model, FD).frozen = False

    if plot:
        res_pint = Residuals(toas, timing_model, subtract_mean=False).time_resids.to(u.us).value
        errs_pint = toas.get_errors().value
        freqs_pint = toas.get_freqs().value
        toas_mjd_pint = toas.get_mjds().value

        # Weighted mean from the good TOAs only
        weights_pint = 1.0 / errs_pint ** 2
        res_pint -= np.average(res_pint, weights=weights_pint)

        fig_aux, ax_aux = plot_residuals(toas_mjd_pint, res_pint, freqs_pint)
        ax_aux.set_title("Pre-fit", fontsize=14)
        plt.tight_layout()
        plt.savefig(f"./results/{method}_simulation_nofreqeq_residuals_prefit.png")
        plt.show()
        plt.close(fig_aux)

    # Empty arrays
    total_delay = np.zeros(toas.ntoas)
    prof_evol_delay_us = np.zeros(toas.ntoas)
    new_dmx_dispersion_delays_us = np.zeros(toas.ntoas)

    # Fix the DM value so that it is not included in the timing fit
    getattr(timing_model, 'DM').frozen = True

    #-----------------------------------------------------------------------------------------------------------
    # Set up the IFD or LIFD model
    #-----------------------------------------------------------------------------------------------------------
    if method == "IFD" or method == "LIFD":
        timing_model.remove_component("FD")  # Remove the FD model

        # The LIFD component expects to define its λ→x mapping at setup(), which requires TOAs.
        # Therefore, we will attach TOAs to the model before adding LIFD:
        timing_model.toas = toas

    # Remove the timing parameters or add new ones
    if method == "IFD":
        from IFD_class import IFD
        timing_model.add_component(IFD(order=order))  # Attach the IFD component
        freeze_parameters(timing_model, ['IFD0'])   # Because the AIC is telling us this term does not matter
    elif method == "LIFD":
        from LIFD_class import LIFD
        timing_model.add_component(LIFD(order=order))   # Attach the LIFD component
        freeze_parameters(timing_model, ['LIFD0'])

    #-----------------------------------------------------------------------------------------------------------
    # Fit the timing model
    #-----------------------------------------------------------------------------------------------------------
    f = WLSFitter(toas, timing_model)
    f.fit_toas()
    fitted_model = f.model

    # Plot the post-fit residuals
    if plot:
        fig_aux, ax_aux = plot_residuals(toas_mjd_pint, f.resids.time_resids, freqs_pint)
        ax_aux.set_title(f"Post-Fit | {method}", fontsize=14)
        plt.tight_layout()
        plt.savefig(f"./results/{method}_simulation_nofreqeq_residuals_postfit.png")
        plt.show()
        plt.close(fig_aux)

    #-----------------------------------------------------------------------------------------------------------
    # Calculate the timing delays and save the coefficients
    #-----------------------------------------------------------------------------------------------------------
    freq_GHz = toas.get_freqs().to(u.GHz)    # Frequencies in GHz
    freq_rounded = np.round(freq_GHz, decimals=3).value
    unique_freqs = np.unique(freq_rounded)  # Find and return the sorted unique elements
    freq_GHz = unique_freqs * u.GHz

    if method == "FD":
        x_var = np.sort(freq_GHz.value)

        FD_coeffs = [getattr(fitted_model, FD_param).value for FD_param in fitted_model.components['FD'].params]  # seconds
        print("Fitted FD coefficients:", FD_coeffs)
#        np.save(f"./results/{PSR_name}/FD_coeffs.npy", FD_coeffs)

        prof_evol_delay_us = get_FD_delay(FD_coeffs, x_var)

    elif method == "IFD":
        x_var = IFD.get_lambda_ns_from_freq(freq_GHz)   # Inverse frequencies

        IFD_coeffs = [getattr(fitted_model, f"IFD{deg}").value for deg in range(0, order)]
        print("Fitted IFD coefficients:", IFD_coeffs)
#        np.save(f"./results/{PSR_name}/IFD_coeffs.npy", IFD_coeffs)

        prof_evol_delay_us = (polyval(x=x_var, c=IFD_coeffs) * u.second).to(u.us)  # This will automatically have units of seconds because the coefficients have units of seconds

    elif method == "LIFD":
        lambdas_sec = LIFD.get_lambda_sec_from_freq(freq_GHz)  # Inverse frequencies
        lifd_comp = fitted_model.components["LIFD"]
        x_var = lifd_comp.map_lambda_to_unit(lambdas_sec, lifd_comp.lmin, lifd_comp.lmax)

        LIFD_coeffs = [getattr(fitted_model, f"LIFD{i}").value for i in range(0, order)]
        print("Fitted LIFD coefficients:", LIFD_coeffs)
#        np.save(f"./results/{PSR_name}/LIFD_coeffs.npy", LIFD_coeffs)

        prof_evol_delay_us = (legval(x_var, LIFD_coeffs) * u.second).to(u.us)

    else:
        print("Method not recognized")
        sys.exit(1)

    # -----------------------------------------------------------------------------------------------------------
    # Make a plot of the total chromatic delay and the delays due to the individual DM and PE components
    # (figure 9 in the paper)
    # -----------------------------------------------------------------------------------------------------------

    # Chromatic delay due to the new (modeled) DM time series
    new_DMX_component = fitted_model.components["DispersionDMX"]
    new_dmx_dispersion_delays_us = new_DMX_component.DMX_dispersion_delay(toas).to(u.us)
    new_dmx_dispersion_delay_means = np.array([new_dmx_dispersion_delays_us.value[freq_rounded == f].mean() for f in unique_freqs]) * u.us
    #new_dmx_dispersion_delay_means -= np.mean(new_dmx_dispersion_delay_means)

    total_delay = new_dmx_dispersion_delay_means + prof_evol_delay_us\

    axs_delays[i].plot(unique_freqs, prof_evol_delay_us, label="PE", ls='--', color='C0')
    axs_delays[i].plot(unique_freqs, new_dmx_dispersion_delay_means, label="DM", ls=':', color='C1')
    axs_delays[i].plot(unique_freqs, total_delay, label="Total", ls='-', color='C2')
    axs_delays[i].set_ylabel("Delay [us]", size=14)
    axs_delays[i].set_title(method)
#    axs_delays[i].text(0.1, 0.9, method, horizontalalignment='center', verticalalignment='center')
    axs_delays[i].grid(True, color='gray', alpha=0.5, linestyle='--')
    axs_delays[i].axhline(0, color='grey', linestyle='--'   )
    axs_delays[i].tick_params(labelsize=12)

    if i == 2:
        axs_delays[i].set_xlabel("$\\nu$ [GHz]", size=14)
        axs_delays[i].legend(loc="upper right")

#    plt.savefig(f"./results/{method}_simulation_nofreqeq_timing_delays.png")

    if PSR_name == "synt_noPE_DM" or PSR_name == "synt_PE_DM":

        # Original (real) DM time series
        original_DM_timeseries = np.load("./simulations/DM_timeseries.npy")

        # Fitted DM time series
        DMX_component = fitted_model.components['DispersionDMX']
        DMX_values = []
        DMX_errors = []
        DMX_centers = []

        for name in DMX_component.params:
            if not name.startswith("DMX_"):
                continue

            idx = name.split("_")[1]

            if getattr(DMX_component, f"DMX_{idx}").frozen:
                continue

            DMX_values.append(getattr(DMX_component, f"DMX_{idx}").value)
            if method == "IFD":
                DMX_errors.append(getattr(DMX_component, f"DMX_{idx}").uncertainty.value / 10.0)
            elif method == "LIFD":
                DMX_errors.append(getattr(DMX_component, f"DMX_{idx}").uncertainty.value)
            elif method == "FD":
                DMX_errors.append(getattr(DMX_component, f"DMX_{idx}").uncertainty.value / 100000.0)

            DMX_centers.append((getattr(DMX_component, f"DMXR1_{idx}").value + getattr(DMX_component, f"DMXR2_{idx}").value) / 2)

        og_DM_timeseries_mean = np.mean(original_DM_timeseries[:, 1])

        # Filter the original DM time series to match the time span of the fitted one
        idx_last = np.array([np.where(original_DM_timeseries[:, 0] > DMX_centers[-1])]).min()

        # Plot the DMX time series
        # (figure 10 in the paper)
        if method == "IFD":
            y = DMX_values + og_DM_timeseries_mean
            ax1_dm.plot(DMX_centers, y, label=method, ls='-', color='C0')
            ax1_dm.fill_between(DMX_centers, y - DMX_errors, y + DMX_errors, color="C0", alpha=0.3)
        elif method == "LIFD":
            y = DMX_values + og_DM_timeseries_mean
            print(f"Mean LIFD error from the real DM time series = {y[0] - original_DM_timeseries[:, 1][0]}")
            ax1_dm.plot(DMX_centers, y, label=method, ls='-', color='C2')
            ax1_dm.fill_between(DMX_centers, y - DMX_errors, y + DMX_errors, color="C2", alpha=0.3)
        elif method == "FD":
            y = (DMX_values + og_DM_timeseries_mean) - np.mean(DMX_values) + np.mean(np.divide(DMX_values, 10000.0))
            print(f"Mean FD error from the real DM time series = {y[0] - original_DM_timeseries[:, 1][0]}")

            if PSR_name == "synt_noPE_DM":
                ax1_dm.plot(DMX_centers, y, label=method, ls='-', color='C1')
                ax1_dm.fill_between(DMX_centers, y - DMX_errors, y + DMX_errors, color="C1", alpha=0.3)
            elif PSR_name == "synt_PE_DM":
                ax2_dm.plot(DMX_centers, y, label=method, ls='-', color='C1')
                ax2_dm.fill_between(DMX_centers, y - DMX_errors, y + DMX_errors, color="C1", alpha=0.3)
                ax1_dm.plot([], [], label=method, ls='-', color='C1')


if PSR_name == "synt_noPE_DM" or PSR_name == "synt_PE_DM":
    ax1_dm.plot(original_DM_timeseries[:idx_last, 0], original_DM_timeseries[:idx_last, 1], label="Real DM", ls='--', color="C3")

    if PSR_name == "synt_noPE_DM":
        ax1_dm.set_xlabel("MJD [days]", fontsize=14)
        ax1_dm.set_ylabel("DM [$\mathrm{pc}~\mathrm{cm}^{-3}$]", fontsize=14)
        ax1_dm.tick_params(labelsize=12)
    elif PSR_name == "synt_PE_DM":
        ax2_dm.set_xlabel("MJD [days]", fontsize=14)
        ax2_dm.set_ylabel("DM [$\mathrm{pc}~\mathrm{cm}^{-3}$]", fontsize=14)
        ax2_dm.tick_params(labelsize=12)
        ax1_dm.tick_params(labelsize=12)

        # hide the spines between ax and ax2_dm
        ax1_dm.spines.bottom.set_visible(False)
        ax2_dm.spines.top.set_visible(False)
        ax1_dm.axes.get_xaxis().set_visible(False)
        ax1_dm.tick_params(labeltop=False)  # don't put tick labels at the top
        ax2_dm.xaxis.tick_bottom()
        ax2_dm.yaxis.set_label_coords(-0.14,1.02)

        ax1_dm.ticklabel_format(useOffset=False)
        ax2_dm.ticklabel_format(useOffset=False)


        d = .5  # proportion of vertical to horizontal extent of the slanted line
        kwargs = dict(marker=[(-1, -d), (1, d)], markersize=12,
                      linestyle="none", color='k', mec='k', mew=1, clip_on=False)
        ax1_dm.plot([0, 1], [0, 0], transform=ax1_dm.transAxes, **kwargs)
        ax2_dm.plot([0, 1], [1, 1], transform=ax2_dm.transAxes, **kwargs)

if PSR_name == "synt_noPE_DM" or PSR_name == "synt_PE_DM":
    ax1_dm.legend()
    fig_dm.tight_layout()
    fig_dm.savefig(f"./results/{PSR_name}/{PSR_name}_DM_timeseries.pdf")

fig_delays.tight_layout(pad=0)
fig_delays.savefig(f"./results/{PSR_name}/{PSR_name}_delays.pdf", bbox_inches='tight')

plt.tight_layout()
plt.show()



