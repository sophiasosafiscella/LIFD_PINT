import numpy as np
import pypulse as pyp
from numpy.polynomial.legendre import legval
from glob import glob
import pypulse.utils as u
from matplotlib import pyplot as plt
import seaborn as sns
import astropy.units as units
from tqdm import tqdm
from IFD_class import IFD
from LIFD_class import LIFD
import sys

'''
Make a waterfall plot of the the highest-S/N simulated observation created by injecting
both PE and DM delays.

(figure 8 in the paper)
'''
# Compatibility shim for pypulse with newer NumPy versions.
# pypulse still calls np.trapz(), which was removed in recent NumPy releases.
if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
    np.trapz = np.trapezoid

# pypulse still calls np.in1d(), which was removed in newer NumPy releases.
# np.isin() is the supported replacement.
if not hasattr(np, "in1d") and hasattr(np, "isin"):
    np.in1d = np.isin



def get_FD_delay(FD_params, freqs_GHz):
    """
    Returns a function that provides the timing delays as a function of observing frequency
    """
    FD_params = FD_params[::-1]  # We need to invert the order because np.polyval uses p[0]*x**(N-1)+p[1]*x**(N-2)+...
    FD_params = np.concatenate((FD_params, [0]))  # https://numpy.org/doc/stable/reference/generated/numpy.polyval.html
    FD_func = lambda nu: 1e6 * np.polyval(FD_params, np.log(nu))  # Function that gives the timing delay
    FD_delays = FD_func(freqs_GHz)  * units.us  # nu in GHz, returns values in microseconds
    return FD_delays

def get_IFD_values(coeffs, lambdas_ns):
    '''
    coeffs:     coefficients of the IFD polynomial
    lambdas:    inverse frequencies, in GHz^-1
    '''

    return np.polynomial.polynomial.polyval(x=lambdas_ns, c=coeffs) * units.second


def main():

    psr_name: str = "synt_PE_DM"

    # We need to find which of the ar files has the maximum S/N
    max_snr_file = f"./simulations/synt_PE_DM/files/SIM_82.ar"

    sns.set_style("ticks")
    sns.set_context("paper", font_scale=2.0, rc={"lines.linewidth": 2.5})

    fig, axs = plt.subplots(nrows=2, ncols=2, height_ratios=[1, 3], width_ratios=[3, 1], figsize=(10, 10), sharex='col', gridspec_kw={'wspace':0, 'hspace':0})
    colors = plt.colormaps['Paired'](range(8))[[3, 1, 7]]
#    axs[0].set_title(f"{psr_name}")
    axs[0, 0].set_ylabel("Intensity", fontsize=20)

    # Load and prepare the ar file
    ar = pyp.Archive(max_snr_file, prepare=False, verbose=False)
    nbins = ar.getNbin()
    ar.dedisperse(wcfreq=True)
    ar.pscrunch()
    ar.tscrunch()
    ar.center()

    # Convert the period to microseconds
    period_us = (ar.getPeriod() * units.s).to(units.us)

    # Make the waterfall plot
#    axs[1].set_xlabel("Pulse Phase [bins]")
    axs[1, 0].set_xlabel("Time ($\mu$s)", fontsize=20)
    unit = u.unitchanger(ar.getFrequencyUnit())
    axs[1, 0].set_ylabel("Frequency (%s)" % unit, fontsize=20)
    ax2 = axs[1, 1].twinx()

    # Plot the waterfall
    freq_Mhz = ar.getAxis('F', edges=False) * units.MHz
    data = ar.getData(setnan=0.0)

    # Make sure that freq_Mhz[0] is always the highest frequency and freq_Mhz[-1] is always the lowest.
#    if freq_Mhz[0] < freq_Mhz[-1]:
#        data = np.flipud(data)
#        freq_Mhz = freq_Mhz[::-1]

    # extent[2] is the bottom of the axis, extent[3] is the top
    extent = [0, period_us.value, freq_Mhz[0].value, freq_Mhz[-1].value]
    freq_hz = freq_Mhz.to(units.Hz)
    freq_Ghz = freq_Mhz.to(units.GHz)

    y2min, y2max = 0, ar.getNchan()
#    x2min, x2max = 0, ar.getNsubint()
    axs[1, 0].imshow(data, origin='lower', interpolation='nearest', aspect='auto', cmap='gray', extent=extent, zorder=0)

    ax2.set_ylim(y2min, y2max)
    ax2.set_ylabel("Channel Number", fontsize=20)

    # Integrated pulse profile on the top of the plot
    ar.fscrunch()
    axs[0, 0].plot(np.linspace(0, period_us.value, nbins), ar.getData(), color="black")

    # Actual profile evolution curve
    mean_freq = freq_Mhz.mean().value
    mean_prof = ar.getData()   # Frequency-averaged
    peak_bin_mean = np.argmax(mean_prof)  # Positions of the pulse maxima in phase
    phase_slope: float = -0.15
    PE_curve_bins = peak_bin_mean + phase_slope * (freq_Mhz.value - mean_freq) / 1400.0 * nbins
    PE_curve_time = period_us / nbins * PE_curve_bins

    # FD curve
    FD_coeffs = np.load(f"./simulations/synt_PE_DM/FD_coeffs.npy")
    FD_delays = get_FD_delay(FD_coeffs, freq_Ghz.value)

    # IFD curve
    IFD_coeffs = np.load(f"./simulations/synt_PE_DM/IFD_coeffs.npy") / 1000.0
    lambdas_ns = IFD.get_lambda_ns_from_freq(freq_Ghz)  # Inverse frequencies
    IFD_delays = get_IFD_values(IFD_coeffs, lambdas_ns).to(units.us)

    # LIFD curve
    lambdas = LIFD.get_lambda_sec_from_freq(freq_hz)  # Inverse frequencies
    lmin = lambdas.min()  # lambda_min
    lmax = lambdas.max()  # lambda_max
    x_vals = np.sort(LIFD.map_lambda_to_unit(lambdas, lmin, lmax))  # fixed mapping set in setup()

    # Get the delays calculated by the LIFD polynomial
    LIFD_coeffs = np.load(f"./simulations/synt_PE_DM/LIFD_coeffs.npy")
    LIFD_delays = legval(x_vals, LIFD_coeffs) * 1e6 * units.us * 14.0        # Delays in microseconds

    mid_idx = len(freq_Mhz) // 2

    FD_delays_middle = FD_delays + (period_us / 2.0 - FD_delays[mid_idx])
    IFD_delays_middle = IFD_delays + (period_us / 2.0 - IFD_delays[mid_idx])
    LIFD_delays_middle = LIFD_delays + (period_us / 2.0 - LIFD_delays[mid_idx])

    window_factor: int = 2

    axs[1, 0].plot(FD_delays_middle, freq_Mhz, color=colors[2], lw=4, zorder=2, label="FD delay")
    axs[1, 0].plot(IFD_delays_middle, freq_Mhz, color=colors[1], lw=4, zorder=2, label="IFD delay")
    axs[1, 0].plot(LIFD_delays_middle, freq_Mhz, color=colors[0], lw=4, zorder=2, label="LIFD delay")
    axs[1, 0].plot(PE_curve_time, freq_Mhz, color='red', lw=3, linestyle=':', zorder=2, label="Real PE")

    print(PE_curve_time[-1] - PE_curve_time[0])

    # Just some plotting details
    axs[1, 0].legend(loc='best')
    axs[1, 0].set_xlim(period_us.value / 2.0 - period_us.value/window_factor , period_us.value / 2.0 + period_us.value/window_factor)
    axs[1, 0].axvline(period_us.value / 2.0, color="black", linestyle=":", zorder=1)
    axs[0, 0].axvline(period_us.value / 2.0, color="black", linestyle=":", zorder=1)

    # Offset from real PE
    axs[1, 1].set_xlabel("Offset ($\mu$s)", fontsize=20)
    axs[1, 1].plot(FD_delays_middle - PE_curve_time, freq_Mhz, color=colors[2], linestyle="--", lw=2, zorder=2)
    axs[1, 1].plot(IFD_delays_middle - PE_curve_time, freq_Mhz, color=colors[1], linestyle="--", lw=2, zorder=2)
    axs[1, 1].plot(LIFD_delays_middle - PE_curve_time, freq_Mhz, color=colors[0], linestyle="--", lw=2, zorder=2)
    axs[1, 1].get_yaxis().set_visible(False)
    axs[1, 1].grid()
    axs[1, 1].axvline(0.0, color="grey", linestyle=":", zorder=0)

    # Hide the remaining tile
    axs[0, 1].axis('off')

    print(f"Larger IFD offset = {np.amax(FD_delays_middle - PE_curve_time)} $\mu$s")
    print(f"Larger LIFD offset = {np.amax(LIFD_delays_middle - PE_curve_time)} $\mu$s")

    plt.tight_layout()
#    plt.savefig(f"./figures/{psr_name}_waterfall.pdf")
    plt.show()

if __name__ == "__main__":
    main()