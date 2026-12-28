import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import astropy.units as u
import scipy.signal as ss
import scipy.interpolate as si
import numpy as np
import numpy.fft as fft
import pandas as pd
from operator import itemgetter
from past.utils import old_div
from pint.logging import setup
setup(level="ERROR")
import pypulse as pyp
from glob import glob

'''
For a give pulsar, make plots of its pulse profile shapes across frequencies and overlap the FD delay curve

(figure 1 in the paper)
'''

# Exact dispersion constant (e**2/(2*pi*m_e*c)) (used by PRESTO).
Dconst_exact = 4.148808e3  # [MHz**2 cm**3 pc**-1 s]

# "Traditional" dispersion constant (used by PSRCHIVE,TEMPO,PINT).
Dconst_trad = 0.000241 ** -1  # [MHz**2 cm**3 pc**-1 s]

# Fitted DM values will depend on this choice.  Choose wisely.
Dconst = Dconst_trad

def calculate_FD_line(p, freqs):

    """Defines function to compute frequency‑dependent shift
    p: parfile object
    freqs: frequencies
    """

    FDfunc = p.getFDfunc()
    if FDfunc is None:
        return

    freqs_GHz = freqs/1000.0

    ys_us = FDfunc(freqs_GHz) * u.us # Delays in microseconds
    ys_us -= np.mean(ys_us)

    fs_MHz = freqs_GHz * 1000.0
    ys_ms = ys_us.to(u.ms).value

    return fs_MHz, ys_ms


def rotate_portrait(port, phase=0.0, DM=None, P=None, freqs=None,
                    nu_ref=np.inf):
    """
    Rotate and/or dedisperse a portrait.

    Positive values of phase and DM rotate the data to earlier phases
        (i.e. it "dedisperses") for freqs < nu_ref.

    When used to dediserpse, rotate_portrait is virtually identical to
        arch.dedisperse() in PSRCHIVE.

    port is a nchan x nbin array of data values.
    phase is a value specifying the amount of achromatic rotation [rot].
    DM is a value specifying the amount of rotation based on the cold-plasma
        dispersion law [cm**-3 pc].
    P is the pulsar period [sec] at the epoch of the data, needed if a DM is
        provided.
    freqs is an array of frequencies [MHz], needed if a DM is provided.
    nu_ref is the reference frequency [MHz] that has zero delay for any value
        of DM.
    """
    pFFT = fft.rfft(port, axis=1)
    for nn in range(len(pFFT)):
        if DM is None and freqs is None:
            pFFT[nn, :] *= np.exp(np.arange(len(pFFT[nn])) * 2.0j * np.pi *
                                  phase)
        else:
            D = old_div(Dconst * DM, P)
            freq = freqs[nn]
            phasor = np.exp(np.arange(len(pFFT[nn])) * 2.0j * np.pi * (phase +
                                                                       (D * (freq ** -2.0 - nu_ref ** -2.0))))
            pFFT[nn, :] *= phasor
    return fft.irfft(pFFT)


def show_portrait(port, phases=None, freqs=None, title=None, prof=True,
                  fluxprof=True, rvrsd=False, colorbar=True, savefig=False, show=True,
                  aspect="auto", interpolation="none", origin="lower", extent=None,
                  **kwargs):
    """
    Show a pulsar portrait.


    port is the nchan x nbin pulsar portrait array.
    phases is the nbin array with phase-bin centers [rot].  Defaults to
        phase-bin indices.
    freqs is the nchan array with frequency-channel centers [MHz]. Defaults to
        frequency-channel indices.
    title is a string to be displayed.
    prof=True adds a panel showing the average pulse profile.
    fluxprof=True adds a panel showing the phase-averaged spectrum.
    rvrsd=True flips the frequency axis.
    colorbar=True adds the color bar.
    savefig specifies a string for a saved figure; will not show the plot.
    aspect sets the aspect ratio
    interpolation sets the interpolation scheme
    origin tells pyplot where to put the (0,0) point (?).
    extent is a 4-element tuple setting the (lo_phase, hi_phase, lo_freq,
        hi_freq) limits on the plot.
    **kwargs get passed to imshow.  e.g. vmin, vmax...
    """
    #nn = 2 * 3 * 5  # Need something divisible by 2,3,5...
    #grid = gs.GridSpec(nn, nn)
    pi = 0
    fi = 0
    ci = 0
    if freqs is None:
        freqs = np.arange(len(port))
        ylabel = "Channel Number"
    else:
        ylabel = "Frequency [MHz]"
    if phases is None:
        phases = np.arange(len(port[0]))
        xlabel = "Bin Number"
    else:
        xlabel = "Phase [rot]"
    if rvrsd:
        freqs = freqs[::-1]
        port = port[::-1]
    if extent is None:
        extent = (phases[0], phases[-1], freqs[0], freqs[-1])
    if prof or fluxprof:
        weights = port.mean(axis=1)
    if prof:
        portx = np.compress(weights, port, axis=0)
        prof = portx.mean(axis=0)  # NB: this is unweighted mean
        pi = 1
    if fluxprof:
        fluxprof = port.mean(axis=1)
        fluxprofx = np.compress(weights, fluxprof)
        freqsx = np.compress(weights, freqs)
        fi = 1
    if colorbar: ci = 1
    #ax1 = plt.subplot(grid[(old_div(pi * nn, 6)):, (old_div(fi * nn, 6)):])
    ax1 = plt.subplot()
    im = ax1.imshow(port, aspect=aspect, origin=origin, extent=extent,
                    interpolation=interpolation, **kwargs)
    if colorbar: plt.colorbar(im, ax=ax1, use_gridspec=False)
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)
    if title: plt.title(title)

    if savefig:
        plt.savefig(savefig, format='png')
        plt.show()
        plt.close()
    if show:
        plt.show()


def read_spline_model(modelfile, freqs=None, nbin=None, quiet=False):
    """
    Read-in a model created by make_spline_model(...).

    If only modelfile is specified, returns the contents of the pickled model:
        (model name, source name, datafile name from which the model was
        created, mean profile vector used in the PCA, the eigenvectors, and the
        'tck' tuple containing knot locations, B-spline coefficients, and
        spline degree)
    Otherwise, builds a model based on the input frequencies using the function
        gen_spline_portrait(...).

    modelfile is the name of the make_spline_model(...)-type of model file.
    freqs in an array of frequencies at which to build the model; these should
        be in the same units as the datafile frequencies, and they should be
        within the same bandwidth range (cf. the knot vector).
    nbin is the number of phase bins to use in the model; by default it uses
        the number in modelfile.
    quiet=True suppresses output.
    """
    if freqs is None:
        read_only = True
    else:
        read_only = False
    if not quiet:
        print("Reading model from %s..." % modelfile)
    modelname, source, datafile, mean_prof, eigvec, tck = \
        pickle.load(open(modelfile, 'rb'), encoding='bytes')
    if read_only:
        return (modelname, source, datafile, mean_prof, eigvec, tck)
    else:
        return (modelname,
                gen_spline_portrait(mean_prof, freqs, eigvec, tck, nbin))


def gen_spline_portrait(mean_prof, freqs, eigvec, tck, nbin=None):
    """
    Generate a model portrait from make_spline_model(...) output.

    mean_prof is the mean profile.
    freqs are the frequencies at which to build the model.
    eigvec are the eigenvectors providing the basis for the B-spline curve.
    tck is a tuple containing knot locations, B-spline coefficients, and spline
        degree (output of si.splprep(...)).
    nbin is the number of phase bins to use in the model; if different from
        len(mean_prof), a resampling function is used.
    """
    if not eigvec.shape[1]:
        port = np.tile(mean_prof, len(freqs)).reshape(len(freqs),
                                                      len(mean_prof))
    else:
        proj_port = np.array(si.splev(freqs, tck, der=0, ext=0)).T
        delta_port = np.dot(proj_port, eigvec.T)
        port = delta_port + mean_prof
    if nbin is not None:
        # Resamples portrait if `nbin` differs from profile length
        if len(mean_prof) != nbin:
            shift = 0.5 * (nbin ** -1 - len(mean_prof) ** -1)
            port = ss.resample(port, nbin, axis=1)
            port = rotate_portrait(port, shift)  # ss.resample introduces shift!
    return port


def make_joyplot(df: pd.DataFrame, savefig: bool):
    # use grayscale theme
    # plt.style.use('grayscale')
    plt.style.use('dark_background')

    # setting the size of the frame
    vertical_margin = 10
    horizontal_margin = 20
    x_size = 30
    y_size = 60

    # line width
    linewidth = 4

    # add subplot with no frame
    fig, ax = plt.subplots(figsize=(x_size, y_size), frameon=True)

    n_lines = df.shape[0]
    x = range(df.shape[1])

    # plotting the lines
    for row in df.iterrows():
        line = row[1].values / 8.0 + (n_lines - row[0])
        ax.plot(x, line, lw=linewidth, c='white', alpha=1, zorder=row[0] / n_lines)
        ax.fill_between(x, -5, line, facecolor='black', zorder=row[0] / n_lines)

    # no ticks
    # ax.set_yticks([])
    # ax.set_xticks([])
    selected_freqs = np.flip(np.sort(freqs[::16]))
#    plt.yticks(ticks=np.linspace(0, np.shape(rolled)[0], num=len(selected_freqs)), labels=selected_freqs)
    ax.tick_params(axis='both', which='major', labelsize=60)

    # set x and y limits
    ax.set_xlim(min(x) - horizontal_margin, max(x) + horizontal_margin)
    ax.set_ylim(-vertical_margin, df.shape[0] + vertical_margin)

    ax.set_xlabel('Bin Number', fontsize=60)
    ax.set_ylabel('Frequency MHz)', fontsize=60)
    plt.suptitle(PSR_name, fontsize=40)

    # save plot
    plt.tight_layout()
    if savefig:
        plt.savefig(savefig, format='png')
    plt.show()
    return


def center_portrait(portrait, n_plots: int, nbin: int, skip_every: int):

    middle_slice = portrait[int(n_plots / 2), :]   # Take the slice in the middle of the frequency portrait
    maxind = np.argmax(middle_slice)               # Index of the maximum
    centerind = int(nbin / 2)                      # Index of the center bin
    diff = centerind - maxind                      # Difference between the center and the maximum
    rolled = np.roll(portrait, shift=diff, axis=1) # Center the pulses

    return rolled

if __name__ == "__main__":

    make_plots: bool = False
    PSR_name: str = "J1024-0719"
#    PSR_name: str = "J1918-0642"

    if PSR_name == "J1024-0719":
        Rcvr = "Rcvr_800"
    elif PSR_name == "J1918-0642":
        Rcvr = "Rcvr1_2"
    else:
        Rcvr = "Rcvr_800"

    wbmodel = glob(f"../NG_releases/NANOGrav_15yr/wideband/template/{PSR_name}*{Rcvr}*.spl")
    parfile = glob(f"../NG_releases/NANOGrav_15yr/narrowband/par/{PSR_name}_PINT_*.nb.par")
    template_file = glob(f"../NG_releases/NANOGrav_15yr/narrowband/template/{PSR_name}*{Rcvr}*.15y.x.sum.sm")

    if len(wbmodel) > 1 or len(parfile) > 1 or len(template_file) > 1:
        print("More than one file found. Please specify the correct file names.")
        exit(1)
    else:
        wbmodel = wbmodel[0]
        parfile = parfile[0]
        template_file = template_file[0]

    nbin: int = 2048
    nfreqs: int = 32
#    nfreqs: int = 16

    # Get the frequencies
    _, _, _, _, _, tck = pickle.load(open(wbmodel, 'rb'), encoding='bytes')
    splines_freqs = tck[0]
    Fmin, Fmax = np.min(splines_freqs), np.max(splines_freqs)
    freqs = np.round(np.linspace(Fmax, Fmin, nfreqs))

    skip_every: int = 1
    selected_freqs = freqs[::skip_every]
    n_plots: int = len(selected_freqs)

    # Get the times
    period_ms = (pyp.Par(parfile, numwrap=float).getPeriod() * u.s).to(u.ms).value
    times_ms = np.linspace(0.0 * period_ms, 1.0 * period_ms, nbin)

    # Load the template
    template = pyp.Archive(template_file).getSinglePulses()
    template = template.normalize()
    template = template.center_align()

    # Obtain the pulse portrait. Each row in `portrait` corresponds to a different frequency, in the same order as the
    # frequencies provided in `freqs`
    modelname, portrait = read_spline_model(wbmodel, freqs=selected_freqs, nbin=nbin)

    # Shit the position of the portrait slices to align them with the template
    centered_portrait = center_portrait(portrait, n_plots, nbin, skip_every)
    df = pd.DataFrame(centered_portrait)

    if make_plots:
        plt.rc('image', cmap='inferno')
        show_portrait(centered_portrait, freqs=freqs, title='%s Normalized Portrait' % PSR_name, savefig=f"./results/{PSR_name}_{Rcvr}_portrait.png")
        make_joyplot(df, savefig=f"./results/{PSR_name}_{Rcvr}_joyplot.png")


    offsets, offsets_err = np.empty(n_plots), np.empty(n_plots)

    font_scale: int = 2
    plt.rc('text', usetex=True)
    plt.rc('font', **{'family': 'serif', 'serif': ['Times New Roman'], 'size': font_scale * 14})  # ,'weight':'bold'})
    plt.rc('xtick', **{'labelsize': font_scale * 16})
    plt.rc('ytick', **{'labelsize': font_scale * 16})
    plt.rc('axes', **{'labelsize': font_scale * 18, 'titlesize': font_scale * 18})

    sns.set_style("ticks")

    fig, axs = plt.subplots(nrows=2, ncols=2, sharex='col', sharey='row',
                            gridspec_kw={'height_ratios': [1, 3], 'width_ratios': [3, 1], 'hspace': 0, 'wspace': 0},
                            figsize=(16, 18))

    # Template plot
    axs[0, 0].set_ylabel("Intensity")
    axs[0, 0].plot(times_ms, template.getData(), 'k-')

    if PSR_name == "J1918-0642":
        magnification_factor: int = 32
    elif PSR_name == "J1024-0719":
        magnification_factor: int = 50
    else:
        magnification_factor: int = 50

    # Loop over the frequencies
    for i, row in enumerate(df.iterrows()):

        # Calculate the TOA
        profile = pyp.SinglePulse(row[1].values).normalize()#.center_align()
        offsets[i], offsets_err[i] = itemgetter(1, 3)(profile.fitPulse(template=template))

        # Plot the difference
        difference = profile.getData() - template.getData()
#         difference = profile.getData()
        #difference = row[1]

        line = difference * magnification_factor + row[0]

        # Use only times and line values in a small window around the pulse peak
        burned_times_ms = []
        burned_line = []
#        if PSR_name == "J1918-0642":
#            left_edge, right_edge = -1.4, 1.4
#            burned_times_ms = [times_ms[n] for n in range(len(times_ms)) if left_edge < times_ms[n] < right_edge]
#            burned_line = [line[n] for n in range(len(times_ms)) if left_edge < times_ms[n] < right_edge]
#        else:
        burned_times_ms = times_ms
        burned_line = line

        axs[1, 0].plot(burned_times_ms, burned_line, lw=4, c='black', alpha=1, zorder=n_plots-row[0])
        axs[1, 0].fill_between(burned_times_ms, -2.0, burned_line, facecolor='white', zorder=n_plots - row[0])

        # Plot the offset
        axs[1, 1].errorbar(x=offsets[i], y=row[0], xerr=offsets_err[i], lw=1, fmt='o', color='k')

    # FD curve
    if PSR_name == "J1024-0719":
        par = pyp.Par(parfile, numwrap=float)
        color = "C3"
    elif PSR_name == "J1918-0642":
        NG12_parfile = glob(f"../NG_releases/NANOGrav_12yr/narrowband/par/{PSR_name}_NANOGrav_12yv4.gls.par")[0]
        par = pyp.Par(NG12_parfile, numwrap=float)
        color = "C2"
    else:
        par = pyp.Par(parfile, numwrap=float)
        color = "C1"

    # Delay (as a function of frequency) predicted by the FD model
    FD_freqs, FD_delays = calculate_FD_line(par, freqs)

    # Only use the values of the FD curve within the phase window
#    FD_freqs = FD_freqs[FD_delays > np.amin(burned_times_ms)]
#    FD_delays = FD_delays[FD_delays > np.amin(burned_times_ms)]

    # Place the FD line at the center of the phase window
    FD_delays += period_ms/2.0 - FD_delays[int(len(FD_delays)/2)]

    # Calculate what percentage of the pulse period corresponds to the FD delay
    FD_delay_amplitude = abs(FD_delays[0] - FD_delays[-1])
    print(f"FD delay amplitude = {FD_delay_amplitude} ms")
    print(f"FD delay is {100.0 / period_ms * FD_delay_amplitude}% of the pulse period")

    plotting_FD_freqs = np.linspace(start=0.0, stop=n_plots, num=len(FD_freqs))
    if PSR_name == "J1024-0719":
        axs[1, 0].plot(FD_delays, plotting_FD_freqs, color=color, zorder=100, linewidth=4, label="NG15 FD Model")
    elif PSR_name == "J1918-0642":
        axs[1, 0].plot(FD_delays, plotting_FD_freqs, color=color, zorder=100, linewidth=4, label="NG12.5 FD Model")
    else:
        axs[1, 0].plot(FD_delays, plotting_FD_freqs, color=color, zorder=100, linewidth=4, label="")

    axs[1, 0].legend(fontsize=font_scale * 16).set_zorder(100)
    axs[1, 0].set_xlabel('Time (ms)')
    axs[1, 0].set_ylabel('Frequency (MHz)')
    plotting_freqs = selected_freqs[::4]
    axs[1, 0].set_yticks(ticks=np.linspace(start=0.0, stop=n_plots, num=len(plotting_freqs)),
                         labels=[f'{freq:.1f}' for freq in plotting_freqs], size='large')


    axs[1, 1].set_xlabel("Time Offset ($\mu$s)")
    axs[0, 1].set_visible(False)

    plt.tight_layout()
#    plt.savefig(f"./{PSR_name}_portrait.pdf")
    plt.show()

