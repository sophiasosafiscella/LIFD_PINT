import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
import seaborn as sns
from pint.toa import get_TOAs
import pint
from math import isnan
pint.logging.setup(level="ERROR")
import glob
from pypulse.par import Par

'''
For a set of pulsars, plot its FD curves across the NANOGrav 9, 11, 12.5, and 15-year 

(figure 2 in the paper)
'''

rc('text',usetex=True)
rc('font',**{'family':'serif','serif':['Times New Roman'],'size':14})#,'weight':'bold'})
rc('xtick',**{'labelsize':16})
rc('ytick',**{'labelsize':16})
rc('axes',**{'labelsize':18,'titlesize':18})


filenames9y = sorted(glob.glob("../NG_releases/NANOGrav_9yr/par/*gls.par"))
filenames11y = sorted(glob.glob("../NG_releases/NANOGrav_11yr/par/*gls.par"))
filenames12y = sorted(glob.glob("../NG_releases/NANOGrav_12yr/narrowband/par/*gls.par"))
filenames15y = sorted(glob.glob("../NG_releases/NANOGrav_15yr/narrowband/par/*.nb.par"))

names = []


K = 4.149e3 #us, GHz

def getvalues(p, DM0=0.0, timfile=None):

    """Defines function to compute frequency‑dependent shift"""
    FDfunc = p.getFDfunc()
    if FDfunc is None:
        return

    DM = p.getDM()
    ts, dmx, errs, R1s, R2s, F1s, F2s = p.getDMX(full_output=True)
    F1 = np.min(F1s)/1000.0 #in GHz
    F2 = np.max(F2s)/1000.0

    # Recovers frequencies when unavailable from `getDMX` because NG15 does not store DMXF1 and DMXF2 in the par files
    if isnan(F1) or isnan(F2):
        freqs = get_TOAs(timfile).get_freqs().value   # in MHz
        F1 = np.min(freqs)/1000.0                     # in GHz
        F2 = np.max(freqs)/1000.0                     # in GHz

    fs = np.arange(F1, F2, 0.001)

    # adjust to 11-yr DMs (DM0)

    # Apply a shift to make the nominal DMs of the 9y, 11y, and 12.5y datasets match the nominal DM of the 15y dataset
    shift = -K*((DM+dmx[0])-DM0)/fs**2
    #print DM,DM0,shift,np.max(np.abs(shift))

    ys = FDfunc(fs) + shift
    ys -= np.mean(ys)
    return fs, ys

sns.set_style("ticks")
sns.set_context("paper", font_scale=2.5, rc={"lines.linewidth": 2.5})

fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(12, 16), gridspec_kw={'hspace': 0.2, 'wspace': 0.2})
axs = axs.flatten()

selected_psrs = ["J0030+0451", "J1024-0719", "J1713+0747", "J1918-0642", "J2145-0750", "J2302+4442"]
n: int = 0

# Iterates files; plots frequency/residuals for selected pulsars
for i, filename in enumerate(filenames15y):

    p = Par(filename, numwrap=float)
    name = p.getName()

    if name not in selected_psrs:
        continue
    if 'ao' in filename or 'gbt' in filename:
        continue

    DM = p.getDM()
    timfile: str = glob.glob(f"../NG_releases/NANOGrav_15yr/narrowband/tim/{name}_PINT_*.nb.tim")[0]

    retval = getvalues(p, DM0=DM, timfile=timfile)
    if retval is None:
        continue
    else:
        fs, ys = retval

    filename9y = None
    for j, f in enumerate(filenames9y):
        if name in f:
            filename9y = f
    filename11y = None
    for j, f in enumerate(filenames11y):
        if name in f:
            filename11y = f
    filename12y = None
    for j, f in enumerate(filenames12y):
        if name in f:
            filename12y = f

    names.append(name)

    if filename9y is not None:
        p9 = Par(filename9y, numwrap=float)
        retval = getvalues(p9, DM0=DM, timfile=timfile)
        if retval is not None:
            fs9, ys9 = retval
            axs[n].plot(fs9, ys9, 'C0', label=r'9y$^\prime$')

    if filename11y is not None:
        p11 = Par(filename11y, numwrap=float)
        retval = getvalues(p11, DM0=DM, timfile=timfile)
        if retval is not None:
            fs11, ys11 = retval
            axs[n].plot(fs11, ys11, 'C1', label=r'11y$^\prime$')

    if filename12y is not None:
        p12 = Par(filename12y, numwrap=float)
        retval = getvalues(p12, DM0=DM, timfile=timfile)
        if retval is not None:
            fs12, ys12 = retval
            axs[n].plot(fs12, ys12, 'C2', label=r'12.5y$^\prime$')


    axs[n].plot(fs, ys, 'C3', label='15y')
    F1 = fs[0]
    F2 = fs[-1]
    Fdiff = F2 - F1
    axs[n].set_xlim(F1 - 0.1 * Fdiff, F2 + 0.1 * Fdiff)
    # ydiff = np.ptp(ys)
    # ax.set_ylim(np.min(ys)-0.1*ydiff,np.max(ys)+0.1*ydiff)

    axs[n].set_xlabel(r"Frequency~(GHz)")
    axs[n].set_ylabel(r"Residual~($\mu$s)")

    if n == 1 or n == 3 or n == 5:
        axs[n].set_ylabel("")

    if n <= 3:
        axs[n].set_xlabel("")

    name.replace("-", r"$-$")
    axs[n].set_title(name.replace("-", "$-$"))
    axs[n].legend()

    n += 1

plt.tight_layout(pad=0.2)
plt.savefig("./FDcurves.pdf")
plt.show()
