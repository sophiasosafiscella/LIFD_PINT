"""
data locations:

  synthetic:
    par:
    16ch: ("./synthetic_psrs/16-ch_results/{method}_DM_timeseries.txt")
    32ch: ("./synthetic_psrs/32-ch_results/{method}_DM_timeseries.txt")
    gap_days: 0.25

  PSR B1937+21:
    16ch: ("./B1937+21_nanograv/16-ch_results/{method}_DM_timeseries.txt")
    32ch: ("./B1937+21_nanograv/32-ch_results/{method}_DM_timeseries.txt")
    gap_days: 3

"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import sys

'''
Make plots of the DMX time series when using FD/LIFD models OR a 2D template
(figure 11 in the paper)
'''

PSR_name: str="B1937+21"
#guess_DM: float=71.10006022409252599 #71.10006022409252599 for PSR B1937+21, 18.418100301518307448 for synth
#guess_DM: float = 18.418100301518307448
synth_toggle: bool = True  #lets you use the synthetic file
chans: int = 32

sns.set_context("paper", font_scale=1.50, rc={"lines.linewidth": 2.5})
colors = plt.colormaps['Paired'](range(9))
#colors = [colors[6], colors[7], colors[0], colors[1], colors[2], colors[3], colors[5], colors[8], colors[4]]
colors = ['C1', 'C2', 'C4']

if synth_toggle:

    # DM timeseries plots
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0.05)  # adjust space between Axes

    # Plot the real DM time series
    data = np.load('./Ruggeros_simulations/DM_timeseries.npy')
    ax1.errorbar(data[:,0], data[:,1], color="red",  label="Simulated Data", alpha=0.6, fmt=".")
    ax2.errorbar(data[:, 0], data[:, 1], color="red", label="Simulated Data", alpha=0.6, fmt=".")

    guess_DM: float = np.mean(data[:,1])

    # Iterate over the different models of pulse profile evolution with frequency
    for i, method in enumerate(["FD", "LIFD", "2D"]):
        methods_dmx_tseries = np.genfromtxt(f"./synthetic_psrs/{chans}-ch_results/{method}_DM_timeseries.txt") #B1937+21_nanograv/16-ch_results/{method}_DM_timeseries.txt") #ASTRON2026-Gable/LIFD-main/LIFD-main/results/{PSR_name}/{method}_DM_timeseries.txt")
        ax1.errorbar(methods_dmx_tseries[:,0], methods_dmx_tseries[:,1]+guess_DM, yerr=methods_dmx_tseries[:,2], color=colors[i],  label=f"{method}", alpha=0.6, fmt=".")
        ax2.errorbar(methods_dmx_tseries[:, 0], methods_dmx_tseries[:, 1] + guess_DM, yerr=methods_dmx_tseries[:, 2], color=colors[i], label=f"{method}", alpha=0.6, fmt=".")

    # zoom-in / limit the view to different portions of the data
    ax1.set_ylim(19.28, 19.63)  # outliers only
    ax2.set_ylim(18.35, 18.65)  # most of the data

    # hide the spines between ax and ax2
    ax1.spines.bottom.set_visible(False)
    ax2.spines.top.set_visible(False)
#    ax1.xaxis.tick_top()
    ax1.xaxis.set_ticks_position('none')
    ax1.tick_params(labeltop=False)  # don't put tick labels at the top
    ax2.xaxis.tick_bottom()

    d = .5  # proportion of vertical to horizontal extent of the slanted line
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=10,
                  linestyle="none", color='k', mec='k', mew=1, clip_on=False)
    ax1.plot([0, 1], [0, 0], transform=ax1.transAxes, **kwargs)
    ax2.plot([0, 1], [1, 1], transform=ax2.transAxes, **kwargs)

    ax2.set_xlabel("MJD [days]", fontsize=14)
    ax2.set_ylabel("DM [pc cm$^{-3}$]", fontsize=14)
    ax2.yaxis.set_label_coords(-0.1,1.02)
    ax1.legend(ncol=2)
    ax1.tick_params(labelsize=12)
    ax2.tick_params(labelsize=12)
    plt.tight_layout()
    plt.savefig(f"./final_plots/synthetic_psr_DM_timeseries.pdf")
    plt.show()

    DM_timeseries_only = True
    if DM_timeseries_only:
        fig, ax = plt.subplots(1, 1)
        ax.errorbar(data[:, 0], data[:, 1], color="red", label="Simulated Data", alpha=0.6, fmt=".")
        ax.set_xlabel("MJD [days]")
        ax.set_ylabel("DM [pc cm$^{-3}$]")
        plt.tight_layout()
        plt.show()
else:

    guess_DM: float = 71.10006022409252599
    fig, ax = plt.subplots(1, 1)

    # Iterate over the different models of pulse profile evolution with frequency
    for i, method in enumerate(["FD", "LIFD", "2D"]):
        methods_dmx_tseries = np.genfromtxt(f"./B1937+21_nanograv/{chans}-ch_results/{method}_DM_timeseries.txt")  # B1937+21_nanograv/16-ch_results/{method}_DM_timeseries.txt") #ASTRON2026-Gable/LIFD-main/LIFD-main/results/{PSR_name}/{method}_DM_timeseries.txt")
        ax.errorbar(methods_dmx_tseries[:, 0], methods_dmx_tseries[:, 1] + guess_DM, yerr=methods_dmx_tseries[:, 2], color=colors[i], label=f"{method}", alpha=0.6, fmt=".")

    ax.set_xlabel("MJD [days]", fontsize=14)
    ax.set_ylabel("DM [pc cm$^{-3}$]", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(ncol=1)
    plt.tight_layout()
    plt.savefig(f"./final_plots/{PSR_name}_DM_timeseries.pdf")
    plt.show()

sys.exit()


#fig2, ax2 = plt.subplots(1, 1)
fig2, ax2 = plt.subplots(1, 1)

if synth_toggle:
    ax2.errorbar(data[:,0], data[:,1], color="red",  label="Simulated Data", alpha=0.6, fmt=".")

   # fig3, ax3 = plt.subplots(1, 1)
   # ax3.errorbar(data[:,0], data[:,1], color=colors[4],  label="Simulated Data", alpha=0.6, fmt=".")
   # ax3.set_xlabel("t [MJD]")
   # ax3.set_ylabel("Simulated DM")
   # ax3.legend(ncol=2)

for i, method in enumerate(["LIFD", "2D", "FD"]):
    dmx_tseries = np.genfromtxt(f"./synthetic_psrs/{chans}-ch_results/{method}_DM_timeseries.txt") #B1937+21_nanograv/16-ch_results/{method}_DM_timeseries.txt") #ASTRON2026-Gable/LIFD-main/LIFD-main/results/{PSR_name}/{method}_DM_timeseries.txt")
    ax.errorbar(dmx_tseries[:,0], dmx_tseries[:,1]+guess_DM, yerr=dmx_tseries[:,2], color=colors[2 * i + 1],  label=f"{method}", alpha=0.6, fmt=".")
#    ax2.errorbar(dmx_tseries[:,0], dmx_tseries[:,1]+guess_DM-np.mean(dmx_tseries[:,1]), yerr=dmx_tseries[:,2], color=colors[2 * i + 1],  label=f"{method}", alpha=0.6, fmt=".")
    if method == "LIFD" or method == "2D":
        ax2.errorbar(dmx_tseries[:,0], dmx_tseries[:,1]+guess_DM, color=colors[2 * i + 1],  label=f"{method}", alpha=0.6, fmt=".")


ax2.set_xlabel("MJD [days]")
ax2.set_ylabel("DM [pc cm$^{-3}$]")
#ax2.set_xlabel("MJD [days]")
#ax2.set_ylabel("Mean-centered DM [pc cm$^{-3}$]")

ax.plot([], [], ls=':', color='black', alpha=0.3, label=f"DM")

ax2.legend(ncol=2)
#ax2.legend(ncol=2)
ax.legend(ncol=2)
#fig.savefig(f"./final_plots/{chans}-ch_{PSR_name}_profile_DM_per_epoch_all_methods.pdf") #ASTRON2026-Gable/LIFD-main/LIFD-main/figures/{PSR_name}_profile_evl_and_DMX.pdf")
#fig2.savefig(f"./final_plots/{chans}-ch_{PSR_name}_profile_mean-centered_DM_per_epoch_all_methods.pdf")
#fig4.savefig(f"./final_plots/{chans}-ch_{PSR_name}_profile_DM_per_epoch_reduced.pdf")
plt.tight_layout()
plt.show()
