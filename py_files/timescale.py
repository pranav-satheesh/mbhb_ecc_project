import numpy as np
import matplotlib.pyplot as plt
import mbhb_evolution.mbhb_ecc_project.py_files.astro_constants as ac
import tqdm

hardening_colors = {"gw":"#e41a1c","cbd":"#377eb8","lc":"#4daf4a","df":"#984ea3"}

def set_plot_style(linewidth=3,spinewidth=2,titlesize=20,labelsize=25,legendsize=20,
                   ylabelsize=10, xlabelsize=10,bold=False):
    '''Set the plotting style for matplotlib plots.
    Parameters:
    -----------
    linewidth : float
        The line width for plot lines.
    titlesize : int
        The font size for plot titles.
    labelsize : int
        The font size for axis labels.
    ticksize : int
        The font size for tick labels.
    legendsize : int
        The font size for legend text.
    Returns:
    --------'''
    
    plt.rcParams.update({
        # general line widths
        'lines.linewidth': linewidth,
        # axis spine width
        'axes.linewidth': spinewidth,
        # font sizes
        'axes.labelsize': labelsize,
        'axes.titlesize': titlesize,
        'xtick.labelsize': xlabelsize,
        'ytick.labelsize': ylabelsize,
        'legend.fontsize': legendsize,
        'figure.titlesize': titlesize,
        # tick sizes (major ticks)
        # 'xtick.major.size': xticksize,
        # 'xtick.minor.size': xticksize/5,
        # 'ytick.major.size': yticksize,
        # 'ytick.minor.size': yticksize/5,
        # font family
        "font.family": "serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "Bitstream Vera Sans", "sans-serif"],
    })


    if bold==True:
        plt.rcParams.update({
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            
        })


# def plot_params():
#     mpl.rcParams['font.size'] = 14
#     mpl.rcParams['figure.figsize'] = (8,6)
#     mpl.rcParams['figure.dpi'] = 100
#     mpl.rcParams['axes.linewidth'] = 1.5
#     mpl.rcParams['lines.linewidth'] = 2
#     mpl.rcParams['lines.markersize'] = 8
#     mpl.rcParams['xtick.major.size'] = 5
#     mpl.rcParams['xtick.major.width'] = 1.5
#     mpl.rcParams['xtick.minor.size'] = 2.5
#     mpl.rcParams['xtick.minor.width'] = 1.5
#     mpl.rcParams['ytick.major.size'] = 5
#     mpl.rcParams['ytick.major.width'] = 1.5
#     mpl.rcParams['ytick.minor.size'] = 2.5
#     mpl.rcParams['ytick.minor.width'] = 1.5
#     mpl.rcParams['xtick.direction'] = 'in'
#     mpl.rcParams['ytick.direction'] = 'in'
#     mpl.rcParams['xtick.top'] = True
#     mpl.rcParams['ytick.right'] = True
#     mpl.rcParams['legend.frameon'] = False      

def find_timescale_stats(sepa_binaries,timescale_binaries,sepa_bins):

    digitized = np.digitize(sepa_binaries, sepa_bins)
    time_Q1 = [np.percentile(np.array(timescale_binaries)[digitized == i], 25) for i in range(1, len(sepa_bins))]
    time_Q3 = [np.percentile(np.array(timescale_binaries)[digitized == i], 75) for i in range(1, len(sepa_bins))]
    time_median = [np.median(np.array(timescale_binaries)[digitized == i]) for i in range(1, len(sepa_bins))]

    return time_Q1, time_Q3, time_median

def find_timescale_seps_magda(data):

    timescale_binaries = {"gw":[],"cbd":[],"lc":[],"df":[]}
    sepa_binaries = []

    for i in range(len(data._first_index)):
        sepa = data.sepa[data._first_index[i]:data._last_index[i]]
        dadt_gw = data.dadt[data._first_index[i]:data._last_index[i]][:,0]
        dadt_cbd = data.dadt[data._first_index[i]:data._last_index[i]][:,1]
        dadt_lc = data.dadt[data._first_index[i]:data._last_index[i]][:,2]
        dadt_DF = data.dadt[data._first_index[i]:data._last_index[i]][:,3]

        # time = data.tlook[data._first_index[i]:data._last_index[i]]
        timescale_gw = sepa/np.abs(dadt_gw)
        timescale_gw = timescale_gw/ac.YR
        timescale_cbd = sepa/np.abs(dadt_cbd)
        timescale_cbd = timescale_cbd/ac.YR
        timescale_lc = sepa/np.abs(dadt_lc)
        timescale_lc = timescale_lc/ac.YR
        timescale_df = sepa/np.abs(dadt_DF)
        timescale_df = timescale_df/ac.YR
        sepa = sepa/ac.PC
        timescale_dict = {"gw":timescale_gw,"cbd":timescale_cbd,"lc":timescale_lc,"df":timescale_df}

        for sepas in sepa:
            sepa_binaries.append(sepas)

        for times in timescale_dict["gw"]:
            timescale_binaries["gw"].append(times)
        for times in timescale_dict["cbd"]:
            timescale_binaries["cbd"].append(times)
        for times in timescale_dict["lc"]:
            timescale_binaries["lc"].append(times)
        for times in timescale_dict["df"]:
            timescale_binaries["df"].append(times)
    
    return sepa_binaries, timescale_binaries

def plot_timescales_vs_separations(ax,timescale_binaries,sepa_binaries,sepa_bins,type="all",color_type="default",label_type="default",fill_key=True):
    #key=all, gw, cbd, lc, df

    if type=="all":
        for i,key in enumerate(timescale_binaries.keys()):
            #print("yes",key)
            tQ1,tQ3,tmedian = find_timescale_stats(sepa_binaries,timescale_binaries[key],sepa_bins[key])
            sepa_bin_centers = 0.5*(sepa_bins[key][1:] + sepa_bins[key][:-1])
            ax.plot(sepa_bin_centers,tmedian,color=hardening_colors[key],label=key)
            ax.fill_between(sepa_bin_centers,tQ1,tQ3,color=hardening_colors[key],alpha=0.4)

    elif type in timescale_binaries.keys():
        tQ1,tQ3,tmedian = find_timescale_stats(sepa_binaries,timescale_binaries[type],sepa_bins[type])
        sepa_bin_centers = 0.5*(sepa_bins[type][1:] + sepa_bins[type][:-1])
        ax.plot(sepa_bin_centers,tmedian,color=color_type,label=label_type)
        if(fill_key==True):
            ax.fill_between(sepa_bin_centers,tQ1,tQ3,color=color_type,alpha=0.4)

    return ax

def plot_timescales_vs_separations_filled(ax,timescale_binaries,sepa_binaries,sepa_bins,type="all",color_type="default",label_type="default",fill_key=True,alpha=0.5):
    #key=all, gw, cbd, lc, df

    label_key={"gw":"Gravitational Wave","cbd":"Circumbinary disk","lc":"Loss Cone","df":"Dynamical Friction"}
    if type=="all":
        for i,key in enumerate(timescale_binaries.keys()):
            #print("yes",key)
            tQ1,tQ3,tmedian = find_timescale_stats(sepa_binaries,timescale_binaries[key],sepa_bins[key])
            sepa_bin_centers = 0.5*(sepa_bins[key][1:] + sepa_bins[key][:-1])
            #ax.plot(sepa_bin_centers,tmedian,color=hardening_colors[key],label=key)
            ax.fill_between(sepa_bin_centers,tQ1,tQ3,color=hardening_colors[key],alpha=alpha,label=label_key[key])

    elif type in timescale_binaries.keys():
        tQ1,tQ3,tmedian = find_timescale_stats(sepa_binaries,timescale_binaries[type],sepa_bins[type])
        sepa_bin_centers = 0.5*(sepa_bins[type][1:] + sepa_bins[type][:-1])
        #ax.plot(sepa_bin_centers,tmedian,color=color_type,label=label_type)
        if(fill_key==True):
            ax.fill_between(sepa_bin_centers,tQ1,tQ3,color=color_type,alpha=0.4)

    return ax

def find_timescale_seps_luke(file):

    #dadt = np.array(file['evolution']['dadt'])/ ac.PC * ac.YR

    evol = file['evolution']
    dadt_df = np.array(evol['dadt_df']) / ac.PC * ac.YR
    dadt_lc = np.array(evol['dadt_lc']) / ac.PC * ac.YR
    dadt_vd = np.array(evol['dadt_vd']) / ac.PC * ac.YR
    dadt_gw = np.array(evol['dadt_gw']) / ac.PC * ac.YR

    sep = np.array(evol['sep'])/ ac.PC
    # tinsp = np.abs(sep/dadt)
    tinsp_df=np.abs(sep/dadt_df)
    tinsp_lc=np.abs(sep/dadt_lc)
    tinsp_vd=np.abs(sep/dadt_vd)
    tinsp_gw=np.abs(sep/dadt_gw)

    binary_separations = []
    timescale_binaries = {"df":[], "lc":[], "cbd":[], "gw":[]}

    for k,sep_binary in enumerate(sep):
        #sep_binary_before_merger_flag = sep_binary>0
        #sep_binary = sep_binary[sep_binary_before_merger_flag]
        tinsp_df=np.abs(sep_binary/dadt_df[k])

        tinsp_lc=np.abs(sep_binary/dadt_lc[k])

        tinsp_vd=np.abs(sep_binary/dadt_vd[k])

        tinsp_gw=np.abs(sep_binary/dadt_gw[k])


        for sepa in sep_binary:
            binary_separations.append(sepa)
        
        for t_gw in tinsp_gw:
            timescale_binaries["gw"].append(t_gw)
        for t_df in tinsp_df:
            timescale_binaries["df"].append(t_df)
        for t_lc in tinsp_lc:
            timescale_binaries["lc"].append(t_lc)
        for t_vd in tinsp_vd:
            timescale_binaries["cbd"].append(t_vd)

    return binary_separations, timescale_binaries
