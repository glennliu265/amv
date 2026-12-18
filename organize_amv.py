#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
organize_amv

An attempt to catalogue and organize functions I've written in the amv module


Created on Sun Jan 15 18:40:30 2023

@author: gliu
"""

# ----------------------------------

"""
proc

Functions:
    
    -----------------------
    |||  Preprocessing  ||| ****************************************************
    -----------------------
        General functions for preprocessing data
    
        ~ Convenience Functions
    maxabs              : Return max absolute value for a variable
    minabs              : Return min absolute value for a variable
    nan_inv             : Invert boolean array with NaNs
    check_equal_nan     : Check if two N-D arrays are equal, ignoring NaNs
    nanargmaxds         : Take nanargmax for dataarray with masking
    nanargminds         : Take nanargmin for dataarray with masking
    make_mask           : Create a mask from a dataarray using specified nan values
    movmean             : Calculate moving/running mean
    pointwise_movmean   : Apply movmean pointwise...
    pointwise_lp        : Apply low-pass filter pointwise
    
        ~ Averaging ~
    ann_avg             : Take annual average of monthly time series
    area_avg            : Take (weighted) area average within bounding box
    get_latweights      : Get latitude weights from DataArray for area-weighting
    area_avg_cosweight  : Take area-weighted average of xr.Dataset <xarray>
    area_avg_cosweight_cv : Curvilinear case of above
    
        ~ Seasonal Cycle ~
    year2mon            : Separate mon x year dimensions
    deseason            : Calculate monthly anomalies by removing the seasonal cycle
    xrdeseason          : Deseason DataArray by removing mean seasonal cycle <xarray>
    xrdeseason_daily    : Remove seasonaly cycle for daily data
    xrclim              : Calculate climatology seasonal cycle
    xrclim_daily        : Calculate climatological seasonal cycle for daily data
    calc_savg           : Caclulate seasonal average of an ND input
    calc_savg_mon       : Same but using xarray groupby functions
    calc_clim           : Compute climatological monthly mean
    remove_ss_sinusoid  : Moves annual and semiannual seasonal cycles using least squares fit to sinusoids
    check_scycle        : Check if there is a seasonal cycle remaining
    
    
        ~ Detrending ~
    detrend_dim         : Linear detrend along a dimension
    detrend_poly        : Perform polynomial detrend (2D)
    polyfit_1d          : 1-D polynomial fitting/detrending. Returns residuals and coeffs.
    xrdetrend           : Apply detrend_dim to xarray DataArray
    xrdetrend_1d        : Fit line for single timeseries and detrend (works on DataArrays with dim "time")
    xrdetrend_nd        : Fit + remove n-th order polynomial for an multi-dimensional DataArray along the "time" dimension
    xrdetrend_dim       : Generalized xArray Detrend Function, written by Rohit
    detrend_by_regression : Detrend by regression to a timeseries....
    
        ~ Classification/Grouping ~
    make_classes_nd     : Make classes based on given thresholds.
    checkpoint          : Groups values based on thresholds and returns indices
    classify_bythres    : Assign classes based on threshold values from 2D map.
    make_thres_labels   : Make Threshold Labels
    
        ~ Event Identification
    combine_consecutive_events : Combines Indices of consecutive events
    retrieve_event_metrics     : Calculates basic stats from indentified events
    get_rolling_threshold      : Compute climatologically-varying percentile threshold and tile
    
        ~ Spatial Analysis/Operations/Wrangling ~
    lon360to180         : Flip longitude from degrees East to West
    lon180to360         : Flip longitude from degrees West to East
    lon360to180_xr      : Flip longitude in a DataArray
    lon360to180_ds      : Flip longitude in a DataArray (repeat?)
    linear_crop         : Remove points above/below a specified line
    calc_dx_dy          : Retrieve 2d array of distances between grid points in meters
    fliplat             : Flip latitude to go from negative to positive
    correct_lon         : Correct longitude values to between 0-360 or -180-180 (for get_box)
    correct_lat         : Correct latitude values that go beyond -90 or 90 (for get_box)
    get_box             : Get box centered at lat/lon with specified size (correcting for lat/lon)
    sel_box             : Select box from DataArray based on specified window size
    make_mesh           : xarray version of mesh grid
    get_coswgt_sqrt     : Get sqrt(cos(lat)) weights given DataArray with lat
    absmax_latlon       : Get absolute maximum of DataArray
    pad_lon_xr          : Add Periodic Padding to Longitude axis for smoothing operations
    
        ~ Time Formatting and Wrangling
    cftime2str          : Convert array of cftime objects to string
    convert_datenum     : Convert MatLab DateNum to either string or np.datetime64
    noleap_tostr        : Convert Noleap to string
    npdatetime_to_str   : Convert datetime objects in xarray to string "YYYY-MM-DD"
    check_time_cesm     : CESM-specific script to check start, end, and time length using cftime_range
    check_timelen       : Compact version of [check_time_cesm], but just comparing the length of time dimension
    fix_febstart        : For dataarrays, alter files that start with feb to jan.
    get_time_bnds       : Get Min/Max Time for xr.DataArray
    get_xryear          : use xr.cftime to make dummy "year" for calculations
    match_time_month    : Crop two Datasets/DataArrays to start/end from same Year-Month
    match_year          : Match first and last year for list of string years
    get_doy_monstart    : Get Day Number of the start of each month (no leap)
    get_doy_bymonth     : Get Day Numbers grouped by each month
    get_doy_date        : Get MM-DD for each day of non-leap year
    
    
    
    ------------------------------
    |||  Statistical Analysis  ||| ****************************************************
    ------------------------------
    
        ~ Regression ~
    mlr_point                : Perform mutliple linear regression given predictors and target
    pointwise_mlr            : xr.ufunc application of mlr_point
    regress_2d               : Perform linear regression of Matrix B on A
    regress2ts               : Regression variable to a timeseries (uses regress_2d)
    extract_linear_component : Get component of variable linearly related to a timeseries
    pointwise_linear_fit     : Apply extract_linear_component to each point
    xr_linfit                : Quickly get pointwise linear fit using xr.polyval
    polyfit_1d               : Fit n-degree polynomial to timeseries (helper for pointwise_polyfit)
    pointwise_polyfit        : xrfunc appliation to fit polynomial at each location
    quickregr                : Convenient function for determining regression slope
    project_pattern_ds       : Project pattern onto variable to get timeseries
    
        ~ Lead/Lag Analysis ~
    calc_lagcovar       : Monthly lag-lead correlation
    calc_lagcovar_nd    : ND version of calc_lagcovar
    calc_lag_covar_ann  : Yearly (or any time unit) lag-lead correlation calculator
    calc_conflag        : Calculate confidence Intervals for autocorrelation function
    tilebylag           : Tile a monthly variable along a lag sequence
    leadlag_corr        : Compute lead/lag correlation of 2 variables (all months)
    append_window       : Helper function for [xrcorr_leadlag] to create 3-month window
    xrcorr_leadlag      : Compute lead/lag correlation on Xarray Datasets
    construct_window_doy: Construct Windows for daily data for Lags
    index_year_base_lag : Do Lag Correlations for daily data considering window sizes
    index_year_base_lag_xr : xr version of [index_year_base_lag]
    
        ~ EOF Analysis ~
    eof_simple          : Perform EOF Analysis (cr. Yu-Chiao Liang)
    eof_filter          : Discard modes above a percentage threshold
    eof_time_ds         : Wrapper for eof_simple for 3D input [time x lat x lon]... (also need to check xr_eof in calc_EOF_ENSO_sliding)
    
        ~ Correlation ~
    pearsonr_2d         : Compute Pearson's Correlation Coefficient for 2D matrix.
    calc_pearsonconf    : Compute upper and lower bounds using fisher-Z transform (?)
    patterncorr         : Compute the pattern correlation between 2 2-D maps (modified from slutil)
    patterncorr_nd      : Vectorized version of paterncorr script
    pointwise_r2        : Calculate r2 at each point
    nancorr             : Correlation on timeseries with NaN
    
        ~ Significance Testing ~
    calc_dof            : Compute effective degrees of freedom
    calc_dof_xr         : xr.ufunc implementation of calc_dof. Suppress warning messages where r2<0...
    ttest_rho           : Perform T-Test
    ttest_regression_xr : Implementation of regress_ttest (ttest portion) in xarray
    calc_stderr         : Compute Standard Error (assuming normal distr)
    regress_ttest       : Perform regression and also compute significance via t-test
    calc_pval_rho       : Calculate the p-value given correlations and DOF.
    mcsampler           : Copied from ensobase.utils, take samples of a selected length from longer timeseries
    
        ~ Other ~
    covariance_2d       : Calculate covariance for 2 2D arrays
    make_ar1            : Create AR1 timeseries given lag 1 correlation coefficient, sigma, and length (from slutil)
    calc_r1_sigma       : Compute R1 and noise variance for timeseries (note: not sure about latter)
    montecarlo_ar1      : Perform selected fucntions on simulated AR(1) timeseries pairs
    patterncorr         : Compute pattern correlation between 2 2D variables
    patterncorr_nd      : Compute pattern correlation between 2 ND variables
    calc_binwidth       : Use Freedman Diaconis rule to compute bin width
    expfit              : Fit Exponential to lagged autocorrelation function (from 12.S922 Final Project)
    calc_monvar         : Compute monthly variance of a timesesries
    fit_sinfunc         : Fix Sine function to timeseries with option for fixed periodicity
    make_sinfunc_str    : Make label with coefficients esimated from [fit_sinfunc]
    fit_sin_pointwise   : Pointwise application of fit_sinfunc
    
    
    -----------------------------------------
    |||  Spectral Analysis and Filtering  ||| ****************************************************
    -----------------------------------------
    
    lp_butter           : Design and apply a low-pass butterworth filter
    calc_specvar        : Calculate variance of spectra below a certain frequency threshold
    point_spectra       : Compute power spectra for a single timeseries
    get_freqdim         : Get frequency dimension for a yspectra calculation using yo_spec
    calc_confspec       : Calculate confidence interval of spectra
    plot_conflog        : Plot confidence intervals for spectral density on a log scale
    mcsample_spectra    : Perform Monte-Carlo subsampling of power spectra
    bandpass_butter     : Apply bandpass filter using butterworth filter
    
    
    ----------------------------
    |||  Indexing & Querying ||| ****************************************************
    ----------------------------
        Functions for finding certain values and subsetting data
    
    find_latlon         : Find lat/lon indices
    find_tlatlon        : Find lat/lon indices on POP Tripolar grid
    find_nan            : Locate and remove NaN points
    selpt_ds            : Select a point in an xr.dataarray/dataset
    remap_nan           : Replace output of find_nan back into an Array with the original size
    sel_region          : Select bounding box and optinally perform average or sum (uses area_avg)
    sel_region_cv       : Select region for curvilienear/2D points in POP
    sel_region_xr       : Select region for xarray DataSet or DataArray <xarray>
    sel_region_xr_cv    : Same as sel_region_cv but for Dataset or DataArray
    get_box_native      : Select box from native grid in Dataset (modified func by Matias)
    get_bbox            : Get bounding box of a dataset from "lon" and "lat" dimensions <xarray>
    resize_ds           : Given list of datasets, resize all to the smallest bounding box <xarray>
    get_posneg          : get positive/negative years of a variable from an index/timeseries
    get_posneg_sigma    : get positive/neutral/negative years for a variable using a stdev threshold
    get_topN            : Get indices for top/bottom N values in an array (along last dimension)
    maxid_2d            : Find indices along each dimension for a 2D matrix. Ignores NaN values.
    sort_by_axis        : Sort arrays along axis by values from a single array 
    get_nearest         : Get indices of the closest value to an input (absolute diff)
    
    indexwindow        : Index a moving window of values (from scm.) --> Not sure if is here
    getfirstnan         : Find Index of first NaN in a 1-D array (can use with xr.ufunc) --> not sure if it is here
    
    xr_selindex         : Get Index given xarray value
    
    
    
    -----------------------------------
    |||  Interpolation & Regridding ||| ****************************************************
    -----------------------------------
        Functions for interpolating and regridding data.
        
    coarsen_byavg       : Coarsen input by averaging over bins
    getpt_pop           : Average values on POP grid for a DataArray
    quick_interp2d      : Quick 2D interpolation of datapoints, works with [sel_region_cv]
    repair_timestep     : Given dataarray with all-NaN timeslice, replace with linear interpolation
    
    -------------------------
    |||  Climate Analysis ||| ****************************************************
    -------------------------
        Higher-level functions, such as calculation of indices or timescale, etc.
    
    calc_AMV            : Compute AMV Index
    calc_AMVquick       : Compute AMV Index and Pattern (uses ann_avg,calc_AMV,regress2ts)
    calc_DMI            : Calculate Dipole Mode Index over the Indian Ocean (Saji et al. 1999)
    calc_remidx_simple  : Compute the Re-emergence Index (Bjyu et al ____)
    calc_remidx_xr      : Same as above, but works with 1D input array of [lags] for xr.apply_ufunc support.
    calc_T2             : Compute the recorrelation timescale
    remove_enso         : Copied from scm, remove ENSO from variable using regression
    calc_HF             : Calculate heat flux feedback (copied from scm)
    check_flx           : Check the sign of heat flux, copied from (calc_Fprime_lens)
    get_bbox            : Get a dictionary containing bounding box information for common boxes
    
    ----------------------------
    ||| Dimension Gymnastics ||| **********************************************
    ----------------------------
        Functions focused on re-arranging/shuffling axes of an ND array
        
    combine_dims        : Combine first n dimensions of an ND-array and reshape
    dim2front           : Move selected dimension to fhe first position/axis
    restoredim          : Revert array back to oldshape (reverse dim2front)
    flipdims            : Reverse axis/dimension order
    getcoords           : Get coordinates/dimensions of xr.DataArray in order
    
    ---------------------
    |||  Convenience ||| ****************************************************
    ---------------------
        General convenience functions, and other odds/ends 
    
    numpy_to_da         : Convert NumPy array into DataArray (and save)
    aavg                : Take cosweighted average over bounding box
    ds_dropvars         : Drop all variables except those included in the list.
    make_encoding_dict  : Make encoding dictionary for each variable of an xarray dataset
    npz_to_dict         : Make loaded npz file a dict
    format_ds           : Standardize Lat/Lon direction and naming in netCDFs
    savefig_pub         : Save a publication-ready figure
    check_sum_ds        : Check summed output of DataArray
    rep_ds              : Repeat ds certain number of times along a specified dimension
    check_latlon_ds     : Check to make sure datasets of the same size have the same lat/lon coordinates
    splittime_ds        : Crop ds around a specific year
    get_dtmon           : Get number of seconds in each month
    stdsqsum_da         : Take the square root of the sum of squares for a DataArray
    printtime           : Print time elapsed in seconds
    darkname            : Append "_dark" to end of figure name
    selmon_ds           : Select certain months in a DataArray/DataSet
    expand_bbox         : Expand bounding box by fixed amount
    shortest_distance_mod12 : Find shortest distance in mod 12
    get_nclist          : Get list of sorted NetCDFs given a search string [ncsearch] with wildcards
    remove_duplciate_times : remove duplicate time entries
    remove_duplicate_latlon : remove duplicate lat/lon entries
    xrconcat_ens        : Concatenate ensembles along the time dimension
    
    -----------------
    |||  Labeling ||| ****************************************************
    -----------------
        Functions for labeling plots and files, and for managing directories.
        
    make_locstring      : Make file and plot title names of lat/lon coordinates
    make_locstring_bbox : Make file and plot title names for bounding box
    makedir             : Check to see if directory exists, and make new one if not.
    checkfile           : Check to see if a file exists. Return True if so.
    get_monstr          : Get Array containing strings of first N letters of each month
    addstrtoext         : Append string to end of file, before the extension
    get_stringnum       : Search for starting positive of keyword in a string
    
    get_lagmon          : Given Lead/Lags, get the label for corresponding month
    
    -----------------
    |||  yo box ||| ****************************************************
    -----------------
        Functions by Young-Oh Kwon translated from Matlab
    yo_spec
    yo_cospec
    smooth_daniell
    yo_taper
    yo_speccl
    yo_specplot
    
    
    

"""
