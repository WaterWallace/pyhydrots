import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import make_interp_spline as spline
from PyEMD import CEEMDAN
import numpy as np

def change_interval(
    timestamp,
    value,
    quality=None,
    avghours=1,
    offset=0,
    option="inst",
):
    """
    Change the interval of a time series using trapezoidal integration.

    The function converts an irregular or high-frequency time series to a
    coarser interval by integrating the input values and calculating mean
    values over the specified period.

    Parameters
    ----------
    timestamp : array-like
        Observation timestamps. Values must be convertible to
        ``pandas.DatetimeIndex``.

    value : array-like
        Observation values corresponding to each timestamp.

    quality : array-like, optional
        Quality codes corresponding to each observation. Currently not used.

    avghours : int, default=1
        Output interval in hours.

    offset : int, default=0
        Offset of the output interval in minutes from the interval boundary.

        For example, an offset of 30 with ``avghours=1`` produces intervals
        centred on hh:30 rather than hh:00.

    option : {"inst", "fmean", "tmean"}, default="inst"
        Type of interval value to calculate.

        - ``"inst"`` : instantaneous value at the centre of each interval.
        - ``"fmean"`` : forward mean over each interval.
        - ``"tmean"`` : trailing mean over each interval.

    Returns
    -------
    pandas.DataFrame
        Time series at the requested interval with the following columns:

        - ``intervalts`` : interval timestamp.
        - ``value`` : calculated interval value.
        - ``dt`` : interval type specified by ``option``.

    Notes
    -----
    Mean values are calculated using trapezoidal integration and linear
    interpolation of the cumulative integral.

    Examples
    --------
    >>> result = change_interval(
    ...     timestamp=df["timestamp"],
    ...     value=df["level"],
    ...     avghours=24,
    ...     option="fmean"
    ... )
    """
    timestamp = pd.to_datetime(timestamp)

    if option == "inst":
        xoffset = 0.5 * avghours * 3600
    elif option == "fmean":
        xoffset = 0
    elif option == "tmean":
        xoffset = avghours * 3600
    else:
        option = "fmean"
        xoffset = 0

    t_secs = timestamp.astype("int64") / 1e6
    x = t_secs + xoffset

    freq = f"{avghours}h"

    start_time = timestamp.min().floor(freq)
    end_time = timestamp.max().ceil(freq)

    # build new timestamps, at <freq> interval
    raw_newts = pd.date_range(
        start=start_time + pd.Timedelta(minutes=offset),
        end=end_time,
        freq=freq
    )

    # avoid extrapolating outside the measured time range
    newts = raw_newts[(raw_newts >= timestamp.min()) & (raw_newts <= timestamp.max())]
    newts_num = newts.astype("int64") / 1e6 # as numeric
    deltaT = np.diff(newts_num)

    # cumulative trapezoidal integral
    accum = np.concatenate([
        [0],
        cumulative_trapezoid(value, x)
    ])

    # interpolation lookup
    #f_interval_accum = spline(x,accum,k=1) # this linearly extrapolates
    #accum_at_bins = f_interval_accum(newts_num)
    accum_at_bins = np.interp(newts_num, x, accum, left=np.nan, right=np.nan) # this returns nan outside bounds..

    MeanValue = np.append(
        np.round(np.diff(accum_at_bins) / deltaT, 3),
        np.nan
    )

    result = pd.DataFrame({
        "intervalts": newts,
        "value": MeanValue,
        "dt": option
    })

    #if quality is not None:
    #    result["qc"] = carry_max_quality(
    #        timestamp.to_numpy(),
    #        np.asarray(quality),
    #        newts.to_numpy()
    #    )

    return result.dropna()


def ccinterp_filter(ts, value, hours: int):
    """
    Apply Continuous Curve Interpolation (CCI) filtering to a time series.

    The function generates multiple offset daily mean series, interpolates
    each series using spline-based accumulation and differentiation, then
    combines the results to produce a smoothed time series.

    Parameters
    ----------
    ts : array-like
        Observation timestamps. Values must be convertible to
        ``pandas.DatetimeIndex``.

    value : array-like
        Observation values corresponding to each timestamp.

    hours : int
        Number of hourly offsets to use when constructing the ensemble of
        interpolated series. Larger values generally produce a smoother
        result but require additional computation.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing:

        - ``timestamp`` : interpolated hourly timestamps.
        - ``value_0`` ... ``value_n`` : interpolated series for each offset.
        - ``mean`` : mean value across all interpolated series.
        - ``std`` : standard deviation across all interpolated series.

    Notes
    -----
    The method:

    1. Calculates 24-hour forward means at multiple hourly offsets.
    2. Converts each offset series to a cumulative volume curve.
    3. Fits a spline to the cumulative curve.
    4. Differentiates the spline to generate an hourly time series.
    5. Combines all interpolated series into an ensemble estimate.

    The resulting mean provides a smoothed representation of the original
    signal, while the standard deviation provides an indication of
    uncertainty arising from interval placement.

    Examples
    --------
    >>> result = ccinterp_filter(
    ...     ts=df["timestamp"],
    ...     value=df["flow"],
    ...     hours=24
    ... )
    >>> result[["timestamp", "mean"]].head()
    """

    hourly_interp_list = []
    for i in range(0,hours):

        # calculate 24 hour forward mean
        level_daily = change_interval(ts, value, avghours = 24, offset = i*60, option = "fmean")

        # to make dataset monotonic, remove lowest value, in case of negative numbers it will add
        offset = level_daily['value'].min()
        level_daily.value = level_daily.value - offset

        # make times numeric
        x = level_daily['intervalts'].astype("int64") / 1e6
        
        # accumulate daily values
        dur = np.diff(x)
        accum = np.concatenate((
            [0],
            np.cumsum(level_daily.value[:-1] * dur)
        ))

        # new hourly time sequence
        start = x.min()
        end = x.max()
        hourlyint = np.arange(start,
                            end,
                            3600)

        # quintic spline interpolation
        f = spline(x, accum, k=5)
        hourly_interp = f.derivative()(hourlyint)

        data = {
                "timestamp": pd.to_datetime(hourlyint, unit="s"),
                "value": hourly_interp + offset
                }

        # append <i>hour offset daily interpolation
        hourly_interp_list.append(pd.DataFrame(data))

    # merge list by the hour
    hourly_merged = pd.concat(
        [
            df.set_index("timestamp").rename(columns={"value": f"value_{i}"})
            for i, df in enumerate(hourly_interp_list)
        ],
        axis=1
        ).reset_index()
    
    # drop any rows that contain NA
    value_cols = [c for c in hourly_merged.columns if c.startswith("value_")]
    hourly_merged = hourly_merged.dropna(how="any", subset=value_cols).reset_index(drop=True)

    # Calculate mean and standard deviation for each row across value columns
    hourly_merged['mean'] = hourly_merged[value_cols].mean(axis=1)
    hourly_merged['std'] = hourly_merged[value_cols].std(axis=1)

    return(hourly_merged)


def ceemdan_filter(ts, signal, cutoff=(16, 40)):
    """
    Decompose a regularly sampled time series using CEEMDAN and group
    intrinsic mode functions (IMFs) by characteristic period.

    The input signal is decomposed using Complete Ensemble Empirical Mode
    Decomposition with Adaptive Noise (CEEMDAN). The dominant period of
    each IMF is estimated from its power spectrum and IMFs are grouped
    into short-period, intermediate-period and long-period components.

    Parameters
    ----------
    ts : array-like
        Observation timestamps. Timestamps must be evenly spaced and
        convertible to ``pandas.DatetimeIndex``.

    signal : pandas.Series or array-like
        Input time series to decompose.

    cutoff : tuple of float, default=(16, 40)
        Period thresholds, in hours, used to classify IMFs.

        ``(low_cut, high_cut)``

        - Periods <= ``low_cut`` are assigned to ``d1``.
        - Periods > ``low_cut`` and <= ``high_cut`` are assigned to ``d2``.
        - Periods > ``high_cut`` are assigned to ``event``.

        The first value must be less than the second value.

    Returns
    -------
    tuple
        A tuple containing:

        ``decomp`` : pandas.DataFrame
            Reconstructed signal components containing:

            - ``timestamp``
            - ``d1`` : short-period component
            - ``d2`` : intermediate-period component
            - ``event`` : long-period component

        ``spectra`` : pandas.DataFrame
            Spectral characteristics of each IMF with columns:

            - ``IMF``
            - ``PeakFreq_cph`` (cycles per hour)
            - ``PeakPeriod_hr``
            - ``PeakPeriod_day``

        ``imfs`` : numpy.ndarray
            Intrinsic mode functions returned by CEEMDAN.

    Raises
    ------
    ValueError
        If:

        - ``cutoff`` does not contain exactly two values.
        - ``cutoff[0]`` is greater than or equal to ``cutoff[1]``.
        - Fewer than 90 timestamps are supplied.
        - Input timestamps are not evenly spaced.

    Notes
    -----
    The dominant period of each IMF is estimated using Welch's power
    spectral density method. IMFs are then grouped based on their
    dominant period relative to the specified cutoff values.

    A fixed CEEMDAN noise seed is used to provide reproducible results.

    Examples
    --------
    >>> decomp, spectra, imfs = ceemdan_filter(
    ...     ts=df["timestamp"],
    ...     signal=df["water_level"],
    ...     cutoff=(16, 40)
    ... )

    >>> spectra
    >>> decomp[["timestamp", "event"]]
    """
    if len(cutoff) != 2:
        raise ValueError("cutoff must be a tuple of length 2")

    low_cut, high_cut = cutoff

    if low_cut >= high_cut:
        raise ValueError("cutoff must be (low, high)")

    # check timestep regularity
    t = pd.to_datetime(ts)
    if len(t) < 90:
        raise ValueError("At least 24 timestamps are required.")

    dt_seconds = np.diff(t) / pd.Timedelta(seconds=1)

    if not np.allclose(dt_seconds, dt_seconds[0]):
        raise ValueError("Input timestamps are not evenly spaced.")

    ceemdan = CEEMDAN(parallel=False)
    ceemdan.noise_seed(12345)

    signal = signal.to_numpy()
    imfs = ceemdan.ceemdan(signal)

    fs = 1 / ( dt_seconds[0] / 3600 )  # samples per hour

    results = []
    for i, imf in enumerate(imfs):
        freq, psd = welch(imf, fs=fs, nperseg=min(1024, len(imf)))

        freq = freq[1:]
        psd = psd[1:]

        peak_freq = freq[np.argmax(psd)]
        peak_period_hours = 1 / peak_freq

        results.append({
            "IMF": i + 1,
            "PeakFreq_cph": peak_freq,
            "PeakPeriod_hr": peak_period_hours,
            "PeakPeriod_day": peak_period_hours / 24
        })

    spectra = pd.DataFrame(results)

    periods = spectra["PeakPeriod_hr"].to_numpy()
    d1 = (periods <= low_cut)
    d2 = (periods > low_cut) & (periods <= high_cut)
    event = (periods > high_cut)

    d1_sum = imfs[d1].sum(axis=0)
    d2_sum = imfs[d2].sum(axis=0)
    event_sum = imfs[event].sum(axis=0)

    decomp = pd.DataFrame({"timestamp": t, "d1": d1_sum, "d2": d2_sum, "event": event_sum})

    return decomp, spectra, imfs
