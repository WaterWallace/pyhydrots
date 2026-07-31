import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d, InterpolatedUnivariateSpline
from PyEMD import CEEMDAN as ceemdan

def change_interval(timestamp,
                   value,
                   quality=None,
                   avghours=1,
                   offset=0,
                   option="inst"):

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

    # cumulative trapezoidal integral
    accum = np.concatenate([
        [0],
        cumulative_trapezoid(value, x)
    ])

    # interpolation lookup
    f_interval_accum = interp1d(
        x,
        accum,
        bounds_error=False,
        fill_value=np.nan
    )

    freq = f"{avghours}h"

    start_time = timestamp.min().floor(freq)
    end_time = timestamp.max().ceil(freq)

    raw_newts = pd.date_range(
        start=start_time + pd.Timedelta(minutes=offset),
        end=end_time,
        freq=freq
    )

    # avoid extrapolating outside the measured time range
    newts = raw_newts[(raw_newts >= timestamp.min()) & (raw_newts <= timestamp.max())]

    newts_num = newts.astype("int64") / 1e6# + xoffset

    deltaT = np.diff(newts_num)

    accum_at_bins = f_interval_accum(newts_num)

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


# ccinterp_filter
def ccinterp_filter(ts, value, hours: int):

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

        # spline interpolation
        f = InterpolatedUnivariateSpline(x, accum, k=5)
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


def ceemdan_filter(ts, signal, cutoff=(16,40)): 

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

    from scipy.signal import welch
    import numpy as np
    import pandas as pd

    results = []

    dt_hours = dt[0] / 3600
    fs = 1 / dt_hours  # samples per hour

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

    return imfs, spectra, decomp

