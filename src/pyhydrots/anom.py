import numpy as np
import pandas as pd

def detect_duplicates(ts, value_col="value", max_dupes=3, prec=1e-4):
    """
    Equivalent to removeTSDuplicates(..., output=1)

    Flags all rows belonging to a repeated-value run of length >= max_dupes.
    """

    values = ts[value_col].to_numpy()

    n = len(values)
    duplicate_flag = np.zeros(n, dtype=bool)

    start = 0

    while start < n:

        end = start + 1

        while (
            end < n
            and abs(values[end] - values[start]) < prec
        ):
            end += 1

        run_length = end - start

        if run_length >= max_dupes:
            duplicate_flag[start:end] = True

        start = end

    return pd.Series(duplicate_flag, index=ts.index)


def ewma_spike_detection(
    ts,
    value_col="value",
    timestamp_col="observation_ts",
    halflife_mins=120,
    z_threshold=(0.001, 3),
    sd_floor=0.01,
):
    """
    Batch version of spike_detect_rt().
    Produces identical recursive behaviour to the R implementation.
    """

    ts = ts.sort_values(timestamp_col).copy()

    values = ts[value_col].to_numpy(dtype=float)
    times = pd.to_datetime(ts[timestamp_col])

    n = len(ts)

    mean = np.zeros(n)
    var = np.zeros(n)
    dev = np.zeros(n)
    z_score = np.zeros(n)
    spike = np.zeros(n, dtype=bool)

    # initialise exactly like R

    mean[0] = values[0]

    dev[0] = abs(values[0] * 0.1)

    var[0] = dev[0] ** 2

    z_score[0] = 0
    spike[0] = False

    prev_time = times.iloc[0]
    prev_mean = mean[0]
    prev_var = var[0]
    prev_dev = dev[0]

    for i in range(1, n):

        dt = (
            times.iloc[i] - prev_time
        ).total_seconds() / 60.0

        alpha = 1 - np.exp(-dt / halflife_mins)

        running_mean = (
            (1 - alpha) * prev_mean
            + alpha * values[i]
        )

        this_dev = abs(values[i] - running_mean)

        this_var = (
            (1 - alpha) * prev_var
            + alpha * (0.9 * prev_dev + 0.1 * this_dev) ** 2
        )

        this_z = (
            this_dev
            / max(np.sqrt(this_var), sd_floor)
        )

        is_spike = (
            this_z > z_threshold[1]
            or this_z < z_threshold[0]
        )

        weight = 0.1 if is_spike else 1.0

        running_mean = (
            (1 - weight) * prev_mean
            + weight * running_mean
        )

        this_var = (
            (1 - weight) * prev_var
            + weight * this_var
        )

        mean[i] = running_mean
        var[i] = this_var
        dev[i] = this_dev
        z_score[i] = this_z
        spike[i] = is_spike

        prev_time = times.iloc[i]
        prev_mean = running_mean
        prev_var = this_var
        prev_dev = this_dev

    ts["local_running_mean"] = mean
    ts["local_running_var"] = var
    ts["local_dev"] = dev
    ts["local_z_score"] = z_score
    ts["local_is_spike"] = spike

    return ts


def ts_anom_rt(
    ts,
    value_col="value",
    timestamp_col="observation_ts",
    max_dupes=3,
    prec=1e-4,
    halflife_mins=120,
    z_threshold=(0.001, 3),
    sd_floor=0.01,
):
    """
    Wrapper matching the Spark-style dataframe workflow.
    """

    ts = ts.dropna(subset=['value']).sort_values(timestamp_col).copy()

    ts["local_is_duplicate"] = detect_duplicates(
        ts,
        value_col=value_col,
        max_dupes=max_dupes,
        prec=prec,
    )

    ts = ewma_spike_detection(
        ts,
        value_col=value_col,
        timestamp_col=timestamp_col,
        halflife_mins=halflife_mins,
        z_threshold=z_threshold,
        sd_floor=sd_floor,
    )

    return ts


def ts_anom_old(
    ts,
    window_hours=6,
    flatline_min_points=4,
    median_threshold_pct=0.1,
    std_dev_multiplier=3.0,
    check_overwrite=False
):
    """
    Replicates the Spark QA logic.

    Required columns:
        station_id
        dim_parameter_sk
        observation_ts
        value
        quality
        OVERWRITE
        abs360
        sqi
        range_from
        range_to
    """

    ts = ts.dropna(subset=['value']).sort_values("observation_ts").copy()
    ts["observation_ts"] = pd.to_datetime(ts["observation_ts"])
    ts = ts.sort_values("observation_ts").reset_index(drop=True)

    def rolling_stats(frame, window_hours):
        frame = frame.sort_values("observation_ts").copy()

        timestamps = frame["observation_ts"]
        values = frame["value"]

        rolling_median = []
        rolling_std_dev = []

        window = pd.Timedelta(hours=window_hours)

        for current_ts in timestamps:
            mask = (
                (timestamps >= current_ts - window)
                & (timestamps <= current_ts + window)
            )
            window_values = values[mask]

            rolling_median.append(window_values.median())
            rolling_std_dev.append(window_values.std())

        frame["rolling_median"] = rolling_median
        frame["rolling_std_dev"] = rolling_std_dev

        return frame

    # Apply rolling statistics to the full time series directly, without grouping.
    ts = rolling_stats(ts, window_hours)

    # Thresholds
    ts["threshold_median_pct"] = ts["rolling_median"] * median_threshold_pct
    ts["threshold_std_dev"] = ts["rolling_std_dev"] * std_dev_multiplier
    ts["threshold_used"] = np.maximum(
        ts["threshold_median_pct"],
        ts["threshold_std_dev"],
    )

    ts["upper_limit"] = ts["rolling_median"] + ts["threshold_used"]
    ts["lower_limit"] = ts["rolling_median"] - ts["threshold_used"]

    # Spike detection
    ts["local_is_spike"] = (
        (ts["value"] > ts["upper_limit"])
        | (ts["value"] < ts["lower_limit"])
    )

    # Flatline detection
    rolling_min = ts["value"].rolling(flatline_min_points).min()
    rolling_max = ts["value"].rolling(flatline_min_points).max()
    ts["local_is_flatline"] = rolling_min.eq(rolling_max)

    # Default = good quality
    ts["quality_checked"] = 1020

    if check_overwrite:
        overwrite = (
            ts["OVERWRITE"]
            .fillna(True)
            .replace({"TRUE": True, "FALSE": False, True: True, False: False})
            .astype(bool)
        )
    else:
        return ts

    # Preserve existing quality when overwrite disabled
    mask = ~overwrite
    ts.loc[mask, "quality_checked"] = ts.loc[mask, "quality"]

    # First-match-wins logic (same as Spark when chain)
    mask = overwrite & ts["local_is_spike"]
    ts.loc[mask, "quality_checked"] = 2030

    mask = overwrite & ~ts["local_is_spike"] & ts["local_is_flatline"]
    ts.loc[mask, "quality_checked"] = 3214


    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & ts["abs360"].notna()
        & (ts["abs360"] > 0.8)
    )
    ts.loc[mask, "quality_checked"] = 3062

    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & ts["sqi"].notna()
        & (ts["sqi"] < 0.8)
    )
    ts.loc[mask, "quality_checked"] = 3061

    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & (ts["value"] < ts["range_from"])
    )
    ts.loc[mask, "quality_checked"] = 2011

    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & (ts["value"] > ts["range_to"])
    )
    ts.loc[mask, "quality_checked"] = 2012

    return ts

def ts_anom_fixed_point_window(
    ts,
    window_hours=6,
    flatline_min_points=4,
    median_threshold_pct=0.1,
    std_dev_multiplier=3.0,
    check_overwrite=False
):
    """
    Replicates the Spark QA logic.

    Required columns:
        station_id
        dim_parameter_sk
        observation_ts
        value
        quality
        OVERWRITE
        abs360
        sqi
        range_from
        range_to
    """

    ts = ts.dropna(subset=['value']).sort_values("observation_ts").copy()
    ts["observation_ts"] = pd.to_datetime(ts["observation_ts"])
    ts = ts.sort_values("observation_ts").reset_index(drop=True)

    def rolling_stats(frame, window_hours):
        frame = frame.sort_values("observation_ts").copy()

        # Calculate median timestep in hours
        time_diff = (
            frame["observation_ts"]
            .diff()
            .dt.total_seconds()
            .div(3600)
        )

        interval = max(
            1,
            int(round(window_hours / time_diff.median()))
        )

        values = frame["value"]

        frame["rolling_median"] = (
            values.rolling(
                window=interval,
                center=True,
                min_periods=1
            )
            .median()
        )

        frame["rolling_std_dev"] = (
            values.rolling(
                window=interval,
                center=True,
                min_periods=1
            )
            .std()
        )

        return frame

    # Apply rolling statistics to the full time series directly, without grouping.
    ts = rolling_stats(ts, window_hours)

    # Thresholds
    ts["threshold_median_pct"] = ts["rolling_median"] * median_threshold_pct
    ts["threshold_std_dev"] = ts["rolling_std_dev"] * std_dev_multiplier
    ts["threshold_used"] = np.maximum(
        ts["threshold_median_pct"],
        ts["threshold_std_dev"],
    )

    ts["upper_limit"] = ts["rolling_median"] + ts["threshold_used"]
    ts["lower_limit"] = ts["rolling_median"] - ts["threshold_used"]

    # Spike detection
    ts["local_is_spike"] = (
        (ts["value"] > ts["upper_limit"])
        | (ts["value"] < ts["lower_limit"])
    )

    # Flatline detection
    rolling_min = ts["value"].rolling(flatline_min_points).min()
    rolling_max = ts["value"].rolling(flatline_min_points).max()
    ts["local_is_flatline"] = rolling_min.eq(rolling_max)

    # Default = good quality
    ts["quality_checked"] = 1020

    if check_overwrite:
        overwrite = (
            ts["OVERWRITE"]
            .fillna(True)
            .replace({"TRUE": True, "FALSE": False, True: True, False: False})
            .astype(bool)
        )
    else:
        return ts

    # Preserve existing quality when overwrite disabled
    mask = ~overwrite
    ts.loc[mask, "quality_checked"] = ts.loc[mask, "quality"]

    # First-match-wins logic (same as Spark when chain)
    mask = overwrite & ts["local_is_spike"]
    ts.loc[mask, "quality_checked"] = 2030

    mask = overwrite & ~ts["local_is_spike"] & ts["local_is_flatline"]
    ts.loc[mask, "quality_checked"] = 3214


    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & ts["abs360"].notna()
        & (ts["abs360"] > 0.8)
    )
    ts.loc[mask, "quality_checked"] = 3062

    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & ts["sqi"].notna()
        & (ts["sqi"] < 0.8)
    )
    ts.loc[mask, "quality_checked"] = 3061

    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & (ts["value"] < ts["range_from"])
    )
    ts.loc[mask, "quality_checked"] = 2011

    mask = (
        overwrite
        & ~ts["local_is_spike"]
        & ~ts["local_is_flatline"]
        & (ts["value"] > ts["range_to"])
    )
    ts.loc[mask, "quality_checked"] = 2012

    return ts