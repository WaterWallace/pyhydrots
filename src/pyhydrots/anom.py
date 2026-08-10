import numpy as np
import pandas as pd

def spike_detect_rt():
    print("spike detection")

def drift_detect_rt():
    print("drift detection")

def dupe_detect_rt():
    print("drift detection")

def anom_rt():
    print("drift detection")


def ts_anom_old(
    ts,
    window_hours=24,
    flatline_min_points=4,
    median_threshold_pct=0.2,
    std_dev_multiplier=3.0,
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

    ts = ts.copy()

    ts["observation_ts"] = pd.to_datetime(ts["observation_ts"])

    def rolling_stats(group):

        group = group.sort_values("observation_ts").copy()

        timestamps = group["observation_ts"]
        values = group["value"]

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

        group["rolling_median"] = rolling_median
        group["rolling_std_dev"] = rolling_std_dev

        return group

    # Spark rangeBetween equivalent
    ts = (
        ts.groupby(
            ["station_id", "dim_parameter_sk"],
            group_keys=False,
        )
        .apply(rolling_stats)
    )

    # Thresholds
    ts["threshold_median_pct"] = (
        ts["rolling_median"] * median_threshold_pct
    )

    ts["threshold_std_dev"] = (
        ts["rolling_std_dev"] * std_dev_multiplier
    )

    ts["threshold_used"] = np.maximum(
        ts["threshold_median_pct"],
        ts["threshold_std_dev"],
    )

    ts["upper_limit"] = (
        ts["rolling_median"] + ts["threshold_used"]
    )

    ts["lower_limit"] = (
        ts["rolling_median"] - ts["threshold_used"]
    )

    # Spike detection
    ts["is_spike"] = (
        (ts["value"] > ts["upper_limit"])
        | (ts["value"] < ts["lower_limit"])
    )

    # Flatline detection
    rolling_min = (
        ts.groupby(
            ["station_id", "dim_parameter_sk"]
        )["value"]
        .rolling(flatline_min_points)
        .min()
        .reset_index(level=[0, 1], drop=True)
    )

    rolling_max = (
        ts.groupby(
            ["station_id", "dim_parameter_sk"]
        )["value"]
        .rolling(flatline_min_points)
        .max()
        .reset_index(level=[0, 1], drop=True)
    )

    ts["is_flatline"] = rolling_min.eq(rolling_max)

    # Default = good quality
    ts["quality_checked"] = 1020

    # Preserve existing quality when overwrite disabled
    mask = ~ts["OVERWRITE"]
    ts.loc[mask, "quality_checked"] = ts.loc[mask, "quality"]

    # First-match-wins logic (same as Spark when chain)

    mask = (
        ts["OVERWRITE"]
        & ts["is_spike"]
    )
    ts.loc[mask, "quality_checked"] = 2030

    mask = (
        ts["OVERWRITE"]
        & ~ts["is_spike"]
        & ts["is_flatline"]
    )
    ts.loc[mask, "quality_checked"] = 3214

    mask = (
        ts["OVERWRITE"]
        & ~ts["is_spike"]
        & ~ts["is_flatline"]
        & ts["abs360"].notna()
        & (ts["abs360"] > 0.8)
    )
    ts.loc[mask, "quality_checked"] = 3062

    mask = (
        ts["OVERWRITE"]
        & ~ts["is_spike"]
        & ~ts["is_flatline"]
        & ts["sqi"].notna()
        & (ts["sqi"] < 0.8)
    )
    ts.loc[mask, "quality_checked"] = 3061

    mask = (
        ts["OVERWRITE"]
        & ~ts["is_spike"]
        & ~ts["is_flatline"]
        & (ts["value"] < ts["range_from"])
    )
    ts.loc[mask, "quality_checked"] = 2011

    mask = (
        ts["OVERWRITE"]
        & ~ts["is_spike"]
        & ~ts["is_flatline"]
        & (ts["value"] > ts["range_to"])
    )
    ts.loc[mask, "quality_checked"] = 2012

    return ts