from deltalake import DeltaTable
from azure.identity import AzureCliCredential
import pandas as pd
from datetime import datetime, timezone
import requests

def build_uri(file_system, storage_account, env, path):
    """
    Return an Azure uri

    Parameters
    ----------
    file_system : str
        ADLS Gen2 filesystem (container) name.

    storage_account : str
        Azure Storage Account name.

    env : str
        Environment suffix appended to the storage account name
        (e.g. ``dev``, ``test``, ``prod``).

    path : str
        Path to the Delta table within the filesystem.

    Notes
    -----
    The URI is constructed as:

    ``abfss://<file_system>@<storage_account><env>.dfs.core.windows.net/<path>``

    Example
    -------
    file_system = "lake-raw"
    storage_account = "wqinvlake"
    env = "dev"
    path = hydro/qaqc/data"
    """

    uri = (
        f"abfss://{file_system}"
        f"@{storage_account}{env}.dfs.core.windows.net/"
        f"{path}"
    )
    print(uri)
    
    return(uri)

def dt_platform_read(uri):
    """
    Return a Delta table from Azure Data Lake Storage Gen2.

    Notes
    -----
    The URI is constructed as:

    ``abfss://<file_system>@<storage_account><env>.dfs.core.windows.net/<path>``

    """
    dt = DeltaTable(
        uri,
        storage_options={
            "use_azure_cli": "true"
        },
    )

    current_version = dt.version()
    current_version

    # Get schema
    schema = dt.schema()
    print(schema)
    
    return(dt)

def parquet_platform_read(uri):
    
    credential = AzureCliCredential()
    df = pd.read_parquet(
        uri,
        storage_options={
            "credential": credential,
        },
        engine="pyarrow",
    )
    #schema = dt.schema()
    #print(schema)
    
    return(df)


def get_plot_data(dt, station_id, eio_name, start_time=None):
    """
    Retrieve a filtered subset of observations from a Delta table.

    Parameters
    ----------
    dt : deltalake.DeltaTable
        Source Delta table from data mart.
    station_id : str
        Station identifier.
    eio_name : str
        Observation parameter name.
    start_time : pandas.Timestamp or str, optional
        Return observations after this timestamp. Defaults to the Unix epoch.

    Returns
    -------
    pandas.DataFrame
        Filtered observations sorted by ``observation_ts``.
    """
    if start_time is None:
        start_time = pd.Timestamp("1970-01-01 00:00:00", tz="UTC")
    elif not isinstance(start_time, pd.Timestamp):
        start_time = pd.Timestamp(start_time, tz="UTC")

    df = dt.to_pandas(
        filters=[
            ("station_id", "=", station_id),
            ("eio_name", "=", eio_name),
            ("observation_ts", ">", start_time),
        ]
    )

    if "observation_ts" in df.columns:
        df["observation_ts"] = pd.to_datetime(df["observation_ts"], utc=True)

    df = df.sort_values("observation_ts")
    return df

def eio_hist(key, node_id, start_time=None, end_time=datetime.now(timezone.utc)):
    
    if start_time == None:
        start_time = datetime.now(timezone.utc) - pd.Timedelta(days=30)
    
    # if date time is a string "yyyy-mm-dd hh:mm:ss"
    # parse time string to datetime object
    if not isinstance(start_time, datetime):
        start_time = datetime.fromisoformat(start_time) 
    if not isinstance(end_time, datetime):
        end_time = datetime.fromisoformat(end_time)

    # convert to utc time and change format to eio
    start_time = start_time.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    end_time = end_time.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    url = "https://api.eagle.io/api/v1/historic/?params="+node_id+"(renderFormat:0.000)"+"&startTime="+start_time+"&endTime="+end_time+"&qualityExcluded=NONE"
    headers = {'X-Api-Key':key, 'Content-Type':"application/json"}

    print(url)

    r = requests.get(url=url, headers=headers)
    r.raise_for_status()
    x = r.json()

    df = pd.DataFrame(x['data'])
    # Check if the DataFrame is empty
    if df.empty:
        return None  # or return an empty DataFrame
    normalized_data = pd.json_normalize(df['f'])

    # Replacing the 'f' column in the original DataFrame with the normalized data
    df.drop(columns='f', inplace=True)  # Drop the existing 'f' column
    df = pd.concat([df, normalized_data], axis=1)  # Concatenate the normalized data

    #extract the name of the column from the J
    df['parameter'] = x['header']['columns']['0']['name']
    # Renaming the column '0.v' to a new name, e.g., 'new_column_name'
    df = df.rename(columns={'0.v': "value", '0.q': "quality", '0.a': "annotation"})
    # Convert the 'ts' column to datetime with milliseconds
    df['ts'] = pd.to_datetime(df['ts'], format='%Y-%m-%dT%H:%M:%S.%fZ')
    # return the updated DataFrame
    return(df)