from deltalake import DeltaTable
from azure.identity import AzureCliCredential
import pandas as pd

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
    params = pd.read_parquet(
        uri,
        storage_options={
            "credential": credential,
        },
        engine="pyarrow",
    )
    #schema = dt.schema()
    #print(schema)
    
    return(dt)


