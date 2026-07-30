from deltalake import DeltaTable

def dt_platform_read(file_system: str,
                     storage_account: str,
                     env: str,
                     path: str,
                     ):

    """
    Return a Delta table from Azure Data Lake Storage Gen2.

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

    dt = DeltaTable(
        uri,
        storage_options={
            "use_azure_cli": "true"
        },
    )
    return(dt)

