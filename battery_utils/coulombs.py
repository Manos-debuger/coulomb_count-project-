
from __future__ import annotations
import pandas as pd

def compute_coulombs(
    df: pd.DataFrame,
    time_col: str = "cell_time",
    current_col: str = "cur",
    bid_col: str = "code",
    soc_col: str = "soc"   # added soc_col so we can stop at max SoC
) -> pd.DataFrame:
 
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([bid_col, time_col]).reset_index(drop=True)

    def _compute(group: pd.DataFrame) -> pd.DataFrame:
        group = group.copy()

        # --- NEW: find first maximum SoC and truncate ---
        max_soc_idx = group[soc_col].idxmax()
        cutoff_time = group.loc[max_soc_idx, time_col]
        group = group[group[time_col] <= cutoff_time]

        # normal coulomb counting
        group["delta_t"] = group[time_col].diff().dt.total_seconds().fillna(0)
        group["coulombs"] = group[current_col] * group["delta_t"]
        group["cum_coulomb"] = group["coulombs"].cumsum()
        group["capacity_Ah"] = group["cum_coulomb"] / 3600.0
        return group

    df = df.groupby(bid_col, group_keys=False).apply(_compute)

    return df


def compute_coulombs_and_extract(
    df: pd.DataFrame,
    time_col: str = "created_at",
    current_col: str = "cur",
    bid_col: str = "code",
    soc_col: str = "soc"
) -> tuple[pd.DataFrame, pd.DataFrame]:
   
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([bid_col, time_col]).reset_index(drop=True)

    def _compute(group: pd.DataFrame) -> pd.DataFrame:
        group = group.copy()

        #  stop at first maximum SoC 
        max_soc_idx = group[soc_col].idxmax()
        cutoff_time = group.loc[max_soc_idx, time_col]
        group = group[group[time_col] <= cutoff_time] #this is to stove

        # compute coulomb counting
        group["delta_t"] = group[time_col].diff().dt.total_seconds().fillna(0)
        group["coulombs"] = group[current_col] * group["delta_t"]
        group["cum_coulomb"] = group["coulombs"].cumsum()
        group["capacity_Ah"] = group["cum_coulomb"] / 3600.0
        return group

    full_df = df.groupby(bid_col, group_keys=False).apply(_compute) # this is to group the batteries by their BID number

    # for exporting the data to csv format
    export_rows = []
    for bid, group in full_df.groupby(bid_col):
        group = group.sort_values(time_col)

        min_soc = group[soc_col].min()
        after_min = group[group[soc_col] >= min_soc] # to ensure the data exported has only batteries with fully charged soc 
        soc_90 = after_min[after_min[soc_col] >= 90] 

        if not soc_90.empty:
            export_rows.append(soc_90.iloc[-1])

    export_df = pd.DataFrame(export_rows)

    return full_df, export_df


