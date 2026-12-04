from pathlib import Path

import pandas as pd

rates = pd.read_csv(Path(__file__).parent / "data" / "weighted_rates.csv")
table = rates.pivot(
    index="outcome", columns="exposure_group_human_beta", values="weighted_rate_pct"
)
table = table[["Low", "Mid", "High"]]
table["High minus Low (pp)"] = table["High"] - table["Low"]
print(table.round(2).to_string())
