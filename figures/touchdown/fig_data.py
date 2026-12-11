import glob
import pandas as pd
S = "/tmp/claude-1000/-home-linok-Downloads-valnet/db362ba2-ba84-4bfc-a4b9-6a58549b6cef/scratchpad"
ends = pd.read_csv(f"{S}/flight_ends.csv", dtype={"seq": str})

def load(tag):
    d = pd.concat(pd.read_csv(f, dtype={"seq": str}) for f in glob.glob(f"{S}/td_{tag}/*.csv"))
    d["dsn"] = d.ds.str[13:]
    d = d.merge(ends[["ds", "seq", "td"]].rename(columns={"ds": "dsn"}), on=["dsn", "seq"], how="left")
    d["since_td"] = d.past_m - d.td
    d["flight"] = d.dsn + "_" + d.seq
    return d

SEGMENTS = [("Approach\n1.5 km to 150 m out", lambda d: (d.past_m >= -1500) & (d.past_m < -150)),
            ("0-200 m past\nthreshold", lambda d: (d.past_m >= 0) & (d.past_m < 200)),
            ("200 m past\nto touchdown", lambda d: (d.past_m >= 200) & (d.since_td < 0)),
            ("Touchdown\nto end of rollout", lambda d: d.since_td >= 0)]
