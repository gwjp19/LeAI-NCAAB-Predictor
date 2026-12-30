from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch

URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_{0}_box/ncaa_mbb_{0}_box_{1}.parquet"
DATA = Path(__file__).parent / "data"
SEASONS = range(2011, 2027)         
LAST, NOW = 10, 40                  
HOME_EDGE = 0.0134                  
SCALE_UNTIL = 2024

def download(kind, season):
    path = DATA / f"{kind}_{season}.parquet"
    if not path.exists():
        print("downloading", path.name)
        tmp = path.with_suffix(".tmp")
        urlretrieve(URL.format(kind, season), tmp)
        tmp.rename(path)
    return path


def box_scores(season):
    """This team's and its opponent's numbers in each game."""
    b = pd.read_parquet(download("team", season))
    p = pd.read_parquet(download("player", season), columns=["contest_id", "team", "pf", "game_date"])
    b = b.merge(p.groupby(["contest_id", "team"], as_index=False).agg(pf=("pf", "sum"), date=("game_date", "first")),
                on=["contest_id", "team"])
    g = pd.DataFrame({
        "season": season, "game": b["contest_id"], "team": b["team"],
        "date": pd.to_datetime(b["date"], format="%m/%d/%Y"), "at_home": np.where(b["home"] == b["team"], 1, -1),
        "points": b["pts"], "fga": b["fga"], "orb": b["orb"], "trb": b["orb"].fillna(0) + b["drb"].fillna(0),
        "tov": b["to"], "fouls": b["pf"]})
    g["poss"] = b["fga"] - b["orb"] + b["to"] + 0.475 * b["fta"]
    g["ppp"] = g["points"] / g["poss"]
    g = g.drop_duplicates(["game", "team"])
    both = g.merge(g.drop(columns=["season", "date", "at_home"]), on="game", suffixes=("", "_opp"))
    return both[both["team"] != both["team_opp"]]


def players_out(season):
    """Share of a team's scoring plays that belongs to regulars who missed its last game."""
    b = pd.read_parquet(download("player", season),
                        columns=["contest_id", "game_date", "team", "clean_name", "player", "mins", "fgm", "ftm", "ast"])
    name = b["clean_name"].fillna(b["player"].str.replace(".", " ")).fillna("").str.lower()
    name = name.str.replace(r"[^a-z ]", "", regex=True).str.replace(r"\b(jr|sr|ii|iii|iv)\b", "", regex=True)
    b["name"] = name.str.replace(" ", "")
    b = b[(b["mins"] > 0) & ~b["name"].isin(["", "team"])].drop_duplicates(["contest_id", "team", "name"])
    b["date"] = pd.to_datetime(b["game_date"], format="%m/%d/%Y")
    b["scored"] = b["fgm"].fillna(0) + 0.475 * b["ftm"].fillna(0)
    b["part"] = b["scored"] + b["ast"].fillna(0)
    rows = []
    for team, x in b.groupby("team"):
        games = x[["contest_id", "date"]].drop_duplicates().sort_values(["date", "contest_id"])
        grid = {c: x.pivot(index="contest_id", columns="name", values=c).reindex(games["contest_id"]).fillna(0).to_numpy()
                for c in ["mins", "scored", "part"]}
        dates = games["date"].to_numpy()
        for day in np.unique(dates):
            n = (dates < day).sum()                         
            if n < 2:
                continue
            mins = grid["mins"][:n]
            played = (mins > 0).sum(0)
            regular = (played >= 2) & (mins.sum(0) / np.maximum(played, 1) >= 10)
            gone = regular & (mins[-1] == 0)
            rows.append((season, day, team, grid["part"][:n][:, gone].sum() / grid["scored"][:n].sum()))
    return pd.DataFrame(rows, columns=["season", "date", "team", "out"])


def scale(x, train):
    x = x.astype(float).replace([np.inf, -np.inf], np.nan)
    return torch.tensor(((x - x[train].mean()) / x[train].std()).clip(-6, 6).fillna(0).to_numpy(np.float32))


def main():
    t = pd.concat([box_scores(s) for s in SEASONS])
    t = t.sort_values(["date", "game", "team"]).reset_index(drop=True)

    drb, drb_opp = t["trb"] - t["orb"], t["trb_opp"] - t["orb_opp"]
    past = t[["fga", "orb", "trb", "tov", "fouls", "fga_opp", "orb_opp", "trb_opp", "tov_opp", "fouls_opp", "poss"]].copy()
    past["ppp"] = t["ppp"] - t["at_home"] * HOME_EDGE
    past["ppp_allowed"] = t["ppp_opp"] + t["at_home"] * HOME_EDGE
    past["drb"], past["drb_opp"] = drb, drb_opp
    past["orb_share"] = t["orb"] / (t["orb"] + drb_opp)
    past["orb_share_opp"] = t["orb_opp"] / (t["orb_opp"] + drb)

    ratings = pd.read_parquet(DATA / "ratings.parquet").rename(columns={"game_date": "date"})
    out = pd.concat([players_out(s) for s in SEASONS])
    key = ["season", "date", "team"]
    t = t.merge(ratings, on=key, how="left").merge(out, on=key, how="left")
    before = t[["rating", "out"]].assign(out=t["out"].fillna(0))

    train = t["season"].between(2012, SCALE_UNTIL)
    past, before = scale(past, train), scale(before, train)

    games_played = t.groupby(["season", "team"])["game"].transform("size")
    games_opp = t.groupby(["season", "team_opp"])["game"].transform("size")
    full = np.where(t["season"] == 2021, 15, 20)            # 2020-21 was a short season
    use = (t["team"] < t["team_opp"]) & (games_played >= full) & (games_opp >= full) & t["rating"].notna()
    a = t.index[use].to_numpy()
    other = pd.Series(t.index, index=pd.MultiIndex.from_arrays([t["game"], t["team"]]))
    b = other.loc[list(zip(t["game"][a], t["team_opp"][a]))].to_numpy()

    rows_of = {k: g.index.to_numpy() for k, g in t.groupby(["season", "team"])}
    dates, none = t["date"].to_numpy(), np.array([], dtype=int)

    def history(row):
        """Rows of the team's earlier games, newest last. -1 = no game."""
        season, team = t.at[row, "season"], t.at[row, "team"]
        now = rows_of[season, team]
        now = now[dates[now] < dates[row]][-NOW:]
        games = np.concatenate([rows_of.get((season - 1, team), none)[-LAST:], now])
        return np.concatenate([np.full(LAST + NOW - len(games), -1), games])

    past_a, past_b = np.stack([history(r) for r in a]), np.stack([history(r) for r in b])
    ok = (past_a >= 0).any(1) & (past_b >= 0).any(1)
    a, b, past_a, past_b = a[ok], b[ok], past_a[ok], past_b[ok]
    day = torch.tensor((t["date"] - pd.Timestamp("2010-01-01")).dt.days.to_numpy())
    season = torch.tensor(t["season"].to_numpy())
    torch.save({
        "past": past, "row_season": season, "row_day": day,
        "A": torch.tensor(past_a), "B": torch.tensor(past_b),
        "before_a": before[a], "before_b": before[b],
        "site": torch.tensor(t["site"].to_numpy()[a], dtype=torch.float32),     # 1 = team A at home, 0 = neutral
        "season": season[a], "day": day[a],
        "win": torch.tensor((t["points"] > t["points_opp"]).to_numpy()[a], dtype=torch.float32),
    }, DATA / "inputs.pt")
    print(len(a), "games saved to data/inputs.pt")


if __name__ == "__main__":
    main()
