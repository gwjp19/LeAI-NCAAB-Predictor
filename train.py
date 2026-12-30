import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from model import LeAI

GAMES = 30                  
EPOCHS, SEEDS = 4, 4        
TEST = 2026

d = torch.load("data/inputs.pt")


def team(rows, i, mine, theirs, site):
    rows = rows[:, -GAMES:]
    empty, r = rows < 0, rows.clamp(min=0)
    last_season = (d["row_season"][r] < d["season"][i, None]).float()
    days_ago = (d["day"][i, None] - d["row_day"][r]).float() / 100
    past = torch.cat([d["past"][r], last_season[..., None], days_ago[..., None]], 2)
    past = past.masked_fill(empty[..., None], 0.0)
    tonight = torch.cat([mine, theirs, site[:, None]], 1)       # repeated on every row
    return torch.cat([past, tonight[:, None].expand(-1, GAMES, -1)], 2)


def day_batch(i):
    """Every team playing that day: all the team A's, then all the team B's."""
    a, b, site = d["before_a"][i], d["before_b"][i], d["site"][i]
    return torch.cat([team(d["A"][i], i, a, b, site), team(d["B"][i], i, b, a, -site)])


def score(model, i):
    s = model(day_batch(i))
    return s[:len(i)] - s[len(i):]


def by_day(games):
    day = d["day"][games]
    return [games[day == x] for x in day.unique()]


def train_one(seed, train, test):
    torch.manual_seed(seed)
    model = AdamJama(day_batch(train[0]).shape[-1])
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(EPOCHS):
        model.train()
        for k in torch.randperm(len(train)):
            loss = loss_fn(score(model, train[k]), d["win"][train[k]])
            opt.zero_grad()
            loss.backward()
            opt.step()
            average.update_parameters(model)
        print(f"run {seed + 1}, epoch {epoch + 1}", flush=True)
    average.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(score(average, i)) for i in test])


def logistic(train, test):
    """The score to beat: logistic regression on the ratings, players out and home court."""
    x = torch.cat([d["before_a"] - d["before_b"], d["site"][:, None]], 1)
    line = nn.Linear(3, 1, bias=False)
    opt = torch.optim.LBFGS(line.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(line(x[train]).squeeze(1), d["win"][train])
        loss.backward()
        return loss

    opt.step(step)
    with torch.no_grad():
        return torch.sigmoid(line(x[test]).squeeze(1))


def log_loss(p, win):
    return nn.functional.binary_cross_entropy(p, win, reduction="none")


if __name__ == "__main__":
    train = by_day(torch.where(d["season"] < TEST)[0])
    test = by_day(torch.where(d["season"] == TEST)[0])
    p = torch.stack([train_one(s, train, test) for s in range(SEEDS)]).mean(0)
    train, test = torch.cat(train), torch.cat(test)
    win, base = d["win"][test], logistic(train, test)
    print(f"\n{len(test)} games in 2025-26")
    for name, q in [("transformer", p), ("logistic", base)]:
        print(f"{name:<12} log loss {log_loss(q, win).mean():.4f}   winners picked {((q > .5) == (win == 1)).float().mean():.1%}")
    gain = log_loss(base, win) - log_loss(p, win)
    print(f"transformer better by {gain.mean():.4f} +/- {2 * gain.std() / len(gain) ** .5:.4f}")
