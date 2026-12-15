"""Loading the event data and describing the sample."""

import pandas as pd

from auxiliary import settings


def load_events():
    """All game x sale-event rows built by the pipeline (pipeline/04b_build_events.py)."""
    if not settings.EVENTS.exists():
        raise FileNotFoundError(
            f"{settings.EVENTS} is missing. Copy events.parquet and events_daily.parquet "
            "from the pipeline's data folder into data/ (see README)."
        )
    return pd.read_parquet(settings.EVENTS)


def load_daily():
    """Daily reviews from day -21 to +56 around each event (paged games only)."""
    return pd.read_parquet(settings.EVENTS_DAILY)


def analysis_sample(events):
    """Rows used for the main estimates, with the outcomes they need present."""
    keep = events["analysis_sample"]
    cols = ["y_during", "r_during", "y_after", "y_pre_week", "pre_trend"]
    return events[keep].dropna(subset=cols).reset_index(drop=True)


def long_sample(main_df):
    """Game-events with six weeks of follow-up (needed for the net outcomes)."""
    return main_df.dropna(subset=["y_net", "r_net"]).reset_index(drop=True)


def print_samples(events, main_df, long_df):
    print(
        f"{len(events):,} game-events: {events['app_id'].nunique():,} games x "
        f"{events['sale'].nunique()} sales"
    )
    print(
        f"Analysis sample: {len(main_df):,} game-events from "
        f"{main_df['app_id'].nunique():,} games, {main_df['discounted'].mean():.0%} "
        f"discounted; {len(long_df):,} with six weeks of follow-up"
    )


def check_columns(events):
    """The notebook needs events built by the current pipeline (batch 5b onward)."""
    need = ["r_net", "r_net_lag", "lvl_during", "depth_bin", "base_rate", "band"]
    missing = [c for c in need if c not in events]
    if missing:
        raise ValueError(
            f"data/events.parquet lacks {missing}: "
            "rebuild it with pipeline/04b_build_events.py"
        )


def band_summary(events):
    """Game-events and games per size band, with each band's sampling weight."""
    a = analysis_sample(events)
    order = ["small", "mid", "large", "very_large"]
    s = a.groupby("band").agg(
        game_events=("app_id", "size"),
        games=("app_id", "nunique"),
        discounted_pct=("discounted", "mean"),
        weight=("weight", "first"),
    )
    s["discounted_pct"] = (100 * s["discounted_pct"]).round(0)
    return s.reindex([b for b in order if b in s.index])


def exclusion_table(events):
    """How many game-events each exclusion rule removes (a row can fail several)."""
    rules = {
        "Too little review history around the event": ~events["coverage_ok"],
        "Price unknown": ~events["price_known"],
        "Released under 60 days before the event": events["too_new"],
        "Free or no regular price": events["free"],
        "Discounted in the 7 days before the event": events["pre_discount"],
    }
    out = pd.DataFrame(
        {
            "rule": list(rules),
            "game_events_removed": [int(m.sum()) for m in rules.values()],
        }
    )
    total = pd.DataFrame(
        {
            "rule": ["Analysis sample (kept)"],
            "game_events_removed": [int(events["analysis_sample"].sum())],
        }
    )
    return pd.concat([out, total], ignore_index=True)


def event_summary(events):
    """Per sale event: games in the analysis sample, share discounted, median discount."""
    a = analysis_sample(events)
    s = a.groupby("sale", sort=False).agg(
        games=("app_id", "size"),
        share_discounted=("discounted", "mean"),
        median_cut_pct=("cut", lambda c: c[c > 0].median()),
    )
    s["share_discounted"] = (100 * s["share_discounted"]).round(0)
    return s.rename(columns={"share_discounted": "discounted_pct"})
