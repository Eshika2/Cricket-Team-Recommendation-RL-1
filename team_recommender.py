import pandas as pd
import numpy as np
import random
from collections import defaultdict

NON_BOWLER_WICKETS = {
    "run out",
    "retired hurt",
    "obstructing the field",
    "retired out",
}


def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()

    d["start_date"] = pd.to_datetime(d["start_date"], errors="coerce")

    for col in ["venue", "batting_team", "bowling_team", "striker", "bowler", "wicket_type", "player_dismissed"]:
        if col in d.columns:
            d[col] = d[col].astype(str).str.strip()

    numeric_cols = ["runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes", "penalty"]
    for col in numeric_cols:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0)

    d["is_legal_ball"] = ((d["wides"] == 0) & (d["noballs"] == 0)).astype(int)

    d["wicket_type_clean"] = d["wicket_type"].astype(str).str.lower().str.strip()

    d["is_bowler_wicket"] = (
        d["player_dismissed"].notna() &
        (d["player_dismissed"].astype(str).str.lower() != "nan") &
        (~d["wicket_type_clean"].isin(NON_BOWLER_WICKETS)) &
        (d["wicket_type_clean"] != "nan")
    ).astype(int)

    d["bowler_runs_conceded"] = (
        d["runs_off_bat"] + d["wides"] + d["noballs"] + d["penalty"]
    )

    return d


def build_context_player_stats(context_df: pd.DataFrame, selected_team: str) -> pd.DataFrame:
    selected_team_clean = selected_team.strip().lower()

    batting_data = context_df[
        context_df["batting_team"].astype(str).str.strip().str.lower() == selected_team_clean
    ].copy()

    bowling_data = context_df[
        context_df["bowling_team"].astype(str).str.strip().str.lower() == selected_team_clean
    ].copy()

    batting_stats = batting_data.groupby("striker").agg(
        batting_matches=("match_id", "nunique"),
        total_runs=("runs_off_bat", "sum"),
        balls_faced=("is_legal_ball", "sum")
    ).reset_index().rename(columns={"striker": "player"})

    batting_stats["strike_rate"] = np.where(
        batting_stats["balls_faced"] > 0,
        batting_stats["total_runs"] * 100 / batting_stats["balls_faced"],
        0
    )

    bowling_stats = bowling_data.groupby("bowler").agg(
        bowling_matches=("match_id", "nunique"),
        wickets=("is_bowler_wicket", "sum"),
        legal_balls=("is_legal_ball", "sum"),
        runs_conceded=("bowler_runs_conceded", "sum")
    ).reset_index().rename(columns={"bowler": "player"})

    bowling_stats["overs"] = bowling_stats["legal_balls"] / 6
    bowling_stats["economy_rate"] = np.where(
        bowling_stats["overs"] > 0,
        bowling_stats["runs_conceded"] / bowling_stats["overs"],
        0
    )

    player_stats = pd.merge(
        batting_stats,
        bowling_stats,
        on="player",
        how="outer"
    ).fillna(0)

    player_stats["team"] = selected_team

    def assign_role(row):
        runs = row["total_runs"]
        wickets = row["wickets"]
        balls_bowled = row["legal_balls"]

        if runs >= 50 and wickets >= 2:
            return "allrounder"
        elif wickets >= 3 or balls_bowled >= 24:
            return "bowler"
        else:
            return "batter"

    player_stats["role"] = player_stats.apply(assign_role, axis=1)

    player_stats["batting_reward"] = (
        player_stats["total_runs"] +
        player_stats["strike_rate"] * 0.2
    )

    player_stats["bowling_reward"] = (
        player_stats["wickets"] * 20.0 -
        player_stats["economy_rate"] * 2.0
    )

    def compute_reward(row):
        if row["role"] == "batter":
            return row["batting_reward"]
        elif row["role"] == "bowler":
            return row["bowling_reward"]
        else:
            return row["batting_reward"] + row["bowling_reward"]

    player_stats["reward"] = player_stats.apply(compute_reward, axis=1)

    player_stats = player_stats[player_stats["reward"] > 0].reset_index(drop=True)

    return player_stats


def get_best_available_context(
    data: pd.DataFrame,
    selected_team: str,
    opponent_team: str,
    selected_venue: str,
    start_year: int = 2023,
    end_year: int = 2026,
    req_batters: int = 5,
    req_bowlers: int = 3,
    req_allrounders: int = 3
):
    d = data.copy()

    d = d[
        (d["start_date"].dt.year >= start_year) &
        (d["start_date"].dt.year <= end_year)
    ].copy()

    d["venue_clean"] = d["venue"].astype(str).str.strip().str.lower()
    d["batting_team_clean"] = d["batting_team"].astype(str).str.strip().str.lower()
    d["bowling_team_clean"] = d["bowling_team"].astype(str).str.strip().str.lower()

    team = selected_team.strip().lower()
    opponent = opponent_team.strip().lower()
    venue = selected_venue.strip().lower()

    levels = []

    level1 = d[
        (
            ((d["batting_team_clean"] == team) & (d["bowling_team_clean"] == opponent)) |
            ((d["batting_team_clean"] == opponent) & (d["bowling_team_clean"] == team))
        ) &
        (d["venue_clean"] == venue)
    ]
    levels.append(("exact_team_vs_opponent_at_venue", level1))

    level2 = d[
        (
            ((d["batting_team_clean"] == team) & (d["bowling_team_clean"] == opponent)) |
            ((d["batting_team_clean"] == opponent) & (d["bowling_team_clean"] == team))
        )
    ]
    levels.append(("team_vs_opponent_any_venue", level2))

    level3 = d[
        (
            (d["batting_team_clean"] == team) |
            (d["bowling_team_clean"] == team)
        ) &
        (d["venue_clean"] == venue)
    ]
    levels.append(("team_at_venue_any_opponent", level3))

    level4 = d[
        (d["batting_team_clean"] == team) |
        (d["bowling_team_clean"] == team)
    ]
    levels.append(("team_overall", level4))

    for fallback_name, context_df in levels:
        if context_df.empty:
            continue

        context_player_stats = build_context_player_stats(context_df, selected_team)

        role_counts = context_player_stats["role"].value_counts().to_dict()

        batters = role_counts.get("batter", 0)
        bowlers = role_counts.get("bowler", 0)
        allrounders = role_counts.get("allrounder", 0)

        if batters >= req_batters and bowlers >= req_bowlers and allrounders >= req_allrounders:
            return context_df, context_player_stats, fallback_name

    return pd.DataFrame(), pd.DataFrame(), "no_sufficient_data"


class TeamSelectionEnv:
    def __init__(self, players_df, req_batters=5, req_bowlers=3, req_allrounders=3):
        self.players_df = players_df.reset_index(drop=True)
        self.req_batters = req_batters
        self.req_bowlers = req_bowlers
        self.req_allrounders = req_allrounders
        self.total_required = req_batters + req_bowlers + req_allrounders
        self.reset()

    def reset(self):
        self.selected_indices = []
        self.selected_players = []
        self.batters_count = 0
        self.bowlers_count = 0
        self.allrounders_count = 0
        return self._get_state()

    def _get_state(self):
        return (
            self.batters_count,
            self.bowlers_count,
            self.allrounders_count,
            len(self.selected_players)
        )

    def get_valid_actions(self):
        valid_actions = []

        for idx, row in self.players_df.iterrows():
            if idx in self.selected_indices:
                continue

            role = row["role"]

            if role == "batter" and self.batters_count < self.req_batters:
                valid_actions.append(idx)
            elif role == "bowler" and self.bowlers_count < self.req_bowlers:
                valid_actions.append(idx)
            elif role == "allrounder" and self.allrounders_count < self.req_allrounders:
                valid_actions.append(idx)

        return valid_actions

    def step(self, action):
        if action in self.selected_indices:
            return self._get_state(), -100, True, {"error": "Player already selected"}

        row = self.players_df.iloc[action]
        role = row["role"]
        reward = float(row["reward"])

        if role == "batter":
            self.batters_count += 1
        elif role == "bowler":
            self.bowlers_count += 1
        elif role == "allrounder":
            self.allrounders_count += 1

        self.selected_indices.append(action)
        self.selected_players.append(row["player"])

        done = len(self.selected_players) == self.total_required

        if done:
            reward += 50.0

        return self._get_state(), reward, done, {
            "player": row["player"],
            "role": role,
            "reward": reward
        }


def rl_recommend_team(player_pool, req_batters=5, req_bowlers=3, req_allrounders=3, episodes=3000):
    if player_pool.empty:
        return pd.DataFrame()

    env = TeamSelectionEnv(
        players_df=player_pool,
        req_batters=req_batters,
        req_bowlers=req_bowlers,
        req_allrounders=req_allrounders
    )

    q_table = defaultdict(float)

    alpha = 0.1
    gamma = 0.9
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995

    def choose_action(state, valid_actions, eps):
        if random.uniform(0, 1) < eps:
            return random.choice(valid_actions)

        q_values = [q_table[(state, action)] for action in valid_actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
        return random.choice(best_actions)

    for _ in range(episodes):
        state = env.reset()
        done = False

        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break

            action = choose_action(state, valid_actions, epsilon)
            next_state, reward, done, _ = env.step(action)

            next_valid_actions = env.get_valid_actions()
            max_future_q = max([q_table[(next_state, a)] for a in next_valid_actions], default=0)

            old_q = q_table[(state, action)]
            q_table[(state, action)] = old_q + alpha * (reward + gamma * max_future_q - old_q)

            state = next_state

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    state = env.reset()
    done = False
    final_selection = []

    while not done:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break

        q_values = [q_table[(state, action)] for action in valid_actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
        action = random.choice(best_actions)

        next_state, reward, done, info = env.step(action)

        final_selection.append({
            "player": info["player"],
            "role": info["role"],
            "reward": round(info["reward"], 2)
        })

        state = next_state

    return pd.DataFrame(final_selection)


def recommend_team(
    data: pd.DataFrame,
    selected_team: str,
    opponent_team: str,
    selected_venue: str,
    num_batters: int = 5,
    num_bowlers: int = 3,
    num_allrounders: int = 3,
    start_year: int = 2023,
    end_year: int = 2026,
    min_matches: int = 1
):
    del min_matches  # not used in RL version

    processed_data = preprocess_data(data)

    context_df, context_player_stats, fallback_used = get_best_available_context(
        data=processed_data,
        selected_team=selected_team,
        opponent_team=opponent_team,
        selected_venue=selected_venue,
        start_year=start_year,
        end_year=end_year,
        req_batters=num_batters,
        req_bowlers=num_bowlers,
        req_allrounders=num_allrounders
    )

    if fallback_used == "no_sufficient_data" or context_player_stats.empty:
        return {
            "error": "Not enough historical data to form a valid team recommendation.",
            "filters_used": {
                "team": selected_team,
                "opponent_team": opponent_team,
                "venue": selected_venue,
                "start_year": start_year,
                "end_year": end_year
            }
        }

    recommended_team_df = rl_recommend_team(
        player_pool=context_player_stats,
        req_batters=num_batters,
        req_bowlers=num_bowlers,
        req_allrounders=num_allrounders,
        episodes=3000
    )

    return {
        "filters_used": {
            "team": selected_team,
            "opponent_team": opponent_team,
            "venue": selected_venue,
            "start_year": start_year,
            "end_year": end_year
        },
        "fallback_used": fallback_used,
        "available_players": len(context_player_stats),
        "role_counts_in_pool": context_player_stats["role"].value_counts().to_dict(),
        "recommended_team": recommended_team_df.to_dict(orient="records")
    }