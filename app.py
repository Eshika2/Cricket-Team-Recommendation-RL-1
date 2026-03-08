from flask import Flask, request, jsonify
import pandas as pd
from team_recommender import recommend_team

app = Flask(__name__)

data = pd.read_csv("filtered_matches.csv")

@app.route("/recommend", methods=["POST"])
def recommend():
    content = request.get_json(force=True)

    my_team = content["my_team"]
    opponent_team = content["opponent_team"]
    venue = content["venue"]

    num_batters = int(content.get("batters", 5))
    num_bowlers = int(content.get("bowlers", 3))
    num_allrounders = int(content.get("allrounders", 3))

    start_year = int(content.get("start_year", 2023))
    end_year = int(content.get("end_year", 2026))
    min_matches = int(content.get("min_matches", 1))

    result = recommend_team(
        data=data,
        selected_team=my_team,
        opponent_team=opponent_team,
        selected_venue=venue,
        num_batters=num_batters,
        num_bowlers=num_bowlers,
        num_allrounders=num_allrounders,
        start_year=start_year,
        end_year=end_year,
        min_matches=min_matches
    )

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)