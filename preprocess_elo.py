import pandas as pd
import numpy as np
import json

# Load data (assume data/vnl_players_2023.csv and vnl_matches_2023.csv are downloaded manually from Kaggle)
players = pd.read_csv('data/vnl_players_2023.csv')
matches = pd.read_csv('data/vnl_matches_2023.csv')

# Clean player data
players.fillna(0, inplace=True)
japanese_players = players[players['Country'] == 'Japan']
japanese_avg = japanese_players[['Age', 'Attack', 'Block', 'Serve', 'Set', 'Dig', 'Receive']].mean()
japanese_min = japanese_players[['Age', 'Attack', 'Block', 'Serve', 'Set', 'Dig', 'Receive']].min()

# Save benchmarks (optional, since now using pro video)
benchmarks = {'avg': japanese_avg.to_dict(), 'min': japanese_min.to_dict()}
with open('data/benchmarks.json', 'w') as f:
    json.dump(benchmarks, f)

# Calculate team ELO
teams = pd.unique(matches[['Team1', 'Team2']].values.ravel())
elo = {team: 1500 for team in teams}
K = 32

def update_elo(team_a, team_b, winner):
    ra, rb = elo[team_a], elo[team_b]
    ea = 1 / (1 + 10 ** ((rb - ra) / 400))
    eb = 1 - ea
    sa = 1 if winner == team_a else 0
    sb = 1 - sa
    elo[team_a] = ra + K * (sa - ea)
    elo[team_b] = rb + K * (sb - eb)

for _, row in matches.iterrows():
    update_elo(row['Team1'], row['Team2', row['Winner']])

players['ELO'] = players['Country'].map(elo)
players.to_csv('data/players_with_elo.csv', index=False)
print("Japanese Avg Stats:", benchmarks['avg'])
print("Team ELO Ratings:", elo)