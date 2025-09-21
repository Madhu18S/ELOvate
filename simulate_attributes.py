import pandas as pd
import numpy as np

players = pd.read_csv('data/players_with_elo.csv')
np.random.seed(42)
players['Height'] = np.random.normal(185, 10, len(players)).clip(170, 200)
players['Weight'] = np.random.normal(80, 10, len(players)).clip(60, 100)
players['SpikePower'] = np.random.normal(30, 5, len(players)).clip(20, 40)
players['ReactionTime'] = np.random.normal(0.35, 0.05, len(players)).clip(0.2, 0.5)
players['VerticalJump'] = np.random.normal(65, 10, len(players)).clip(50, 80)
players.to_csv('data/players_with_attributes.csv', index=False)