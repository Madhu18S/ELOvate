import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

players = pd.read_csv('data/players_with_attributes.csv')
features = ['Height', 'Weight', 'SpikePower', 'ReactionTime', 'VerticalJump']
targets = ['Attack', 'Block', 'Serve', 'Set', 'Dig', 'Receive']
X = players[features]
y = players[targets]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

with open('stats_model.pkl', 'wb') as f:
    pickle.dump(model, f)