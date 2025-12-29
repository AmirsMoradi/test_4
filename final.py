import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from deap import base, creator, tools, algorithms
from xgboost import XGBRegressor
from xgboost import plot_importance
import seaborn as sns

# ---------------- Load Data ----------------
df = pd.read_csv("cleaned_2_wwt_data.csv")
features = ['cod', 'bod', 'tss', 'temp', 'ph', 'year', 'month']
targets = ['cod_out', 'bod_out', 'tss_out']
df = df.dropna(subset=features + targets)

train_df = df[df['year'] < 2023]
X_train = train_df[features]
y_train = train_df[targets]

# ---------------- Standardization ----------------
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)

scalers_y = {}
y_train_scaled = np.zeros_like(y_train.values)
for i, col in enumerate(targets):
    scalers_y[col] = StandardScaler()
    y_train_scaled[:, i] = scalers_y[col].fit_transform(y_train[[col]]).reshape(-1)

# ---------------- MLP Model Definition ----------------
def create_model(neurons=64, dropout=0.2):
    model = Sequential([
        Dense(neurons, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dropout(dropout),
        Dense(neurons // 2, activation='relu'),
        Dense(3)
    ])
    model.compile(optimizer=Adam(), loss='mse')
    return model

early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

# ---------------- MLP Before GA ----------------
model_pre = create_model(64, 0.2)
model_pre.fit(X_train_scaled, y_train_scaled, validation_split=0.1, epochs=300, batch_size=16, callbacks=[early_stop], verbose=0)
y_pred_scaled_pre = model_pre.predict(X_train_scaled)
y_pred_pre = np.column_stack([
    scalers_y[col].inverse_transform(y_pred_scaled_pre[:, i].reshape(-1, 1)).reshape(-1)
    for i, col in enumerate(targets)
])
print("\n--- Metrics Before GA ---")
for i, col in enumerate(targets):
    print(f"{col} → R²: {r2_score(y_train[col], y_pred_pre[:, i]):.4f}, "
          f"RMSE: {np.sqrt(mean_squared_error(y_train[col], y_pred_pre[:, i])):.4f}, "
          f"MAE: {mean_absolute_error(y_train[col], y_pred_pre[:, i]):.4f}")

# ---------------- GA Optimization ----------------
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)
toolbox = base.Toolbox()
toolbox.register("attr_int", random.randint, 32, 128)
toolbox.register("attr_float", random.uniform, 0.1, 0.5)
toolbox.register("individual", tools.initCycle, creator.Individual, (toolbox.attr_int, toolbox.attr_float), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

def eval_model(individual):
    neurons, dropout = int(individual[0]), float(individual[1])
    model = create_model(neurons, dropout)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    mse_scores = []
    for train_idx, val_idx in kf.split(X_train_scaled):
        X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
        y_tr, y_val = y_train_scaled[train_idx], y_train_scaled[val_idx]
        model.fit(X_tr, y_tr, epochs=10, batch_size=16, verbose=0)
        y_pred = model.predict(X_val, verbose=0)
        mse_scores.append(mean_squared_error(y_val, y_pred))
    return (np.mean(mse_scores),)

toolbox.register("evaluate", eval_model)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=10, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)

population = toolbox.population(n=8)
for gen in range(10):
    offspring = algorithms.varAnd(population, toolbox, cxpb=0.5, mutpb=0.2)
    for ind in offspring:
        ind[0] = max(32, min(128, ind[0]))
        ind[1] = max(0.1, min(0.5, ind[1]))
    fits = list(map(toolbox.evaluate, offspring))
    for fit, ind in zip(fits, offspring):
        ind.fitness.values = fit
    population = toolbox.select(offspring, k=len(population))

best_ind = tools.selBest(population, k=1)[0]
best_neurons, best_dropout = int(best_ind[0]), float(best_ind[1])
print(f"\nBest Individual → Neurons: {best_neurons}, Dropout: {best_dropout:.2f}")

# ---------------- MLP After GA ----------------
model_post = create_model(neurons=best_neurons, dropout=best_dropout)
model_post.fit(X_train_scaled, y_train_scaled, validation_split=0.1, epochs=300, batch_size=16, callbacks=[early_stop], verbose=0)
y_pred_scaled_post = model_post.predict(X_train_scaled)
y_pred_post = np.column_stack([
    scalers_y[col].inverse_transform(y_pred_scaled_post[:, i].reshape(-1, 1)).reshape(-1)
    for i, col in enumerate(targets)
])
print("\n--- Metrics After GA ---")
for i, col in enumerate(targets):
    print(f"{col} → R²: {r2_score(y_train[col], y_pred_post[:, i]):.4f}, "
          f"RMSE: {np.sqrt(mean_squared_error(y_train[col], y_pred_post[:, i])):.4f}, "
          f"MAE: {mean_absolute_error(y_train[col], y_pred_post[:, i]):.4f}")

# ---------------- XGBoost Training ----------------
print("\n--- XGBoost Metrics ---")
xgb_models = {}
for col in targets:
    model_xgb = XGBRegressor()
    model_xgb.fit(X_train, y_train[col])
    y_pred_xgb = model_xgb.predict(X_train)
    xgb_models[col] = model_xgb
    print(f"{col} → R²: {r2_score(y_train[col], y_pred_xgb):.4f}, "
          f"RMSE: {np.sqrt(mean_squared_error(y_train[col], y_pred_xgb)):.4f}, "
          f"MAE: {mean_absolute_error(y_train[col], y_pred_xgb):.4f}")

# ---------------- Future Prediction ----------------
future_dates = [(y, m) for y in range(2023, 2027) for m in range(1, 13)]
X_future = pd.DataFrame({
    'cod': [df['cod'].mean()] * len(future_dates),
    'bod': [df['bod'].mean()] * len(future_dates),
    'tss': [df['tss'].mean()] * len(future_dates),
    'temp': [df['temp'].mean()] * len(future_dates),
    'ph': [df['ph'].mean()] * len(future_dates),
    'year': [y for y, m in future_dates],
    'month': [m for y, m in future_dates]
})
y_future_pred = {col: xgb_models[col].predict(X_future) for col in targets}
future_results = pd.DataFrame(y_future_pred)
future_results['year'] = X_future['year']
future_results['month'] = X_future['month']
future_results.to_csv("monthly_predictions_2023_2026.csv", index=False)
print("\nMonthly future predictions saved to monthly_predictions_2023_2026.csv")

# ---------------- Plot XGBoost Results ----------------
plt.figure(figsize=(18, 5))
for i, col in enumerate(targets):
    plt.subplot(1, 3, i + 1)
    plt.plot(y_train[col].values, label="Actual", alpha=0.7)
    plt.plot(xgb_models[col].predict(X_train), label="Predicted", alpha=0.7)
    plt.title(f"{col.upper()} - Actual vs Predicted (XGBoost)")
    plt.xlabel("Samples")
    plt.ylabel(col)
    plt.legend()
plt.tight_layout()
plt.savefig("xgboost_results_comparison.png")
plt.show()
# ---------- 1. Trend Line Plot (Smoothed Actual vs Predicted) ----------
plt.figure(figsize=(18, 5))
for i, col in enumerate(targets):
    plt.subplot(1, 3, i + 1)
    actual = y_train[col].values
    predicted = xgb_models[col].predict(X_train)

    plt.plot(pd.Series(actual).rolling(window=10).mean(), label="Actual (Trend)", linestyle='--')
    plt.plot(pd.Series(predicted).rolling(window=10).mean(), label="Predicted (Trend)", linestyle='-')

    plt.title(f"{col.upper()} - Trend Line (Smoothed)")
    plt.xlabel("Samples")
    plt.ylabel(col)
    plt.legend()
plt.tight_layout()
plt.savefig("xgb_trend_line.png")
plt.show()

# ---------- 2. Error Distribution ----------
plt.figure(figsize=(18, 5))
for i, col in enumerate(targets):
    errors = xgb_models[col].predict(X_train) - y_train[col].values
    plt.subplot(1, 3, i + 1)
    sns.histplot(errors, kde=True, bins=30, color='orange')
    plt.title(f"{col.upper()} - Error Distribution")
    plt.xlabel("Prediction Error")
    plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("xgb_error_distribution.png")
plt.show()

# ---------- 3. Feature Importance ----------
for col in targets:
    plt.figure(figsize=(8, 5))
    plot_importance(xgb_models[col], title=f"Feature Importance - {col.upper()}", xlabel='F Score')
    plt.tight_layout()
    plt.savefig(f"xgb_feature_importance_{col}.png")
    plt.show()