
import json
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parents[1]

EVENT_FILE = ROOT / "data/raw/events/3754010.json"
LINEUP_FILE = ROOT / "data/raw/lineups/3754010.json"


# ============================================
# 1. LOAD EVENT DATA
# ============================================

with EVENT_FILE.open("r", encoding="utf-8") as f:
    events = json.load(f)

print("=" * 60)
print("EVENT DATA EXPLORATION")
print("=" * 60)

print("Total events:", len(events))


# ============================================
# 2. UNDERSTAND EVENT TYPES
# ============================================

event_types = Counter(
    event.get("type", {}).get("name", "Unknown")
    for event in events
)

print("\nEVENT TYPE DISTRIBUTION")

for event_type, count in event_types.most_common(20):
    print(f"{event_type:<25} {count}")


# ============================================
# 3. EXTRACT TEAM INFORMATION
# ============================================

team_names = sorted({
    event["team"]["name"]
    for event in events
    if event.get("team")
})

print("\nTEAMS:", team_names)


# ============================================
# 4. ANALYSE SHOTS AND XG
# ============================================

team_shots = defaultdict(int)
team_xg = defaultdict(float)

for event in events:

    event_type = event.get("type", {}).get("name")

    if event_type != "Shot":
        continue

    team = (event.get("team") or {}).get("name")

    if not team:
        continue

    team_shots[team] += 1

    shot_data = event.get("shot") or {}

    xg = shot_data.get("statsbomb_xg") or 0

    team_xg[team] += xg


print("\nSHOOTING STATISTICS")

for team in team_names:

    print(
        f"{team:<25} "
        f"Shots: {team_shots[team]:<5} "
        f"xG: {team_xg[team]:.3f}"
    )


# ============================================
# 5. ANALYSE PASSES
# ============================================

team_passes = defaultdict(int)
team_completed_passes = defaultdict(int)

for event in events:

    if event.get("type", {}).get("name") != "Pass":
        continue

    team = (event.get("team") or {}).get("name")

    if not team:
        continue

    team_passes[team] += 1

    pass_data = event.get("pass") or {}

    # In StatsBomb event data, a missing pass outcome
    # generally indicates a completed pass.
    if not pass_data.get("outcome"):
        team_completed_passes[team] += 1


print("\nPASSING STATISTICS")

for team in team_names:

    total = team_passes[team]
    completed = team_completed_passes[team]

    accuracy = (
        completed / total * 100
        if total else 0
    )

    print(
        f"{team:<25} "
        f"Passes: {total:<5} "
        f"Completed: {completed:<5} "
        f"Accuracy: {accuracy:.2f}%"
    )


# ============================================
# 6. ANALYSE PRESSURES
# ============================================

pressures = Counter()

for event in events:

    if event.get("type", {}).get("name") != "Pressure":
        continue

    team = (event.get("team") or {}).get("name")

    if team:
        pressures[team] += 1


print("\nPRESSURE STATISTICS")

for team in team_names:
    print(f"{team:<25} {pressures[team]}")


# ============================================
# 7. EXTRACT FORMATIONS
# ============================================

print("\nSTARTING FORMATIONS")

for event in events:

    if event.get("type", {}).get("name") != "Starting XI":
        continue

    team = (event.get("team") or {}).get("name")

    tactics = event.get("tactics") or {}

    formation = tactics.get("formation")

    players = tactics.get("lineup") or []

    print(
        f"{team:<25} "
        f"Formation: {formation} "
        f"Players: {len(players)}"
    )


# ============================================
# 8. LOAD LINEUP DATA
# ============================================

with LINEUP_FILE.open("r", encoding="utf-8") as f:
    lineups = json.load(f)

print("\nPLAYER LINEUP ANALYSIS")

for team_data in lineups:

    team = team_data["team_name"]

    players = team_data.get("lineup", [])

    starters = 0

    for player in players:

        positions = player.get("positions") or []

        is_starter = any(
            pos.get("start_reason") == "Starting XI"
            for pos in positions
        )

        if is_starter:
            starters += 1

    print(f"\n{team}")

    print("Total listed players:", len(players))
    print("Identified starters:", starters)

print("\nINSPECTION COMPLETED")
