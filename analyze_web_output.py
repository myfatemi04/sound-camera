import json
import numpy as np

filename = 'localization_recordings/facing_right.json'

with open(filename, 'r') as file:
	localization_groups = json.load(file)

d = {}

for localization_group in localization_groups:
	for localization in localization_group:
		d[localization['date']] = localization

import matplotlib.pyplot as plt

dates = list(sorted(d.keys()))
X = [d[date]['x'] for date in dates]
Y = [d[date]['y'] for date in dates]
E = [d[date]['E'] for date in dates]

X = np.arctan(X)
Y = np.arctan(Y)
E = np.arctan(E)

def print_stats(label, data):
	mean = np.mean(data)
	std = np.std(data)
	print(f"{label}: mean={mean:.3f}, std={std:.3f}")

print_stats('X', X)
print_stats('Y', Y)

plt.scatter(X, Y)
plt.xlabel("X direction angle")
plt.ylabel("Y direction angle")
plt.xlim(-1, 1)
plt.ylim(-1, 1)
plt.show()
