import pandas as pd
import os, sys
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "data"))

import matplotlib.pyplot as plt
from data import water, water_transverse

along_channels = water.get_august_29_highPfin()
transverse_channels = water_transverse.get_dec_19_highPfin()

fig, ax = plt.subplots()
along_channels.calculate()
along_channels.plot(ax, label="Along channels", color='C0', symbol='o')
transverse_channels.calculate()
transverse_channels.plot(ax, label="Transverse channels", color='C1', symbol='x')
ax.grid()
fig.savefig("water-plots-feed-pressure-comparison.png", dpi=300)
