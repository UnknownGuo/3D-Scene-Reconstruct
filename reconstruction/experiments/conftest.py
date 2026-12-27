"""Keep historical experiments out of ordinary pytest discovery.

Some archived scripts start a private-data job when imported. The standalone
snapshot checks live under reports/scene-reconstruction, outside this tree.
"""

collect_ignore = ["pilots"]
