# ACG

ACG generates piano music in two stages. The first model creates a piano-roll
sketch at one-eighth of the target time resolution. The second model uses that
sketch to generate the full-resolution piano roll. You can also supply your own
sketch and run the second stage on its own.

## Model

Both stages use the same hierarchical Transformer architecture with separate
weights. A 12-layer decoder predicts a feature vector for the next group of
notes. A 6-layer decoder then generates the group's 44 tokens, covering 88
pitches across four time steps.
