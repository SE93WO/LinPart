"""The six losses of LinPart. Arguments shared by the modules, for B images with N tokens each:

tokens      [B, N, D]  features of the frozen backbone
parts       [B, K, N]  probability of each part slot
background  [B, N]     probability of the background slot
foreground  [B, N]     1 - background
"""
