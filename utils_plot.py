import matplotlib.pyplot as plt

# Thomas
# validation_rates = [
#     48.20,
#     60.10,
#     60.80,
#     61.50,
#     65.00,
#     49.80,
#     61.35,
#     61.20,
#     53.80,
#     58.65,
#     61.70,
#     62,
#     53.40,
#     62.35,
#     66.30,
#     66.15,
#     63.20,
# ]
# k = [64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320]

# Guillaume
validation_rates = [
    47.25,
    59.20,
    61.00,
    56.85,
    50.20,
    57.10,
    50.30,
    49.80,
    54.15,
    60.90,
    57.95,
    63.55,
    62.30,
    63.80,
    67.70,
    55.05,
    69.30,
    66.05,
    72.25,
    67.05,
    65.90,
]
k = [
    64,
    80,
    96,
    112,
    128,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
    272,
    288,
    304,
    320,
    336,
    352,
    368,
    384,
]


plt.plot(k, validation_rates)
# affiche les % de validation_rates sur les points
for i, j in zip(k, validation_rates):
    plt.annotate(str(j) + "%", xy=(i + 1, j + 1))
plt.scatter(k, validation_rates)
plt.xlabel("k")
plt.ylabel("validation rate")
plt.show()
