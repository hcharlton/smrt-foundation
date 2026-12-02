# Label ledger

A rung of n labels spends n / 2 on training and min(n / 2, 1,000,000) on selecting the pretraining milestone and the step, class-balanced. A class block takes every `stride`-th row of its pool; molecules are approximate (rows x min(stride, rows per molecule) / rows per molecule; rows per molecule: 5mC 173 in either class, m6A 51 positive and 337 negative).

## 5mC, consecutive windows (arm), arms

| rung | training labels | selection labels | labels spent | replicates | stride pos / neg | molecules per class in the training half, pos / neg |
|---|---|---|---|---|---|---|
| 1k | 500 | 500 | 1,000 | 25 | 1 / 1 | 1.4 / 1.4 |
| 2k | 1,000 | 1,000 | 2,000 | 25 | 1 / 1 | 2.9 / 2.9 |
| 3k | 1,500 | 1,500 | 3,000 | 25 | 1 / 1 | 4.3 / 4.3 |
| 5k | 2,500 | 2,500 | 5,000 | 25 | 1 / 1 | 7.2 / 7.2 |
| 10k | 5,000 | 5,000 | 10,000 | 25 | 1 / 1 | 14.5 / 14.5 |

## 5mC, one per molecule (main design), arms

| rung | training labels | selection labels | labels spent | replicates | stride pos / neg | molecules per class in the training half, pos / neg |
|---|---|---|---|---|---|---|
| 1k | 500 | 500 | 1,000 | 25 | 173 / 173 | 250.0 / 250.0 |
| 2k | 1,000 | 1,000 | 2,000 | 25 | 173 / 173 | 500.0 / 500.0 |
| 3k | 1,500 | 1,500 | 3,000 | 25 | 173 / 173 | 750.0 / 750.0 |
| 5k | 2,500 | 2,500 | 5,000 | 25 | 173 / 173 | 1,250.0 / 1,250.0 |
| 10k | 5,000 | 5,000 | 10,000 | 25 | 173 / 173 | 2,500.0 / 2,500.0 |
| 30k | 15,000 | 15,000 | 30,000 | 25 | 173 / 173 | 7,500.0 / 7,500.0 |
| 50k | 25,000 | 25,000 | 50,000 | 25 | 119 / 173 | 8,598.3 / 12,500.0 |
| 100k | 50,000 | 50,000 | 100,000 | 5 | 173 / 173 | 25,000.0 / 25,000.0 |
| 300k | 150,000 | 150,000 | 300,000 | 5 | 99 / 173 | 42,919.1 / 75,000.0 |
| 500k | 250,000 | 250,000 | 500,000 | 5 | 59 / 173 | 42,630.1 / 125,000.0 |
| 1M | 500,000 | 500,000 | 1,000,000 | 5 | 29 / 89 | 41,907.5 / 128,612.7 |
| 3M | 1,500,000 | 1,000,000 | 2,500,000 | 5 | 11 / 35 | 47,687.9 / 151,734.1 |
| 5M | 2,500,000 | 1,000,000 | 3,500,000 | 5 | 7 / 25 | 50,578.0 / 180,635.8 |

## 5mC, one per molecule (main design), recipe search

| rung | training labels | selection labels | labels spent | replicates | stride pos / neg | molecules per class in the training half, pos / neg |
|---|---|---|---|---|---|---|
| 1k | 500 | 500 | 1,000 | 3 | 173 / 173 | 250.0 / 250.0 |
| 2k | 1,000 | 1,000 | 2,000 | 3 | 173 / 173 | 500.0 / 500.0 |
| 5k | 2,500 | 2,500 | 5,000 | 3 | 173 / 173 | 1,250.0 / 1,250.0 |
| 10k | 5,000 | 5,000 | 10,000 | 3 | 173 / 173 | 2,500.0 / 2,500.0 |

## m6A, consecutive windows (arm), arms

| rung | training labels | selection labels | labels spent | replicates | stride pos / neg | molecules per class in the training half, pos / neg |
|---|---|---|---|---|---|---|
| 1k | 500 | 500 | 1,000 | 25 | 1 / 1 | 4.9 / 0.7 |
| 2k | 1,000 | 1,000 | 2,000 | 25 | 1 / 1 | 9.8 / 1.5 |
| 3k | 1,500 | 1,500 | 3,000 | 25 | 1 / 1 | 14.7 / 2.2 |
| 5k | 2,500 | 2,500 | 5,000 | 25 | 1 / 1 | 24.5 / 3.7 |
| 10k | 5,000 | 5,000 | 10,000 | 25 | 1 / 1 | 49.0 / 7.4 |

## m6A, one per molecule (main design), arms

| rung | training labels | selection labels | labels spent | replicates | stride pos / neg | molecules per class in the training half, pos / neg |
|---|---|---|---|---|---|---|
| 1k | 500 | 500 | 1,000 | 25 | 51 / 337 | 250.0 / 250.0 |
| 2k | 1,000 | 1,000 | 2,000 | 25 | 51 / 337 | 500.0 / 500.0 |
| 3k | 1,500 | 1,500 | 3,000 | 25 | 51 / 337 | 750.0 / 750.0 |
| 5k | 2,500 | 2,500 | 5,000 | 25 | 51 / 337 | 1,250.0 / 1,250.0 |
| 10k | 5,000 | 5,000 | 10,000 | 25 | 51 / 337 | 2,500.0 / 2,500.0 |
| 30k | 15,000 | 15,000 | 30,000 | 25 | 21 / 147 | 3,088.2 / 3,271.5 |
| 50k | 25,000 | 25,000 | 50,000 | 25 | 13 / 87 | 3,186.3 / 3,227.0 |
| 100k | 50,000 | 50,000 | 100,000 | 5 | 31 / 221 | 15,196.1 / 16,394.7 |
| 300k | 150,000 | 150,000 | 300,000 | 5 | 9 / 73 | 13,235.3 / 16,246.3 |
| 500k | 250,000 | 250,000 | 500,000 | 5 | 5 / 43 | 12,254.9 / 15,949.6 |
| 1M | 500,000 | 500,000 | 1,000,000 | 5 | 3 / 21 | 14,705.9 / 15,578.6 |
| 3M | 1,500,000 | 1,000,000 | 2,500,000 | 5 | 1 / 7 | 14,705.9 / 15,578.6 |
| 5M | 2,500,000 | 1,000,000 | 3,500,000 | 4 | 1 / 7 | 24,509.8 / 25,964.4 |

## Endpoint (val3, scored once per run; nothing is selected on it)

| benchmark | subset | class | rows | stride | rows of the class in val3 |
|---|---|---|---|---|---|
| 5mC | balanced_1m | pos | 500,000 | 21 | 10,700,024 |
| 5mC | balanced_1m | neg | 500,000 | 63 | 32,201,798 |
| m6A | natural_1m | pos | 129,133 | 9 | 1,176,515 |
| m6A | natural_1m | neg | 870,867 | 9 | 7,934,333 |

The from-scratch recipe search reads the partitions of replicates 25 to 27, which no arm reads: per width and rung, 3 label budgets of the rung beside the budget of a run.
