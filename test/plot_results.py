import matplotlib.pyplot as plt
import re

data = """
1 => window_size=168, horizon=8760, naive : 0.2719085267536898, lgbm_train : 0.005181260305260166, lgbm_test : 0.007665063051571873, xgb_train : 0.002193727604399862, xgb_test : 0.011591017674084327
2 => window_size=192, horizon=8760, naive : 0.27100059790974396, lgbm_train : 0.004641178788238075, lgbm_test : 0.007903561156665823, xgb_train : 0.002150788730358376, xgb_test : 0.011102303848458691
3 => window_size=270, horizon=8760, naive : 0.2704855333528778, lgbm_train : 0.005175104674569889, lgbm_test : 0.010709318511080514, xgb_train : 0.0020028993582594814, xgb_test : 0.007936526434324272
4 => window_size=540, horizon=8760, naive : 0.2693060548491487, lgbm_train : 0.0042433266754023985, lgbm_test : 0.007459866158689323, xgb_train : 0.0016171101636744507, xgb_test : 0.007721780854650406
5 => window_size=1080, horizon=8760, naive : 0.2701974738392906, lgbm_train : 0.003635827702386325, lgbm_test : 0.00795603951895196, xgb_train : 0.0013504344189056436, xgb_test : 0.007847856406456159
6 => window_size=2160, horizon=8760, naive : 0.268603463604759, lgbm_train : 0.0031424031784894695, lgbm_test : 0.008279229775203466, xgb_train : 0.0010522763497490732, xgb_test : 0.00951534558137851
7 => window_size=4320, horizon=8760, naive : 0.27315579484949454, lgbm_train : 0.0023158854920794793, lgbm_test : 0.0077951057058418, xgb_train : 0.0007088566987482956, xgb_test : 0.0078092039481399795
8 => window_size=8760, horizon=8760, naive : 0.2719992627272717, lgbm_train : 0.0013050164116731164, lgbm_test : 0.008116221143895324, xgb_train : 0.0003576403547077307, xgb_test : 0.008491425846699352
"""

window_sizes = []
naive_rmses = []
lgbm_test_rmses = []
xgb_test_rmses = []

for line in data.strip().split('\n'):
    ws_match = re.search(r'window_size=(\d+)', line)
    naive_match = re.search(r'naive : ([\d.]+)', line)
    lgbm_match = re.search(r'lgbm_test : ([\d.]+)', line)
    xgb_match = re.search(r'xgb_test : ([\d.]+)', line)
    
    if ws_match:
        window_sizes.append(int(ws_match.group(1)))
    if naive_match:
        naive_rmses.append(float(naive_match.group(1)))
    if lgbm_match:
        lgbm_test_rmses.append(float(lgbm_match.group(1)))
    if xgb_match:
        xgb_test_rmses.append(float(xgb_match.group(1)))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))

# Plot 1: All models
ax1.plot(window_sizes, naive_rmses, marker='o', linestyle='-', label='Naive')
ax1.plot(window_sizes, lgbm_test_rmses, marker='o', linestyle='-', label='LGBM Test')
ax1.plot(window_sizes, xgb_test_rmses, marker='o', linestyle='-', label='XGB Test')
ax1.set_title('RMSE vs. Window Size (All Models)')
ax1.set_xlabel('Window Size')
ax1.set_ylabel('RMSE')
ax1.legend()
ax1.grid(True)
ax1.set_xticks(window_sizes)
ax1.set_xticklabels(window_sizes)

# Plot 2: LGBM and XGB
ax2.plot(window_sizes, lgbm_test_rmses, marker='o', linestyle='-', label='LGBM Test')
ax2.plot(window_sizes, xgb_test_rmses, marker='o', linestyle='-', label='XGB Test')
ax2.set_title('RMSE vs. Window Size (LGBM and XGB)')
ax2.set_xlabel('Window Size')
ax2.set_ylabel('RMSE')
ax2.legend()
ax2.grid(True)
ax2.set_xticks(window_sizes)
ax2.set_xticklabels(window_sizes)

# y축 범위 자동 조정
min_rmse = min(min(lgbm_test_rmses), min(xgb_test_rmses))
max_rmse = max(max(lgbm_test_rmses), max(xgb_test_rmses))
ax2.set_ylim([min_rmse * 0.9, max_rmse * 1.1])

plt.tight_layout()
plt.show()
