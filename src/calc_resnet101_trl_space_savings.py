# table 1
import copy

import torch
import torch.nn as nn
import torchvision.models as models
from rich import print

from src.utils import numel, pct_savings, save_md_table

# ranks from table 1
ranks_list = [
    (300, 1, 1, 700),
    (200, 1, 1, 200),
    (120, 1, 1, 300),
    (150, 1, 1, 150),
    (100, 1, 1, 100),
    (50, 1, 1, 50),
]

# resnet101 parameters
n_channels = 2048
h = 7
w = 7
n_output = 1000


# * baseline
resnet101 = models.resnet101(weights=None)

baseline_numel = numel(resnet101)
# head (fc) numel only
baseline_head_numel = numel(resnet101.fc)


def get_trl_resnet101(rank: tuple[int, int, int, int]) -> tuple[nn.Module, int]:
    """
    modify resnet101 to use TRL instead of FC head.
    """
    resnet101_trl = copy.deepcopy(resnet101)

    # trl parameters (tucker)
    core_tensor = nn.Parameter(torch.randn(rank))
    factor_matrices = nn.ParameterList(
        [
            nn.Parameter(torch.randn(r, i))
            for r, i in zip(rank, (n_channels, h, w, n_output))
        ]
    )

    # remove fc head and add trl parameters
    resnet101_trl.fc = nn.Identity()

    resnet101_trl.core_tensor = core_tensor
    resnet101_trl.factor_matrices = factor_matrices

    # trl head numel
    trl_head_numel = core_tensor.numel()
    trl_head_numel += sum(p.numel() for p in factor_matrices)

    return resnet101_trl, trl_head_numel


def resnet101_trl_main():
    # collect results for table
    results_list = []

    for rank in ranks_list:
        resnet101_trl, trl_head_numel = get_trl_resnet101(rank)

        trl_numel = numel(resnet101_trl)

        head_savings_pct = pct_savings(baseline_head_numel, trl_head_numel)
        total_savings_pct = pct_savings(baseline_numel, trl_numel)

        results_list.append((rank, head_savings_pct, total_savings_pct))

    print(results_list)
    # save table using generic function
    headers = ["Rank", "Space Savings (%)", "Total Space Savings (%)"]
    save_md_table(
        "resnet101-trl-space-savings-table-1.md",
        results_list,
        headers,
        baseline_numel,
        baseline_head_numel,
        "resnet101",
        "Table 1",
    )
