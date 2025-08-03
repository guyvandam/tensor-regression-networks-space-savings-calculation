# table 3
import copy

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from rich import print

from src.utils import numel, pct_savings, save_md_table

vgg19 = models.vgg19(weights=None)
baseline_numel = numel(vgg19)
baseline_head_numel = numel(vgg19.classifier)

# TCL configurations from table 3
tcl_configs = [
    ((512, 7, 7), 4096),  # regular tcl
    ((384, 5, 5), 3072),  # compressed tcl
]

tcl_input = (512, 7, 7)


def get_tcl_vgg19(
    rank: tuple[int, int, int], hidden_units: int
) -> tuple[nn.Module, int]:
    """
    modify vgg19 to use TCL instead of regular classifier.
    """
    vgg19_tcl = copy.deepcopy(vgg19)
    factor_matrices = nn.ParameterList(
        [nn.Parameter(torch.randn(r, i)) for r, i in zip(rank, tcl_input)]
    )
    vgg19_tcl.classifier[0] = nn.Linear(np.prod(rank), hidden_units)
    vgg19_tcl.classifier[3] = nn.Linear(hidden_units, hidden_units)
    vgg19_tcl.classifier[6] = nn.Linear(hidden_units, 1000)
    vgg19_tcl.classifier.factor_matrices = factor_matrices

    tcl_head_numel = numel(vgg19_tcl.classifier)
    return vgg19_tcl, tcl_head_numel


def vgg19_tcl_main():
    # collect results for table
    results_list = []

    for rank, hidden_units in tcl_configs:
        vgg19_tcl, tcl_head_numel = get_tcl_vgg19(rank, hidden_units)

        tcl_numel = numel(vgg19_tcl)

        head_savings_pct = pct_savings(baseline_head_numel, tcl_head_numel)
        total_savings_pct = pct_savings(baseline_numel, tcl_numel)

        results_list.append((rank, head_savings_pct, total_savings_pct))

    print(results_list)

    # save table using generic function
    headers = ["Rank", "Space Savings (%)", "Total Space Savings (%)"]
    save_md_table(
        "vgg19-tcl-space-savings-table-3.md",
        results_list,
        headers,
        baseline_numel,
        baseline_head_numel,
        "vgg19",
        "Table 3",
    )
