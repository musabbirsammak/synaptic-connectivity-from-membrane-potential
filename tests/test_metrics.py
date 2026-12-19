import numpy as np
from synconn.eval.metrics import mcc_from, rates_from, dale_precision, partial_auc, roc_from_scores


def test_worked_example_from_handbook():
    c = dict(TP=100, FP=12, FN=2, TN=266)
    assert abs(mcc_from(c) - 0.911) < 1e-3
    r = rates_from(c)
    assert abs(r["tpr"] - 0.980) < 1e-3 and abs(r["fpr"] - 0.043) < 1e-3
    assert abs(r["youden"] - 0.937) < 1e-3


def test_dale_index_perfect_and_violated():
    is_exc = np.array([True, True, False])
    pe = np.zeros((3, 3), bool); pi = np.zeros((3, 3), bool)
    pe[1, 0] = True; pi[0, 2] = True
    assert dale_precision(pe, pi, is_exc) == (1.0, 1.0)
    pi[2, 0] = True                      # excitatory neuron 0 with an inhibitory link
    e, i = dale_precision(pe, pi, is_exc)
    assert e < 1.0 and i == 1.0


def test_perfect_scores_give_unit_pauc():
    A = np.zeros((5, 5), bool); A[1, 0] = A[2, 3] = True
    fpr, tpr = roc_from_scores(A, A.astype(float))
    assert partial_auc(fpr, tpr, 0.1) > 0.99


def test_holm_and_families():
    import pandas as pd
    from synconn.analysis import holm, paired_tests
    assert list(holm([0.01, 0.04, 0.03])) == [0.03, 0.06, 0.06]
    rows = []
    for net in range(8):
        for m, val in (("ref", 0.5), ("phys", 0.9), ("other", 0.6)):
            rows.append(dict(condition="c", method=m, rule="oracle", network=net, mcc_all=val + 0.01 * net))
            rows.append(dict(condition="c", method=m, rule="gap" if m != "ref" else "dale", network=net,
                             mcc_all=val + 0.01 * net))
    t = paired_tests(pd.DataFrame(rows), ["ref"], {"ref": "dale"}, {"methods": ["phys"], "kinds": ["blind"]})
    conf = t[t.family == "confirmatory"]
    assert len(conf) == 1 and conf.p_holm.iloc[0] < 0.01 and conf.wins.iloc[0] == 8
