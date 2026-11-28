"""The Devaney tests must give the textbook answers on maps whose behaviour is known."""
import numpy as np
import pytest

from brushchaos import devaney, systems

CFG = devaney.Config.fast()


def top(system):
    report = devaney.analyse(system, CFG, quiet=True).report
    return report, report["attractors"][0]


@pytest.mark.parametrize("system, lam", [
    (systems.Logistic(4.0), np.log(2.0)),
    (systems.Henon(), 0.419),
    (systems.CatMap(), np.log((3 + np.sqrt(5)) / 2)),
])
def test_chaotic_maps_pass_all_three(system, lam):
    report, a = top(system)
    assert report["chaotic"]
    assert a["sensitivity"]["verdict"] and a["transitivity"]["verdict"] and a["periodic_points"]["verdict"]
    assert a["lyapunov"]["mean"] == pytest.approx(lam, abs=0.03)
    assert a["periodic_points"]["unstable_orbits"] == a["periodic_points"]["orbits_found"] > 0


def test_stable_cycle_is_not_chaotic():
    report, a = top(systems.Logistic(3.83))
    assert not report["chaotic"]
    assert a["type"] == "stable cycle of period 3"
    assert a["lyapunov"]["mean"] < 0


def test_irrational_rotation_is_transitive_only():
    report, a = top(systems.TorusRotation())
    assert not report["chaotic"]
    assert a["transitivity"]["verdict"] is True
    assert a["sensitivity"]["verdict"] is False
    assert a["periodic_points"]["orbits_found"] == 0


def test_twist_map_is_not_chaotic():
    report, a = top(systems.TwistMap())
    assert not report["chaotic"]
    assert a["sensitivity"]["verdict"] is False
    assert a["transitivity"]["verdict"] is False
