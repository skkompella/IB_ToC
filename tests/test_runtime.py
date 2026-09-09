"""Link-adaptive runtime logic: monitor selection and library path handling.
Pure logic — no checkpoints are loaded."""

import pytest

from runtime.link_adaptive import LinkStateMonitor, BottleneckLibrary


def test_monitor_selects_largest_feasible_C():
    m = LinkStateMonitor()
    assert m.select(64) == 4        # 4*16 = 64 exactly fits
    assert m.select(1024) == 64
    assert m.select(2048) == 128
    assert m.select(10_000) == 128  # capped at largest supported
    assert m.select(2047) == 64     # 128 needs 2048 symbols


def test_monitor_infeasible_modes():
    with pytest.raises(ValueError):
        LinkStateMonitor().select(63)
    assert LinkStateMonitor(on_infeasible="none").select(63) is None
    with pytest.raises(ValueError):
        LinkStateMonitor(on_infeasible="bogus")


def test_library_honors_custom_template(tmp_path):
    template = "joint_nohead_A_C{C}_beta0.01_conv_se_gap_kd1.0T4.pt"
    (tmp_path / template.format(C=8)).touch()
    lib = BottleneckLibrary(str(tmp_path), device="cpu", ckpt_template=template)
    assert lib.path_for(8).endswith("kd1.0T4.pt")
    with pytest.raises(FileNotFoundError):
        lib.path_for(4)             # supported C, but file absent
    with pytest.raises(ValueError):
        lib.path_for(7)             # unsupported C
    assert lib.loaded() == set()    # nothing lazily loaded yet
